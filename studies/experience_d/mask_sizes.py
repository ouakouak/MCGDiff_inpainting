"""Central mask-size study: fixed protocol, checkpointed runs and metrics."""
import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import platform
import random
import tarfile
import time

import numpy as np

from mcgdiff_inpainting.images import (
    CIFAR_MD5, CLASS_NAMES, load_cifar10_test_image, square_observed_mask,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / 'studies/shared/cifar10_test_20_seed42.json'
MODEL_REVISION = '267b167dc01f0e4e61923ea244e8b988f84deb80'


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + '\n').encode())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_dataset(data_dir):
    # Use main's checksum verification/download, then read the test batch once.
    load_cifar10_test_image(0, data_dir=data_dir)
    with tarfile.open(Path(data_dir) / 'cifar-10-binary.tar.gz', 'r:gz') as archive:
        with archive.extractfile('cifar-10-batches-bin/test_batch.bin') as f:
            records = np.frombuffer(f.read(), dtype=np.uint8).reshape(10000, 3073)
    return records


def make_selection(records, seed):
    rng = np.random.default_rng(seed)
    images = []
    for label, name in enumerate(CLASS_NAMES):
        indices = rng.choice(np.flatnonzero(records[:, 0] == label), 2, replace=False)
        for index in sorted(indices.tolist()):
            images.append(dict(index=index, label=label, class_name=name,
                               sha256=hashlib.sha256(records[index, 1:].tobytes()).hexdigest()))
    return dict(schema_version=1, dataset='CIFAR-10', split='test',
                archive_md5=CIFAR_MD5, selection_seed=seed,
                generator='numpy.default_rng/PCG64', numpy_version=np.__version__,
                images=images)


def validate_selection(selection, records):
    if selection['dataset'] != 'CIFAR-10' or selection['split'] != 'test':
        raise ValueError('Expected CIFAR-10 test selection')
    images = selection['images']
    ids = [r['index'] for r in images]
    if len(ids) != 20 or len(set(ids)) != 20 or any(not 0 <= i < 10000 for i in ids):
        raise ValueError('Expected 20 distinct test indices')
    labels = []
    for item in images:
        record = records[item['index']]
        label = int(record[0])
        if label != item['label'] or CLASS_NAMES[label] != item['class_name']:
            raise ValueError('Selection label mismatch')
        if hashlib.sha256(record[1:].tobytes()).hexdigest() != item['sha256']:
            raise ValueError('Selection image checksum mismatch')
        labels.append(label)
    if np.bincount(labels, minlength=10).tolist() != [2] * 10:
        raise ValueError('Expected exactly two images per class')


def metrics(x, weights, truth, mask):
    # Linear conversion only; clipping would alter the reported errors/variance.
    x = (np.asarray(x).reshape(-1, 3072) + 1.) / 2.
    truth = (np.asarray(truth).reshape(-1) + 1.) / 2.
    w = np.asarray(weights)
    mean = w @ x
    variance = w @ ((x - mean) ** 2)
    missing = ~mask.reshape(-1)
    core = ~square_observed_mask(size=4).reshape(-1)
    return dict(
        mse_mean_missing=float(np.mean((mean[missing] - truth[missing]) ** 2)),
        mse_particles_missing=float(w @ np.mean((x[:, missing] - truth[missing]) ** 2, axis=1)),
        variance_missing=float(variance[missing].mean()),
        mse_mean_core4=float(np.mean((mean[core] - truth[core]) ** 2)),
        max_observed_error=float(np.max(np.abs(x[:, ~missing] - truth[~missing]))),
    )


def rng_state(torch):
    return dict(numpy=np.random.get_state(), python=random.getstate(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state, torch):
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def dump_checkpoint(smc, diagnostics, elapsed, signature, torch):
    # Exclude the neural network. All other iterator/weight/collector state is retained.
    state = {k: v for k, v in vars(smc).items() if k != 'fk'}
    return pickle.dumps(dict(signature=signature, smc=state, diagnostics=diagnostics,
                             elapsed=elapsed, rng=rng_state(torch)), protocol=5)


def load_checkpoint(path, smc, signature, torch):
    # Only load checkpoints produced by your own study (pickle is executable).
    checkpoint = pickle.loads(Path(path).read_bytes())
    if checkpoint['signature'] != signature:
        raise ValueError('Checkpoint configuration/environment mismatch')
    vars(smc).update(checkpoint['smc'])
    restore_rng(checkpoint['rng'], torch)
    return checkpoint['diagnostics'], checkpoint['elapsed']


class Mirror:
    """Optional S3 mirror: files first, completion marker last; no credentials saved."""
    def __init__(self, root, uri=None, endpoint=None):
        self.root = Path(root)
        self.client = None
        if uri:
            if not uri.startswith('s3://') or '/' not in uri[5:]:
                raise ValueError('Use s3://bucket/nonempty-study-prefix')
            self.bucket, self.prefix = uri[5:].split('/', 1)
            self.prefix = self.prefix.strip('/')
            if not self.prefix:
                raise ValueError('A dedicated S3 study prefix is required')
            import boto3
            self.client = boto3.client('s3', endpoint_url=endpoint)

    def upload(self, path):
        if self.client:
            path = Path(path)
            key = self.prefix + '/' + path.relative_to(self.root).as_posix()
            self.client.upload_file(str(path), self.bucket, key)

    def check_config(self, config):
        if self.client:
            from botocore.exceptions import ClientError
            try:
                response = self.client.get_object(Bucket=self.bucket,
                                                  Key=self.prefix + '/config.json')
            except ClientError as error:
                if error.response['Error']['Code'] not in ['NoSuchKey', '404']:
                    raise
            else:
                if json.loads(response['Body'].read()) != config:
                    raise ValueError('S3 prefix contains another configuration; choose a new prefix')

    def restore(self):
        if not self.client:
            raise ValueError('--restore requires --s3-uri')
        # Restore into an empty output directory to avoid mixing newer local state.
        if self.root.exists() and any(self.root.iterdir()):
            raise ValueError('Restore requires an empty output directory')
        pages = self.client.get_paginator('list_objects_v2')
        objects = []
        for page in pages.paginate(Bucket=self.bucket, Prefix=self.prefix + '/'):
            objects.extend(page.get('Contents', []))
        for obj in sorted(objects, key=lambda x: x['Key'].endswith('/DONE')):
            rel = Path(obj['Key'][len(self.prefix) + 1:])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Invalid object path')
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + '.tmp')
            self.client.download_file(self.bucket, obj['Key'], str(tmp))
            os.replace(tmp, path)


def run_one(diffusion, image, size, seed, directory, config, mirror, torch):
    import particles
    from mcgdiff_inpainting.mcgdiff import MCGdiff
    from mcgdiff_inpainting.diagnostics import SMCDiagnostics
    from mcgdiff_inpainting.images import make_observation

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'DONE'
    signature = digest(dict(config=config, size=size, seed=seed,
                            image_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
    if done.exists():
        if done.read_text().strip() != signature:
            raise ValueError('Completed run configuration mismatch')
        # Retry uploads if a previous run finished locally but S3 upload failed.
        for name in ['config.json', 'metrics.json', 'diagnostics.csv', 'final_particles.npz', 'DONE']:
            mirror.upload(directory / name)
        return json.loads((directory / 'metrics.json').read_text())
    mask = square_observed_mask(size=size, position='center')
    flat_mask, y = make_observation(image, mask)
    timesteps = config['timesteps']
    fk = MCGdiff(diffusion=diffusion, observation=y, mask=flat_mask, timesteps=timesteps)
    smc = particles.SMC(fk=fk, N=config['N'], resampling=config['resampling'],
                        ESSrmin=config['ess_threshold'], store_history=False, verbose=False)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    diagnostics = SMCDiagnostics(config['N'])
    elapsed = 0.
    checkpoint = directory / 'checkpoint.pkl'
    if checkpoint.exists():
        diagnostics, elapsed = load_checkpoint(checkpoint, smc, signature, torch)
        print(f'Resuming {directory.name} at SMC iteration {smc.t}', flush=True)
    save_json(directory / 'config.json', dict(signature=signature, size=size, seed=seed))
    mirror.upload(directory / 'config.json')
    while True:
        start = time.perf_counter()
        try:
            next(smc)
        except StopIteration:
            break
        k = smc.t - 1
        diagnostics.update(smc, k, timesteps[k])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        if k % config['checkpoint_every'] == 0 or k == len(timesteps) - 1:
            atomic_bytes(checkpoint, dump_checkpoint(smc, diagnostics, elapsed, signature, torch))
            mirror.upload(checkpoint)
            print(f'  size={size} seed={seed} step={k}/{len(timesteps)-1}', flush=True)
    result = metrics(smc.X, smc.W, image, mask)
    df = diagnostics.to_dataframe()
    result.update(seed=seed, mask_size=size, missing_fraction=size**2/1024,
                  smc_seconds=elapsed, logLt=float(smc.logLt),
                  min_aux_ess=float(df.aux_ess.iloc[1:].min()),
                  mean_aux_ess=float(df.aux_ess.iloc[1:].mean()),
                  resampling_count=int(df.resampled.sum()),
                  final_lineages=int(df.unique_lineages.iloc[-1]))
    save_json(directory / 'metrics.json', result)
    atomic_bytes(directory / 'diagnostics.csv', df.to_csv(index=False).encode())
    buffer = io.BytesIO()
    np.savez_compressed(buffer, particles=smc.X, weights=smc.W, truth=image, mask=mask)
    atomic_bytes(directory / 'final_particles.npz', buffer.getvalue())
    for name in ['metrics.json', 'diagnostics.csv', 'final_particles.npz']:
        mirror.upload(directory / name)
    atomic_bytes(done, (signature + '\n').encode())
    mirror.upload(done)
    return result


def environment(torch):
    packages = {}
    for package in ['numpy', 'particles', 'torch', 'diffusers', 'mcg-diff', 'pandas']:
        packages[package] = importlib.metadata.version(package)
    from mcgdiff_inpainting import mcgdiff
    module_dir = Path(mcgdiff.__file__).resolve().parent
    paths = [Path(__file__)] + [module_dir / name for name in
             ['mcgdiff.py', 'diffusion.py', 'images.py', 'diagnostics.py']]
    source = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    return dict(python=platform.python_version(), packages=packages, source=source,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    select = sub.add_parser('select', help='Run yourself once, then commit the manifest')
    select.add_argument('--seed', type=int, default=42)
    select.add_argument('--data-dir', default=str(ROOT / 'src/data'))
    select.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    for mode in ['pilot', 'run']:
        p = sub.add_parser(mode)
        p.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
        p.add_argument('--data-dir', default=str(ROOT / 'src/data'))
        p.add_argument('--output', default=str(ROOT / 'results' / ('experiment_d_sizes_pilot' if mode == 'pilot' else 'experiment_d_sizes')))
        p.add_argument('--seeds', type=int, nargs='+', default=[0] if mode == 'pilot' else [0, 1, 2, 3, 4])
        p.add_argument('--sizes', type=int, nargs='+', default=[4, 8, 12, 16, 24])
        p.add_argument('--pilot-images', type=int, default=2)
        p.add_argument('--batch-size', type=int, default=8)
        p.add_argument('--model-revision', default=MODEL_REVISION,
                       help='Pinned pretrained model revision')
        p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
        p.add_argument('--checkpoint-every', type=int, default=25)
        p.add_argument('--s3-uri')
        p.add_argument('--s3-endpoint', default=os.environ.get('AWS_ENDPOINT_URL'))
        p.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    if args.command == 'select':
        if Path(args.manifest).exists():
            parser.error('Manifest already exists; preserve the shared selection')
        records = read_dataset(args.data_dir)
        selection = make_selection(records, args.seed)
        validate_selection(selection, records)
        save_json(args.manifest, selection)
        print(f'Saved {args.manifest}; commit this file so colleagues use the same IDs.')
        return
    if (len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds)
            or len(set(args.sizes)) != len(args.sizes) or any(s not in [4, 8, 12, 16, 24] for s in args.sizes)
            or args.batch_size < 1 or args.checkpoint_every < 1 or not 1 <= args.pilot_images <= 20):
        parser.error('Invalid seeds, sizes, batch size, checkpoint interval or pilot image count')
    root = Path(args.output).resolve()
    mirror = Mirror(root, args.s3_uri, args.s3_endpoint)
    if args.restore:
        mirror.restore()
    root.mkdir(parents=True, exist_ok=True)
    # Linux advisory lock releases automatically when the runner is interrupted.
    import fcntl
    with (root / '.runner.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, root, mirror)


def execute(args, root, mirror):
    import torch
    from huggingface_hub import snapshot_download
    from mcgdiff_inpainting.diffusion import Diffusion, make_timesteps

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU found. Use a CUDA environment or explicitly --device cpu')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selection = json.loads(Path(args.manifest).read_text())
    records = read_dataset(args.data_dir)
    validate_selection(selection, records)
    selected = selection['images']
    if args.command == 'pilot':
        # Spread the pilot over the ordered class list, not just the first class.
        selected = [selected[i] for i in np.linspace(0, 19, args.pilot_images, dtype=int)]
    config_path = root / 'config.json'
    previous = json.loads(config_path.read_text()) if config_path.exists() else None
    revision = previous['model_revision'] if previous else args.model_revision
    if previous and args.model_revision and args.model_revision != revision:
        raise ValueError('Model revision differs from saved study')
    start = time.perf_counter()
    model_path = snapshot_download('google/ddpm-cifar10-32', revision=revision)
    revision = Path(model_path).name
    config = dict(schema_version=1, mode=args.command, N=64, steps=100, eta=1., final_std=.01,
                  resampling='systematic', ess_threshold=.5, position='center',
                  batch_size=args.batch_size, device=args.device,
                  checkpoint_every=args.checkpoint_every, timesteps=make_timesteps(100),
                  model_id='google/ddpm-cifar10-32', model_revision=revision,
                  selection=selection, selected_indices=[i['index'] for i in selected],
                  sizes=args.sizes, environment=environment(torch))
    if previous is not None and config != previous:
        raise ValueError('Study configuration changed: use a new output directory')
    mirror.check_config(config)
    save_json(config_path, config)
    mirror.upload(config_path)
    save_json(root / 'images.json', selection)
    mirror.upload(root / 'images.json')
    diffusion = Diffusion(model_id=model_path, eta=1., final_std=.01,
                          device=args.device, batch_size=args.batch_size)
    loading = time.perf_counter() - start
    start = time.perf_counter()
    diffusion.transition(np.zeros((64, 3072)), 1000, 990)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    warmup = time.perf_counter() - start
    print(f'Model load/download: {loading:.1f}s; warmup: {warmup:.1f}s', flush=True)
    # Seeds may be extended later; per-run identity is checked independently.
    save_json(root / 'requested_seeds.json', args.seeds)
    mirror.upload(root / 'requested_seeds.json')
    results = []
    summary_rows = []
    wall_start = time.perf_counter()
    for item in selected:
        index = item['index']
        image = records[index, 1:].reshape(3, 32, 32).astype(float) / 127.5 - 1.
        for size in args.sizes:
            for seed in args.seeds:
                directory = root / 'runs' / f'image_{index:04d}' / f'mask_{size:02d}' / f'seed_{seed:03d}'
                result = run_one(diffusion, image, size, seed, directory, config, mirror, torch)
                results.append(result)
                summary_rows.append(dict(result, image_index=index, class_name=item['class_name']))
    import pandas as pd
    atomic_bytes(root / 'summary.csv', pd.DataFrame(summary_rows).to_csv(index=False).encode())
    mirror.upload(root / 'summary.csv')
    if args.command == 'pilot':
        mean = float(np.mean([r['smc_seconds'] for r in results]))
        report = dict(model_loading_seconds=loading, warmup_seconds=warmup,
                      invocation_wall_seconds=time.perf_counter() - wall_start,
                      mean_smc_seconds=mean,
                      mean_seconds_by_size={str(s): float(np.mean([r['smc_seconds'] for r in results if r['mask_size']==s])) for s in args.sizes},
                      estimated_smc_hours_20_images_5_sizes={str(s): 100*s*mean/3600 for s in [5, 10, 20, 30]},
                      note='SMC estimates exclude loading, checkpoints, uploads and final export; cached runs are skipped.')
        save_json(root / 'pilot_report.json', report)
        mirror.upload(root / 'pilot_report.json')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
