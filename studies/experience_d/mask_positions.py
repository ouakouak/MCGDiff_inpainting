"""Experiment D: compare square mask positions using CPU multiprocessing."""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mcgdiff_inpainting.diffusion import Diffusion
from mcgdiff_inpainting.experiments import run_mcgdiff
from mcgdiff_inpainting.images import load_cifar10_test_image, square_observed_mask

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'studies/shared/cifar10_test_20_seed42.json'
DATA_DIR = ROOT / 'src/data'
POSITIONS = ('top_left', 'top', 'top_right', 'left', 'center', 'right',
             'bottom_left', 'bottom', 'bottom_right')
CONFIG = {'N': 32, 'n_steps': 100, 'eta': 1.0, 'final_std': 0.01,
          'batch_size': 8, 'mask_size': 8, 'resampling': 'systematic'}
DIFFUSION = None
IMAGES = {}
OUTPUT = None


def initialize_worker(images, output, threads):
    """Load one pretrained CPU model per process and limit PyTorch threads."""
    global DIFFUSION, IMAGES, OUTPUT
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    IMAGES, OUTPUT = images, output
    DIFFUSION = Diffusion(device='cuda', eta=CONFIG['eta'],
                          batch_size=CONFIG['batch_size'], final_std=CONFIG['final_std'])


def run_dir(output, task):
    """Return the unique output directory for an image, seed and position."""
    index, seed, position = task
    return output / f'image_{index}_seed_{seed}_{position}'


def run_experiment(task):
    """Run one configuration and save its particles, diagnostics and metrics."""
    index, seed, position = task
    image, label, class_name = IMAGES[index]
    mask = square_observed_mask(image_shape=image.shape, size=CONFIG['mask_size'],
                                position=position)
    result = run_mcgdiff(diffusion=DIFFUSION, image=image, mask=mask,
                         N=CONFIG['N'], n_steps=CONFIG['n_steps'],
                         resampling=CONFIG['resampling'], seed=seed,
                         store_history=False, verbose=False)
    x, w, df = result['particles'], result['weights'], result['diagnostics']
    flat = mask.reshape(-1)
    truth = image.reshape(-1)
    assert x.shape == (CONFIG['N'], image.size)
    assert np.isfinite(x).all() and np.isfinite(w).all()
    assert (w >= 0).all() and np.isclose(w.sum(), 1)
    assert np.array_equal(x[:, flat], np.broadcast_to(truth[flat], x[:, flat].shape))
    assert len(df) == CONFIG['n_steps'] + 1
    assert np.all(np.diff(df['unique_lineages']) <= 0)
    missing = x[:, ~flat]
    mse = np.mean((missing - truth[~flat])**2, axis=1)
    mean = np.average(missing, axis=0, weights=w)
    tr = df.iloc[1:]
    metrics = dict(image_index=index, label=label, class_name=class_name,
                   seed=seed, position=position, **CONFIG,
                   elapsed=result['elapsed'], mean_mse=np.average(mse, weights=w),
                   posterior_mean_mse=np.mean((mean-truth[~flat])**2),
                   best_mse=mse.min(),
                   diversity=np.average((missing-mean)**2, axis=0, weights=w).mean(),
                   mean_ess=tr.ess_normalized.mean(), mean_aux_ess=tr.aux_ess_normalized.mean(),
                   min_aux_ess=tr.aux_ess_normalized.min(),
                   mean_max_aux_weight=tr.max_aux_weight.mean(),
                   resampling_frequency=tr.resampled.mean(),
                   final_unique_lineages=df.unique_lineages.iloc[-1],
                   final_genealogical_diversity=df.genealogical_diversity.iloc[-1])
    folder = run_dir(OUTPUT, task)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / 'diagnostics.csv', index=False)
    np.savez_compressed(folder / 'particles.npz', particles=x, weights=w, mask=mask, image=image)
    # The metrics file is the completion marker, written only after other files.
    tmp = folder / 'metrics.tmp'
    pd.DataFrame([metrics]).to_csv(tmp, index=False)
    tmp.replace(folder / 'metrics.csv')
    return metrics


def main():
    """Load the shared image manifest, schedule pending runs and aggregate results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--pilot', action='store_true', help='Run 2 images, 2 seeds, 3 positions in a separate folder.')
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error('workers and threads must be positive')
    output = ROOT / 'results' / ('experiment_d_pilot' if args.pilot else 'experiment_d')
    output.mkdir(parents=True, exist_ok=True)
    entries = json.loads(MANIFEST.read_text(encoding='utf-8'))['images']
    if args.pilot:
        entries = entries[:2]
    seeds = list(range(2 if args.pilot else 5))
    positions = ['center', 'top_left', 'bottom_right'] if args.pilot else list(POSITIONS)
    config = dict(**CONFIG, seeds=seeds, positions=positions, images=entries)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError('Existing results use a different configuration. Choose a new output directory.')
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    tasks = list(product([e['index'] for e in entries], seeds, positions))
    pending = [t for t in tasks if not (run_dir(output,t)/'metrics.csv').exists()]
    print(f'CPU logical cores: {os.cpu_count()} | workers: {args.workers} | threads/worker: {args.threads}')
    print(f'Total: {len(tasks)} | remaining: {len(pending)}', flush=True)
    failures = 0
    if pending:
        images = {}
        for entry in entries:
            image, label = load_cifar10_test_image(index=entry['index'], data_dir=DATA_DIR)
            if label != entry['label']:
                raise ValueError(f"Label mismatch for image {entry['index']}")
            images[entry['index']] = (image, label, entry['class_name'])
        # Avoid oversubscription in libraries used by child processes.
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[key] = str(args.threads)
        done = len(tasks)-len(pending)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                 initargs=(images, output, args.threads), mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(run_experiment, t): t for t in pending}
            for future in as_completed(futures):
                try:
                    m = future.result()
                    done += 1
                    print(f"[{done}/{len(tasks)}] image={m['image_index']} seed={m['seed']} position={m['position']} time={m['elapsed']:.1f}s", flush=True)
                except Exception as exc:
                    failures += 1
                    print(f'FAILED {futures[future]}: {exc!r}', flush=True)
    files = [run_dir(output, t)/'metrics.csv' for t in tasks]
    frames = [pd.read_csv(p) for p in files if p.exists()]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(output/'summary.csv', index=False)
    print(f'Completed: {len(frames)}/{len(tasks)} | failures: {failures}')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
