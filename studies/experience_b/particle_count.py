"""
Study of the number of particles N: run MCGdiff from N=128 down to 8.

Resampling is adaptive, as in the first study: ``particles`` resamples when the
auxiliary ESS falls below N * ESSrmin, with its default ESSrmin = 0.5.

Two studies
-----------
- Default: CIFAR-10 test image 6 only, saved exactly as the first study
  (folder ``particle_study``, files ``N0128_seed00``), so its finished runs
  are recognised and skipped.
- ``--images``: images from the selection shared by the group (two per class,
  ``studies/shared/cifar10_test_20_seed42.json``). By default the first image
  of each class (10 images); ``--per-class 2`` uses all 20. Each image is
  checked against the hash stored in the selection.

Seeds form the outer loop, then images, then N, so each finished seed covers
every image and every N. Each run is saved as soon as it ends, and finished
runs are skipped when the script is restarted. A run in progress is
checkpointed every 25 diffusion steps and resumes from its last checkpoint.

Results go to results/experiment_b/ at the repository root (ignored by Git):
particle_study/ for image 6, particle_images/ for the shared images, and
smoke_* folders for --smoke.

Usage (from the repository root):

    python studies/experience_b/particle_count.py --smoke --images   # quick check first
    python studies/experience_b/particle_count.py                    # image 6
    python studies/experience_b/particle_count.py --images           # 10 images
    python studies/experience_b/particle_count.py --images --per-class 2   # 20 images
    python studies/experience_b/particle_count.py --images --out-dir /content/drive/MyDrive/particle_images
"""

import argparse
import hashlib
import json
import os
import pickle
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import particles
import torch

from mcgdiff_inpainting.diagnostics import SMCDiagnostics
from mcgdiff_inpainting.diffusion import Diffusion, make_timesteps
from mcgdiff_inpainting.images import (
    CLASS_NAMES,
    load_cifar10_test_image,
    make_observation,
    square_observed_mask,
)
from mcgdiff_inpainting.mcgdiff import MCGdiff

ROOT = Path(__file__).resolve().parents[2]   # repository root
SHARED_IMAGES = ROOT / "studies" / "shared" / "cifar10_test_20_seed42.json"
DATA_DIR = ROOT / "src" / "data"              # CIFAR-10 cache
RESULTS_DIR = ROOT / "results" / "experiment_b"

# Settings shared by every run (the image is recorded separately).
CONFIG = {
    "mask_size": 8,
    "mask_position": "top_left",
    "n_steps": 100,
    "eta": 1.0,
    "final_std": 0.01,
    "resampling": "systematic",
    "ESSrmin": 0.5,  # adaptive resampling (default of particles)
}
DEFAULT_IMAGE = 6
N_VALUES = [128, 64, 32, 16, 8]
SEEDS = [0, 1, 2, 3, 4]
BATCH_SIZE = 8  # particles per network call; change with --batch-size
CHECKPOINT_EVERY = 25  # diffusion steps


def load_shared_images(data_dir, per_class):
    """Return [(index, class_name, image)] from the group's shared selection."""
    selection = json.loads(SHARED_IMAGES.read_text())
    load_cifar10_test_image(index=0, data_dir=data_dir)  # download and check archive
    with tarfile.open(Path(data_dir) / "cifar-10-binary.tar.gz", "r:gz") as archive:
        with archive.extractfile("cifar-10-batches-bin/test_batch.bin") as file:
            records = np.frombuffer(file.read(), dtype=np.uint8).reshape(10000, 3073)

    images, kept = [], {}
    for item in selection["images"]:
        kept[item["label"]] = kept.get(item["label"], 0) + 1
        if kept[item["label"]] > per_class:
            continue
        record = records[item["index"]]
        digest = hashlib.sha256(record[1:].tobytes()).hexdigest()
        if digest != item["sha256"] or int(record[0]) != item["label"]:
            raise SystemExit(f"Image {item['index']} does not match {SHARED_IMAGES.name}.")
        image = record[1:].reshape(3, 32, 32).astype(np.float64) / 127.5 - 1.0
        images.append((item["index"], item["class_name"], image))
    return images


def save_checkpoint(path, settings, smc, diagnostics, elapsed):
    """Save the filter state; the network (inside smc.fk) is left out."""
    state = {
        "settings": settings,
        "smc": {key: value for key, value in vars(smc).items() if key != "fk"},
        "diagnostics": diagnostics,
        "elapsed": elapsed,
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    # Write to a temporary file first, so a crash cannot leave half a file.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump(state, file)
    os.replace(temporary, path)


def run_with_checkpoints(diffusion, image, mask, settings, path, every):
    """Same steps as experiments.run_mcgdiff, resumable from a checkpoint."""
    N, seed = settings["N"], settings["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    flat_mask, y = make_observation(image, mask)
    timesteps = make_timesteps(n_steps=CONFIG["n_steps"])
    fk = MCGdiff(diffusion, y, flat_mask, timesteps)
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=CONFIG["resampling"],
        ESSrmin=CONFIG["ESSrmin"],
        store_history=False,
    )
    diagnostics = SMCDiagnostics(N)
    elapsed = 0.0

    # Only load checkpoints written by this script (pickle can run code).
    if path.exists():
        with path.open("rb") as file:
            state = pickle.load(file)
        if state["settings"] != settings:
            raise SystemExit(f"{path} was made with other settings. Delete it.")
        vars(smc).update(state["smc"])
        diagnostics = state["diagnostics"]
        elapsed = state["elapsed"]
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        print(f"     resuming after step {smc.t - 1}", flush=True)

    start = perf_counter()
    for _ in smc:
        k = smc.t - 1  # step just completed
        diagnostics.update(smc=smc, k=k, diffusion_t=timesteps[k])
        if k and k % every == 0 and k < CONFIG["n_steps"]:
            total = elapsed + perf_counter() - start
            save_checkpoint(path, settings, smc, diagnostics, total)
            print(f"     checkpoint at step {k}", flush=True)

    return {
        "smc": smc,
        "particles": smc.X.copy(),
        "weights": smc.W.copy(),
        "timesteps": np.asarray(timesteps),
        "elapsed": elapsed + perf_counter() - start,
        "diagnostics": diagnostics.to_dataframe(),
    }


def summarize(result, hidden, truth, settings, class_name):
    """Compute the scalar measures of one run (hidden pixels only)."""
    X = result["particles"][:, hidden]
    W = result["weights"]
    df = result["diagnostics"]

    mean = W @ X
    variance = W @ (X - mean) ** 2
    collapsed = df.loc[df["unique_lineages"] == 1, "step"]
    transitions = df.iloc[1:]
    n_resampled = int(transitions["resampled"].sum())

    return {
        **settings,
        "class_name": class_name,
        "resampling_rule": "aux ESS < N * ESSrmin",
        "elapsed_s": float(result["elapsed"]),
        "log_norm_const": float(result["smc"].logLt),
        "mse_hidden": float(np.mean((mean - truth) ** 2)),
        "within_filter_var": float(variance.mean()),
        "mean_aux_ess_ratio": float(transitions["aux_ess_normalized"].mean()),
        "final_lineages": int(df["unique_lineages"].iloc[-1]),
        "collapse_step": int(collapsed.iloc[0]) if len(collapsed) else None,
        "n_resampled": n_resampled,
        "final_ess": float(result["smc"].wgts.ESS),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--smoke", action="store_true", help="N=4, 10 steps, seed 0 (2 images with --images)"
    )
    parser.add_argument(
        "--images", action="store_true", help="use the group's shared images"
    )
    parser.add_argument(
        "--per-class", type=int, choices=[1, 2], default=1,
        help="shared images per class: 1 (10 images, default) or 2 (20 images)",
    )
    parser.add_argument("--out-dir", type=Path, help="results folder")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    data_dir = DATA_DIR
    if args.images:
        images = load_shared_images(data_dir, args.per_class)
        default_dir = "particle_images"
    else:
        image, label = load_cifar10_test_image(index=DEFAULT_IMAGE, data_dir=data_dir)
        images = [(DEFAULT_IMAGE, CLASS_NAMES[label], image)]
        default_dir = "particle_study"

    n_values, seeds = N_VALUES, SEEDS
    if args.smoke:
        CONFIG["n_steps"] = 10
        n_values, seeds, images = [4], [0], images[:2]
        default_dir = "smoke_" + default_dir
    out_dir = args.out_dir or RESULTS_DIR / default_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} image(s), seeds {seeds}, N {n_values} -> {out_dir}", flush=True)

    mask = square_observed_mask(
        image_shape=(3, 32, 32),
        size=CONFIG["mask_size"],
        position=CONFIG["mask_position"],
    )
    hidden = ~mask.reshape(-1)

    diffusion = Diffusion(
        eta=CONFIG["eta"], final_std=CONFIG["final_std"], batch_size=args.batch_size
    )
    print("Device:", diffusion.device, flush=True)

    for seed in seeds:
        for index, class_name, image in images:
            truth = image.reshape(-1)[hidden]
            for N in n_values:
                settings = {**CONFIG, "image_index": index, "N": N, "seed": seed}
                prefix = f"img{index:04d}_" if args.images else ""  # image 6: first-study names
                stem = out_dir / f"{prefix}N{N:04d}_seed{seed:02d}"
                summary_path = stem.with_suffix(".json")
                label = f"image={index} ({class_name}) N={N} seed={seed}"
                # The JSON is written last, so it marks a complete run.
                if summary_path.exists():
                    saved = json.loads(summary_path.read_text())
                    if any(saved.get(key) != value for key, value in settings.items()):
                        raise SystemExit(
                            f"{summary_path} was made with other settings. "
                            "Move the old results or use --out-dir."
                        )
                    print(f"Skip {label} (already saved)", flush=True)
                    continue

                print(f"Run  {label} ...", flush=True)
                checkpoint = stem.with_suffix(".ckpt")
                result = run_with_checkpoints(
                    diffusion, image, mask, settings, checkpoint, CHECKPOINT_EVERY
                )

                np.savez_compressed(
                    stem.with_suffix(".npz"),
                    particles=result["particles"],
                    weights=result["weights"],
                    timesteps=result["timesteps"],
                    image=image,
                    mask=mask,
                )
                result["diagnostics"].to_csv(stem.with_suffix(".csv"), index=False)
                summary = summarize(result, hidden, truth, settings, class_name)
                summary_path.write_text(json.dumps(summary, indent=2))
                checkpoint.unlink(missing_ok=True)
                print(f"     saved in {summary['elapsed_s'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
