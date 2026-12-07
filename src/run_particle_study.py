"""
Study of the number of particles N: run MCGdiff from N=128 down to 8.

Seeds form the outer loop, so each finished seed gives a complete set
across N. Each run is saved as soon as it ends, and finished runs are
skipped when the script is restarted. A run in progress is checkpointed
every 25 diffusion steps and resumes from its last checkpoint.

Usage (from the MCGDiff_inpainting folder):

    python src/run_particle_study.py --smoke    # quick check first
    python src/run_particle_study.py            # full study
"""

import argparse
import json
import os
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import particles
import torch

from mcgdiff_inpainting.diagnostics import SMCDiagnostics
from mcgdiff_inpainting.diffusion import Diffusion, make_timesteps
from mcgdiff_inpainting.images import (
    load_cifar10_test_image,
    make_observation,
    square_observed_mask,
)
from mcgdiff_inpainting.mcgdiff import MCGdiff

SRC = Path(__file__).resolve().parent

CONFIG = {
    "image_index": 6,
    "mask_size": 8,
    "mask_position": "top_left",
    "n_steps": 100,
    "eta": 1.0,
    "final_std": 0.01,
    "resampling": "systematic",
}
N_VALUES = [128, 64, 32, 16, 8]
SEEDS = [0, 1, 2, 3, 4]
BATCH_SIZE = 8
CHECKPOINT_EVERY = 25  # diffusion steps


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


def run_with_checkpoints(diffusion, image, mask, N, seed, path, every):
    """Same steps as experiments.run_mcgdiff, resumable from a checkpoint."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    flat_mask, y = make_observation(image, mask)
    timesteps = make_timesteps(n_steps=CONFIG["n_steps"])
    fk = MCGdiff(diffusion, y, flat_mask, timesteps)
    smc = particles.SMC(
        fk=fk, N=N, resampling=CONFIG["resampling"], store_history=False
    )
    diagnostics = SMCDiagnostics(N)
    elapsed = 0.0
    settings = {**CONFIG, "N": N, "seed": seed, "ESSrmin": smc.ESSrmin}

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


def summarize(result, hidden, truth, N, seed):
    """Compute the scalar measures of one run (hidden pixels only)."""
    X = result["particles"][:, hidden]
    W = result["weights"]
    df = result["diagnostics"]

    mean = W @ X
    variance = W @ (X - mean) ** 2
    collapsed = df.loc[df["unique_lineages"] == 1, "step"]
    transitions = df.iloc[1:]

    return {
        **CONFIG,
        "N": N,
        "seed": seed,
        "resampling_rule": "aux ESS < N * ESSrmin",
        "ESSrmin": result["smc"].ESSrmin,
        "elapsed_s": float(result["elapsed"]),
        "log_norm_const": float(result["smc"].logLt),
        "mse_hidden": float(np.mean((mean - truth) ** 2)),
        "within_filter_var": float(variance.mean()),
        "mean_aux_ess_ratio": float(transitions["aux_ess_normalized"].mean()),
        "final_lineages": int(df["unique_lineages"].iloc[-1]),
        "collapse_step": int(collapsed.iloc[0]) if len(collapsed) else None,
        "n_resampled": int(transitions["resampled"].sum()),
        "final_ess": float(result["smc"].wgts.ESS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="N=4, 10 steps, one seed")
    args = parser.parse_args()

    n_values, seeds = N_VALUES, SEEDS
    out_dir = SRC / "results" / "particle_study"
    if args.smoke:
        CONFIG["n_steps"] = 10
        n_values, seeds = [4], [0]
        out_dir = SRC / "results" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    image, _ = load_cifar10_test_image(
        index=CONFIG["image_index"], data_dir=SRC / "data"
    )
    mask = square_observed_mask(
        image_shape=image.shape,
        size=CONFIG["mask_size"],
        position=CONFIG["mask_position"],
    )
    hidden = ~mask.reshape(-1)
    truth = image.reshape(-1)[hidden]

    diffusion = Diffusion(
        eta=CONFIG["eta"], final_std=CONFIG["final_std"], batch_size=BATCH_SIZE
    )
    print("Device:", diffusion.device, flush=True)

    for seed in seeds:
        for N in n_values:
            stem = out_dir / f"N{N:04d}_seed{seed:02d}"
            summary_path = stem.with_suffix(".json")
            # The JSON is written last, so it marks a complete run.
            if summary_path.exists():
                saved = json.loads(summary_path.read_text())
                if any(saved[key] != value for key, value in CONFIG.items()):
                    raise SystemExit(
                        f"{summary_path} was made with other settings. "
                        "Move the old results or change out_dir."
                    )
                print(f"Skip N={N} seed={seed} (already saved)", flush=True)
                continue

            print(f"Run  N={N} seed={seed} ...", flush=True)
            checkpoint = stem.with_suffix(".ckpt")
            result = run_with_checkpoints(
                diffusion, image, mask, N, seed, checkpoint, CHECKPOINT_EVERY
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
            summary = summarize(result, hidden, truth, N, seed)
            summary_path.write_text(json.dumps(summary, indent=2))
            checkpoint.unlink(missing_ok=True)
            print(f"     saved in {summary['elapsed_s'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
