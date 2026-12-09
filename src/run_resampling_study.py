"""
Experiment D: compare the resampling schemes of ``particles`` inside MCGdiff.

The four schemes offered by ``particles`` (multinomial, residual, stratified,
systematic) are run on the same noiseless inpainting task, with a fixed number
of particles and several random seeds. Everything except the scheme is held
equal, so differences between schemes measure the extra noise each one adds
when it selects ancestors.

Why resampling is forced
------------------------
MCGdiff is a fully adapted auxiliary particle filter (the Feynman-Kac model
defines ``logeta``). After each resampling step the importance weights are
uniform, so the standard ESS is about N at every step for every scheme and
cannot tell the schemes apart. In addition, ``particles`` only resamples when
``aux_ESS < N * ESSrmin``. With the default ``ESSrmin = 0.5`` each scheme
would resample at different moments, so the comparison would not be fair.
Setting ``ESSrmin = 1.0`` makes every transition resample (the auxiliary
weights are never exactly uniform), so all schemes resample at the same steps.
The recorded ``n_resampled`` must therefore equal ``n_transitions``.

Measures saved for each run
---------------------------
- ``log_norm_const``: the estimate ``smc.logLt`` of the log normalising
  constant. Its spread across seeds, for each scheme, is the main result.
- ``final_lineages``, ``collapse_step``, ``mean_unique_parents``: genealogical
  diversity of the particle system.
- ``within_filter_var``: weighted variance of the hidden pixels in one run.
- ``n_resampled``: number of transitions that resampled (forcing check).

Seeds form the outer loop, so each finished seed gives a complete set across
the four schemes. Each run is saved as soon as it ends, and finished runs are
skipped when the script is restarted. A run in progress is checkpointed every
25 diffusion steps and resumes from its last checkpoint, which makes the study
safe against Google Colab disconnections when the results live on Drive.

Usage (from the MCGDiff_inpainting folder)::

    python src/run_resampling_study.py --smoke    # quick check first
    python src/run_resampling_study.py            # full study
    python src/run_resampling_study.py --out-dir /some/folder

If the process stops, run the same command again: it resumes where it ended.
"""

import argparse
import json
import os
import pickle
import sys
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

# Image, mask and diffusion settings shared with the other experiments.
CONFIG = {
    "image_index": 6,
    "mask_size": 8,
    "mask_position": "top_left",
    "n_steps": 100,
    "eta": 1.0,
    "final_std": 0.01,
}
RESAMPLING_METHODS = ["multinomial", "residual", "stratified", "systematic"]
N = 64  # fixed number of particles
# 30 seeds: the differences between schemes are small, and a power analysis on a
# first run with 10 seeds showed that 10 detect the multinomial/systematic gap in
# the variance of logLt only about 40% of the time (about 80% with 30).
# Seeds are consecutive, so seeds 0-9 are shared with the other experiments.
SEEDS = list(range(30))
ESSRMIN = 1.0  # resample at every transition (see the module docstring)
BATCH_SIZE = 8
CHECKPOINT_EVERY = 25  # diffusion steps

# Smaller settings used by --smoke to check the whole pipeline quickly.
SMOKE_N_STEPS = 10
SMOKE_N = 16
SMOKE_SEEDS = [0]

# Results location: Google Drive on Colab (survives a runtime reset),
# the repository otherwise.
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_RESULTS = DRIVE_ROOT / "mcgdiff" / "results" / "resampling_study"
LOCAL_RESULTS = SRC / "results" / "resampling_study"


def running_on_colab():
    """
    Tell whether the code runs on Google Colab.

    Returns
    -------
    bool
        True on a Colab runtime, including in a ``!python`` subprocess
        launched from a Colab notebook.
    """
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def default_results_dir():
    """
    Return the default folder of the full study.

    Returns
    -------
    pathlib.Path
        ``DRIVE_RESULTS`` on Colab, ``LOCAL_RESULTS`` elsewhere.

    Raises
    ------
    SystemExit
        On Colab when Google Drive is not mounted: results written to the
        runtime disk would be lost at the next disconnection.
    """
    if not running_on_colab():
        return LOCAL_RESULTS
    if not DRIVE_ROOT.is_dir():
        raise SystemExit(
            "Google Drive is not mounted. Run "
            "`from google.colab import drive; drive.mount('/content/drive')` "
            "first, or pass --out-dir explicitly."
        )
    return DRIVE_RESULTS


def smoke_dir(results_dir):
    """
    Return the folder used by ``--smoke`` next to a results folder.

    Parameters
    ----------
    results_dir : pathlib.Path
        Folder of the full study.

    Returns
    -------
    pathlib.Path
        Sibling folder whose name ends with ``_smoke``, so that smoke
        results never mix with the full study.
    """
    return results_dir.with_name(results_dir.name + "_smoke")


def run_stem(out_dir, resampling, seed):
    """
    Return the common path, without suffix, of the files of one run.

    Parameters
    ----------
    out_dir : pathlib.Path
        Results folder.
    resampling : str
        Name of the resampling scheme.
    seed : int
        Random seed of the run.

    Returns
    -------
    pathlib.Path
        For example ``out_dir / "stratified_seed03"``; the run writes
        ``.json``, ``.csv``, ``.npz`` and, while running, ``.ckpt`` files.
    """
    return out_dir / f"{resampling}_seed{seed:02d}"


def save_checkpoint(path, settings, smc, diagnostics, elapsed):
    """
    Save the state of a run in progress, atomically.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint file (``.ckpt``).
    settings : dict
        Settings of the run, checked again when resuming.
    smc : particles.SMC
        Filter in progress. Its Feynman-Kac model (which holds the
        network) is left out; it is rebuilt when resuming.
    diagnostics : SMCDiagnostics
        Diagnostics collected so far, including the lineage tracker.
    elapsed : float
        Computing time spent so far, in seconds.

    Notes
    -----
    The NumPy and PyTorch random states are saved too, so a resumed run
    draws the same numbers as an uninterrupted one.
    """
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


def run_with_checkpoints(diffusion, image, mask, N, seed, resampling, path, every):
    """
    Run MCGdiff once, resumable from a checkpoint.

    Same steps as ``experiments.run_mcgdiff``, except that resampling is
    forced at every transition (``ESSrmin=ESSRMIN``) and that the state is
    checkpointed every ``every`` diffusion steps.

    Parameters
    ----------
    diffusion : Diffusion
        Pretrained diffusion model, shared by all runs.
    image : numpy.ndarray of shape (3, 32, 32)
        Original image, in [-1, 1].
    mask : numpy.ndarray of shape (3, 32, 32)
        Boolean mask, True for observed coordinates.
    N : int
        Number of particles.
    seed : int
        Random seed for NumPy and PyTorch.
    resampling : str
        Resampling scheme passed to ``particles.SMC``.
    path : pathlib.Path
        Checkpoint file. Loaded if it exists, then overwritten.
    every : int
        Number of diffusion steps between two checkpoints.

    Returns
    -------
    dict
        Same keys as ``experiments.run_mcgdiff``: ``smc``, ``particles``,
        ``weights``, ``timesteps``, ``elapsed`` and ``diagnostics``.

    Raises
    ------
    SystemExit
        If the checkpoint was written with other settings.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    flat_mask, y = make_observation(image, mask)
    timesteps = make_timesteps(n_steps=CONFIG["n_steps"])
    fk = MCGdiff(diffusion, y, flat_mask, timesteps)
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=resampling,
        ESSrmin=ESSRMIN,
        store_history=False,
    )
    diagnostics = SMCDiagnostics(N)
    elapsed = 0.0
    settings = {
        **CONFIG,
        "N": N,
        "seed": seed,
        "resampling": resampling,
        "ESSrmin": smc.ESSrmin,
    }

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


def summarize(result, hidden, truth, N, seed, resampling):
    """
    Compute the scalar measures of one run.

    Parameters
    ----------
    result : dict
        Output of ``run_with_checkpoints``.
    hidden : numpy.ndarray of shape (3072,)
        Boolean mask of the hidden (missing) coordinates.
    truth : numpy.ndarray
        Original values of the hidden coordinates.
    N : int
        Number of particles.
    seed : int
        Random seed of the run.
    resampling : str
        Resampling scheme of the run, used as grouping key.

    Returns
    -------
    dict
        JSON-serialisable summary. Pixel measures use hidden pixels only.

    Notes
    -----
    ``mse_hidden`` measures closeness to the original image, not the
    accuracy of the posterior approximation. ``mean_unique_parents`` is the
    average number of distinct ancestors chosen at a resampling step; it is
    the most direct trace of the noise added by a scheme.
    """
    X = result["particles"][:, hidden]
    W = result["weights"]
    df = result["diagnostics"]

    mean = W @ X
    variance = W @ (X - mean) ** 2
    collapsed = df.loc[df["unique_lineages"] == 1, "step"]
    transitions = df.iloc[1:]  # step 0 is the initialisation

    return {
        **CONFIG,
        "N": N,
        "seed": seed,
        "resampling": resampling,
        "resampling_rule": "aux ESS < N * ESSrmin",
        "ESSrmin": result["smc"].ESSrmin,
        "elapsed_s": float(result["elapsed"]),
        "log_norm_const": float(result["smc"].logLt),
        "mse_hidden": float(np.mean((mean - truth) ** 2)),
        "within_filter_var": float(variance.mean()),
        "mean_aux_ess_ratio": float(transitions["aux_ess_normalized"].mean()),
        "mean_unique_parents": float(transitions["unique_parents"].mean()),
        "final_lineages": int(df["unique_lineages"].iloc[-1]),
        "collapse_step": int(collapsed.iloc[0]) if len(collapsed) else None,
        "n_transitions": len(transitions),
        "n_resampled": int(transitions["resampled"].sum()),
        "final_ess": float(result["smc"].wgts.ESS),
    }


def check_saved_settings(summary_path, expected):
    """
    Stop if a finished run was made with other settings.

    Parameters
    ----------
    summary_path : pathlib.Path
        JSON summary of a finished run.
    expected : dict
        Settings that the saved summary must match.

    Raises
    ------
    SystemExit
        If any setting differs, to avoid mixing incompatible results.
    """
    saved = json.loads(summary_path.read_text())
    if any(saved.get(key) != value for key, value in expected.items()):
        raise SystemExit(
            f"{summary_path} was made with other settings. "
            "Move the old results or use --out-dir."
        )


def parse_args():
    """
    Read the command-line options.

    Returns
    -------
    argparse.Namespace
        ``smoke`` (bool) and ``out_dir`` (pathlib.Path or None).
    """
    parser = argparse.ArgumentParser(
        description="Experiment D: compare the resampling schemes of MCGdiff."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"quick check: N={SMOKE_N}, {SMOKE_N_STEPS} steps, one seed, "
        "all four schemes",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="results folder (default: Google Drive on Colab, "
        "src/results/resampling_study otherwise; '_smoke' is appended "
        "with --smoke)",
    )
    return parser.parse_args()


def main():
    """Run every (seed, scheme) pair that is not finished yet."""
    args = parse_args()

    out_dir = args.out_dir or default_results_dir()
    n_particles, seeds = N, SEEDS
    if args.smoke:
        CONFIG["n_steps"] = SMOKE_N_STEPS
        n_particles, seeds = SMOKE_N, SMOKE_SEEDS
        if args.out_dir is None:
            out_dir = smoke_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Results:", out_dir.resolve(), flush=True)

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

    expected = {**CONFIG, "N": n_particles, "ESSrmin": ESSRMIN}
    for seed in seeds:
        for resampling in RESAMPLING_METHODS:
            stem = run_stem(out_dir, resampling, seed)
            summary_path = stem.with_suffix(".json")
            # The JSON is written last, so it marks a complete run.
            if summary_path.exists():
                check_saved_settings(summary_path, expected)
                print(f"Skip {resampling} seed={seed} (already saved)", flush=True)
                continue

            print(f"Run  {resampling} seed={seed} ...", flush=True)
            checkpoint = stem.with_suffix(".ckpt")
            result = run_with_checkpoints(
                diffusion,
                image,
                mask,
                n_particles,
                seed,
                resampling,
                checkpoint,
                CHECKPOINT_EVERY,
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
            summary = summarize(result, hidden, truth, n_particles, seed, resampling)
            summary_path.write_text(json.dumps(summary, indent=2))
            checkpoint.unlink(missing_ok=True)

            print(
                f"     saved in {summary['elapsed_s'] / 60:.1f} min, "
                f"resampled {summary['n_resampled']}/{summary['n_transitions']} "
                f"transitions, logLt = {summary['log_norm_const']:.2f}",
                flush=True,
            )
            if summary["n_resampled"] != summary["n_transitions"]:
                print("     WARNING: resampling was not forced at every step.")


if __name__ == "__main__":
    main()
