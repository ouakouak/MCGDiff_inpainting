"""
Experiment F: validate the MCGdiff weights on a Gaussian-mixture prior.

On images the true posterior is unknown, so one cannot tell whether MCGdiff
samples the right distribution. Here the prior is a mixture of 25 Gaussians
(Section 3 and Appendix B.3.1 of the paper). Two things become exact:

- the score of every noisy marginal, so the diffusion model needs no neural
  network (``mcgdiff_inpainting.gaussian_mixture.GMDiffusion``);
- the posterior of a noiseless linear inverse problem ``y = A x*``, which is
  a Gaussian mixture from which exact samples can be drawn.

The unchanged ``MCGdiff`` class is run on this exact-score model and its
samples are compared with exact posterior samples. The error that remains
comes from the SMC (and from the DDIM discretisation), not from a learned
score, so the experiment isolates the effect of the SMC weights.

Methods compared (same problem, same seed, same time grid)
----------------------------------------------------------
- ``exact``: independent exact posterior samples, used as the Monte Carlo
  reference floor.
- ``mcgdiff``: the unchanged guided proposal and SMC weights.
- ``no_weights``: the same guided proposal with the SMC weights neutralised.

The project default ``final_std=0.01`` is used for both SMC methods. It is
not treated as a separate experimental variable.

Why the SVD basis
-----------------
For a general A, Section 2.1 rewrites the problem in the basis of the SVD
of A, where it becomes an inpainting of the first ``d_y`` coordinates. The
prior stays a Gaussian mixture there (``V`` is orthonormal and the component
covariances are the identity), so the existing inpainting ``MCGdiff`` class
applies as is.

Measures saved for each run
---------------------------
- ``sw``: sliced Wasserstein-2 distance to 10^4 exact posterior samples
  (the measure of Table 1 of the paper). Same random directions for every
  method of a given problem.
- ``mode_tv``, ``missed_mass``: total-variation distance between the share
  of samples in each mixture component and the exact component weights;
  posterior mass of the components that received no sample.
- ``mean_error``: RMS error of the posterior mean over the free coordinates.
- ``max_obs_error``: largest gap between the observed coordinates of the
  samples and ``y_bar`` (should be about 0).
- ``effective_modes``: ``1 / sum(post_w^2)``, how many posterior modes matter
  (describes the difficulty of the problem).
- SMC diagnostics as in the other experiments: ``mean_aux_ess_ratio``,
  ``final_lineages``, ``collapse_step``, ``n_resampled``, ``log_norm_const``.

Each seed draws a new prior (mixture weights), a new operator A and a new
observation y; all methods for a given seed share them, so comparisons are
paired. The number of particles is fixed to the project's default (N=64).
There is no particle-count sweep. Each run is saved as soon as it ends and finished runs are
skipped when the script is restarted. There is no mid-run checkpoint: a
run lasts seconds (no network, no GPU), so the loss on a disconnection is
at most one run.

Usage (from the MCGDiff_inpainting folder)::

    python src/run_gm_study.py --smoke      # quick check first
    python src/run_gm_study.py              # full study
    python src/run_gm_study.py --n-seeds 3  # fewer seeds
    python src/run_gm_study.py --out-dir /some/folder

If the process stops, run the same command again: it resumes where it ended.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import particles

from mcgdiff_inpainting.diagnostics import SMCDiagnostics
from mcgdiff_inpainting.gaussian_mixture import (
    GMDiffusion,
    GuidedProposalNoWeights,
    SlicedWassersteinReference,
    linear_alphas_cumprod,
    make_problem,
    make_timesteps,
    mode_frequencies,
)
from mcgdiff_inpainting.mcgdiff import MCGdiff

SRC = Path(__file__).resolve().parent

# Settings shared by all runs; written in every JSON summary and checked
# when a finished run is found on disk.
CONFIG = {
    # Defaults inherited from mcgdiff_inpainting.experiments.run_mcgdiff.
    "n_particles": 64,
    "n_steps": 100,
    "eta": 1.0,
    "final_std": 0.01,
    "beta_start": 1e-4,
    "beta_end": 0.02,
    # Parameters specific to the Gaussian-mixture test problem.
    "spacing": 8.0,
    "operator": "random",
    "resampling": "systematic",
    "n_ref": 10_000,
    "n_proj": 500,
}

# The only comparison in Experiment F: exact reference, weighted MCGdiff,
# and the same guided proposal with its weights removed.
METHODS = {
    "exact": None,
    "mcgdiff": MCGdiff,
    "no_weights": GuidedProposalNoWeights,
}

# Problem dimensions used for Experiment F. N is deliberately fixed.
PROBLEM_CONFIGS = [(8, 1), (8, 2), (8, 4), (80, 1), (80, 2), (80, 4),
                   (800, 1), (800, 2), (800, 4)]
N_PARTICLES = CONFIG["n_particles"]
SEEDS = list(range(30))

# Smaller settings used by --smoke to check the whole pipeline quickly.
SMOKE_N_STEPS = 10
SMOKE_GRID = [(8, 2, 64)]
SMOKE_SEEDS = [0]

N_REFERENCE_PLOT = 2000  # reference points kept for the scatter plots

# Results location: Google Drive on Colab (survives a runtime reset),
# the repository otherwise.
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_RESULTS = DRIVE_ROOT / "mcgdiff" / "results" / "gm_study"
LOCAL_RESULTS = SRC / "results" / "gm_study"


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


def run_stem(out_dir, d_x, d_y, N, method, seed):
    """
    Return the common path, without suffix, of the files of one run.

    Parameters
    ----------
    out_dir : pathlib.Path
        Results folder.
    d_x, d_y : int
        State and observation dimensions.
    N : int
        Number of particles (or of exact samples for ``exact``).
    method : str
        Key of ``METHODS``.
    seed : int
        Random seed of the run (also the seed of the problem).

    Returns
    -------
    pathlib.Path
        For example ``out_dir / "dx0080_dy02_N0064_mcgdiff_seed03"``; the
        run writes ``.json``, ``.npz`` and, for SMC methods, ``.csv``.
    """
    return out_dir / f"dx{d_x:04d}_dy{d_y:02d}_N{N:04d}_{method}_seed{seed:02d}"


def run_grid():
    """Return the Experiment-F problem dimensions at the fixed particle count."""
    return [(d_x, d_y, N_PARTICLES) for d_x, d_y in PROBLEM_CONFIGS]


# The problem and its reference sample depend on (d_x, d_y, seed) only, so
# they are built once and reused by all methods and all N of that problem.
_problem_cache = {}


def get_problem(d_x, d_y, seed):
    """
    Build (or reuse) the problem, the reference sample and the SW reference.

    Parameters
    ----------
    d_x, d_y, seed : int
        Identify the problem.

    Returns
    -------
    dict
        ``problem`` (InverseProblem), ``sw`` (SlicedWassersteinReference),
        ``reference_x2`` (first two original coordinates of some exact
        samples, for plots).
    """
    key = (d_x, d_y, seed)
    if _problem_cache.get("key") != key:
        problem = make_problem(d_x, d_y, seed, CONFIG["spacing"], CONFIG["operator"])
        reference = problem.sample_posterior(
            CONFIG["n_ref"], np.random.default_rng([seed, d_x, d_y, 1])
        )
        sw = SlicedWassersteinReference(
            reference, CONFIG["n_proj"], np.random.default_rng([seed, d_x, d_y, 2])
        )
        reference_x2 = reference[:N_REFERENCE_PLOT] @ problem.Vbar[:2].T
        _problem_cache.clear()
        _problem_cache.update(
            key=key, problem=problem, sw=sw, reference_x2=reference_x2
        )
    return _problem_cache


def run_exact(problem, N, seed):
    """
    Draw ``N`` exact posterior samples (the Monte Carlo floor).

    Returns
    -------
    dict
        Same keys as ``run_smc``; ``smc``, ``weights`` and
        ``diagnostics`` are None / uniform.
    """
    start = perf_counter()
    rng = np.random.default_rng([seed, problem.d_x, problem.d_y, 3, N])
    samples = problem.sample_posterior(N, rng)
    return {
        "smc": None,
        "samples": samples,
        "weights": np.full(N, 1.0 / N),
        "diagnostics": None,
        "elapsed": perf_counter() - start,
    }


def run_smc(problem, N, seed, method):
    """
    Run one particle filter on the exact-score diffusion model.

    Same steps as ``experiments.run_mcgdiff``, with ``GMDiffusion`` in
    place of the pretrained network.

    Parameters
    ----------
    problem : InverseProblem
        Problem to solve (SVD basis).
    N : int
        Number of particles.
    seed : int
        Random seed for NumPy (``particles`` uses the global generator).
    method : str
        Key of ``METHODS`` other than ``"exact"``.

    Returns
    -------
    dict
        ``smc``, ``samples`` (N equal-weight samples in the SVD basis,
        obtained by resampling the final particles with their weights),
        ``weights`` (final SMC weights), ``diagnostics`` (DataFrame) and
        ``elapsed`` (seconds).
    """
    model_class = METHODS[method]
    np.random.seed(seed)

    diffusion = GMDiffusion(
        problem.prior_rot,
        eta=CONFIG["eta"],
        final_std=CONFIG["final_std"],
        alphas_cumprod=linear_alphas_cumprod(
            beta_start=CONFIG["beta_start"], beta_end=CONFIG["beta_end"]
        ),
    )
    flat_mask = np.zeros(problem.d_x, dtype=bool)
    flat_mask[: problem.d_y] = True
    timesteps = make_timesteps(n_steps=CONFIG["n_steps"])
    fk = model_class(diffusion, problem.y_bar, flat_mask, timesteps)
    # Match the shared experiments.run_mcgdiff pipeline: do not override
    # particles.SMC defaults such as ESSrmin.
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=CONFIG["resampling"],
        store_history=True,
        verbose=False,
    )
    diagnostics = SMCDiagnostics(N)

    start = perf_counter()
    for k, _ in enumerate(smc):
        diagnostics.update(smc=smc, k=k, diffusion_t=timesteps[k])
    elapsed = perf_counter() - start

    # The last transition does not always resample: turn the weighted
    # particles into N equal-weight samples before comparing with the truth.
    weights = smc.W.copy()
    idx = np.random.default_rng([seed, 4]).choice(N, size=N, p=weights)
    return {
        "smc": smc,
        "samples": smc.X[idx].copy(),
        "weights": weights,
        "diagnostics": diagnostics.to_dataframe(),
        "elapsed": elapsed,
    }


def summarize(result, problem, sw, d_x, d_y, N, seed, method):
    """
    Compute the scalar measures of one run.

    Parameters
    ----------
    result : dict
        Output of ``run_smc`` or ``run_exact``.
    problem : InverseProblem
        Problem the run solves.
    sw : SlicedWassersteinReference
        Distance to the exact reference sample.
    d_x, d_y, N, seed : int
        Identify the run.
    method : str
        Key of ``METHODS``.

    Returns
    -------
    tuple
        ``(summary, frequencies)``: JSON-serialisable summary and the
        empirical share of samples in each mixture component.

    Notes
    -----
    Everything is computed in the SVD basis, which is an isometry of the
    original space (and the sliced Wasserstein distance is invariant under
    rotations). ``mode_tv`` includes a small assignment error shared by
    all methods, visible in the ``exact`` floor.

    The settings of ``CONFIG`` (including ``final_std``) are stored as they
    are for every method, ``exact`` included, so that
    ``check_saved_settings`` finds the same values when the script is
    restarted. ``final_std`` is simply not used by the exact sampler.
    """
    x_bar = result["samples"]
    freq = mode_frequencies(x_bar, problem.prior_rot)
    exact_mean = problem.exact_mean()
    smc, df = result["smc"], result["diagnostics"]

    summary = {
        **CONFIG,
        "d_x": d_x,
        "d_y": d_y,
        "N": N,
        "seed": seed,
        "method": method,
        "elapsed_s": float(result["elapsed"]),
        "sw": sw.distance(x_bar),
        "mode_tv": 0.5 * float(np.abs(freq - problem.post_w).sum()),
        "missed_mass": float(problem.post_w[freq == 0].sum()),
        "n_modes_visited": int((freq > 0).sum()),
        "mean_error": float(
            np.sqrt(np.mean((x_bar[:, d_y:].mean(axis=0) - exact_mean[d_y:]) ** 2))
        ),
        "max_obs_error": float(np.abs(x_bar[:, :d_y] - problem.y_bar).max()),
        "effective_modes": problem.effective_modes,
        "n_posterior_modes_above_1pct": int((problem.post_w > 0.01).sum()),
    }
    if smc is not None:
        collapsed = df.loc[df["unique_lineages"] == 1, "step"]
        transitions = df.iloc[1:]  # step 0 is the initialisation
        summary.update(
            log_norm_const=float(smc.logLt),
            mean_aux_ess_ratio=float(transitions["aux_ess_normalized"].mean()),
            min_aux_ess_ratio=float(transitions["aux_ess_normalized"].min()),
            final_lineages=int(df["unique_lineages"].iloc[-1]),
            collapse_step=int(collapsed.iloc[0]) if len(collapsed) else None,
            n_transitions=len(transitions),
            n_resampled=int(transitions["resampled"].sum()),
            final_ess=float(smc.wgts.ESS),
        )
    return summary, freq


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
        ``smoke`` (bool), ``out_dir`` (pathlib.Path or None) and
        ``n_seeds`` (int or None).
    """
    parser = argparse.ArgumentParser(
        description="Experiment F: MCGdiff weights on a Gaussian-mixture prior."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"quick check: {SMOKE_N_STEPS} steps, one problem, one seed, "
        "all three methods",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="results folder (default: Google Drive on Colab, "
        "src/results/gm_study otherwise; '_smoke' is appended with --smoke)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=None,
        help=f"number of seeds (default {len(SEEDS)}); seeds are 0, 1, ...",
    )
    return parser.parse_args()


def main():
    """Run every unfinished (seed, problem dimension, method) combination."""
    args = parse_args()

    out_dir = args.out_dir or default_results_dir()
    grid, seeds = run_grid(), SEEDS
    if args.n_seeds is not None:
        seeds = list(range(args.n_seeds))
    if args.smoke:
        CONFIG["n_steps"] = SMOKE_N_STEPS
        grid, seeds = SMOKE_GRID, SMOKE_SEEDS
        if args.out_dir is None:
            out_dir = smoke_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Results:", out_dir.resolve(), flush=True)
    print(
        f"{len(seeds)} seeds x {len(grid)} problem dimensions x "
        f"N={N_PARTICLES} x {len(METHODS)} methods",
        flush=True,
    )

    for seed in seeds:
        for d_x, d_y, N in grid:
            for method in METHODS:
                stem = run_stem(out_dir, d_x, d_y, N, method, seed)
                summary_path = stem.with_suffix(".json")
                label = f"d_x={d_x} d_y={d_y} N={N} {method} seed={seed}"
                # The JSON is written last, so it marks a complete run.
                if summary_path.exists():
                    check_saved_settings(summary_path, CONFIG)
                    print(f"Skip {label} (already saved)", flush=True)
                    continue

                print(f"Run  {label} ...", flush=True)
                cache = get_problem(d_x, d_y, seed)
                problem = cache["problem"]
                if method == "exact":
                    result = run_exact(problem, N, seed)
                else:
                    result = run_smc(problem, N, seed, method)

                summary, freq = summarize(
                    result, problem, cache["sw"], d_x, d_y, N, seed, method
                )
                np.savez_compressed(
                    stem.with_suffix(".npz"),
                    samples_x2=problem.to_original_basis(result["samples"])[:, :2],
                    weights=result["weights"],
                    mode_frequencies=freq,
                    posterior_weights=problem.post_w,
                    prior_weights=problem.prior.weights,
                    component_means_x2=problem.prior.means[:, :2],
                    reference_x2=cache["reference_x2"],
                )
                if result["diagnostics"] is not None:
                    result["diagnostics"].to_csv(stem.with_suffix(".csv"), index=False)
                summary_path.write_text(json.dumps(summary, indent=2))

                print(
                    f"     saved in {summary['elapsed_s']:.1f} s, "
                    f"SW = {summary['sw']:.2f}, mode TV = {summary['mode_tv']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
