"""
Experiment F: validate the MCGdiff weights on a Gaussian-mixture prior.

On images the true posterior is unknown, so one cannot tell whether MCGdiff
samples the right distribution. Here the prior is a mixture of 25 Gaussians
(Section 3 and Appendix B.3.1 of the paper). Two things become exact:

- the score of every noisy marginal, so the diffusion model needs no neural
  network (``gaussian_mixture.GMDiffusion``);
- the posterior of a noiseless linear inverse problem ``y = A x*``, which is
  a Gaussian mixture from which exact samples can be drawn.

The unchanged ``MCGdiff`` class is run on this exact-score model and its
samples are compared with exact posterior samples. The error that remains
comes from the SMC (and from the DDIM discretisation), not from a learned
score, so the experiment isolates the effect of the SMC weights.

How the samples are produced (one sample per independent filter)
----------------------------------------------------------------
A single particle filter with N = 64 particles ends, in practice, with all
its particles descending from one ancestor (a single lineage): its 64 final
particles are strongly dependent, so comparing them with the posterior would
measure the lack of diversity of ONE run, not the quality of MCGdiff.

As in the paper (several parallel filters with N = 64 to get many samples,
Section 3), each problem is therefore solved by ``R`` INDEPENDENT filters
with N = 64 particles each, and ONE sample is kept per filter (a draw from
its final weighted particles). The ``R`` samples are i.i.d. draws from the
law ``E[phi_0^N]`` of Proposition 2.2, which is exactly the object whose bias
is bounded there, so the comparison with the exact posterior measures this
bias at N = 64. N is unchanged: ``R`` is the number of filters, not of
particles.

Methods compared (same problem, same seed, same time grid)
----------------------------------------------------------
- ``exact``: ``R`` independent exact posterior samples, the Monte Carlo
  floor of a sample of the same size.
- ``mcgdiff``: ``R`` independent runs of the unchanged guided proposal and
  SMC weights.
- ``no_weights``: ``R`` runs of the same guided proposal with the SMC
  weights neutralised.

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
Computed on the ``R`` samples:
 ``sw``: sliced Wasserstein-2 distance to 10^4 exact posterior samples
  (the measure of Table 1 of the paper). Same random directions for every
  method of a given problem. With only ``R`` samples it is biased upward;
  the ``exact`` row gives the floor at the same sample size.
- ``mode_tv``, ``missed_mass``: total-variation distance between the share
  of samples in each mixture component and the exact component weights;
  posterior mass of the components that received no sample.
- ``mean_error``: RMS error of the posterior mean over the free coordinates.
- ``max_obs_error``: largest gap between the observed coordinates of the
  samples and ``y_bar`` (should be about 0).
- ``effective_modes``: ``1 / sum(post_w^2)``, how many posterior modes matter
  (describes the difficulty of the problem).
- SMC diagnostics, averaged over the ``R`` filters: ``mean_aux_ess_ratio``,
  ``min_aux_ess_ratio``, ``final_lineages``, ``frac_single_lineage``
  (share of filters that end with one lineage), ``collapse_step`` (median),
  ``n_resampled``, ``log_norm_const``, ``final_ess``.

Each seed draws a new prior (mixture weights), a new operator A and a new
observation y; all methods for a given seed share them, so comparisons are
paired. The number of particles is fixed to the project's default (N=64)
and there is no particle-count sweep. Each (problem, method) is saved as
soon as its ``R`` filters end, and finished ones are skipped when the script
is restarted. There is no mid-run checkpoint: a (problem, method) lasts
seconds to a few minutes (no network, no GPU), so the loss on a disconnection
is at most one of them.

Usage (from the repository root)::

    uv run python studies/experience_f/gaussian_mixture_study.py --smoke  # quick check first
    uv run python studies/experience_f/gaussian_mixture_study.py           # full study (R = 30 filters)
    uv run python studies/experience_f/gaussian_mixture_study.py --n-runs 100   # more filters per problem
    uv run python studies/experience_f/gaussian_mixture_study.py --n-seeds 3    # fewer problems per (d_x, d_y)
    uv run python studies/experience_f/gaussian_mixture_study.py --out-dir /some/folder

If the process stops, run the same command again: it resumes where it ended.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import particles

from mcgdiff_inpainting.diagnostics import SMCDiagnostics
from gaussian_mixture import (
    GMDiffusion,
    GuidedProposalNoWeights,
    SlicedWassersteinReference,
    linear_alphas_cumprod,
    make_problem,
    make_timesteps,
    mode_frequencies,
)
from mcgdiff_inpainting.mcgdiff import MCGdiff

ROOT = Path(__file__).resolve().parents[2]

CONFIG = {
    "n_particles": 64,
    "n_runs": 30,
    "n_steps": 20,
    "T": 1000,
    "eta": 1.0,
    "final_std": 0.01,
    "beta_start": 0.2,
    "beta_end": 1e-4,
    "spacing": 8.0,
    "operator": "random",
    "resampling": "systematic",
    "n_ref": 10_000,
    "n_proj": 500,
}

METHODS = {
    "exact": None,
    "mcgdiff": MCGdiff,
    "no_weights": GuidedProposalNoWeights,
}

PROBLEM_CONFIGS = [
    (8, 1),
    (8, 2),
    (8, 4),
    (80, 1),
    (80, 2),
    (80, 4),
    (800, 1),
    (800, 2),
    (800, 4),
]
N_PARTICLES = CONFIG["n_particles"]
SEEDS = list(range(30))

SMOKE_N_STEPS = 10
SMOKE_N_RUNS = 5
SMOKE_GRID = [(8, 2, 64)]
SMOKE_SEEDS = [0]

N_REFERENCE_PLOT = 2000  # reference points kept for the scatter plots

# Results are stored at the root of the repository.
DEFAULT_RESULTS_DIR = ROOT / "results" / "experiment_f"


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


def run_stem(out_dir, d_x, d_y, N, R, method, seed):
    """
    Return the common path, without suffix, of the files of one
    (problem, method) pair.

    Parameters
    ----------
    out_dir : pathlib.Path
        Results folder.
    d_x, d_y : int
        State and observation dimensions.
    N : int
        Number of particles of each filter.
    R : int
        Number of independent filters (= number of samples kept).
    method : str
        Key of ``METHODS``.
    seed : int
        Seed of the problem.

    Returns
    -------
    pathlib.Path
        For example ``out_dir / "dx0080_dy02_N0064_R030_mcgdiff_seed03"``;
        the run writes ``.json``, ``.npz`` and, for SMC methods, ``.csv``.
    """
    return out_dir / (
        f"dx{d_x:04d}_dy{d_y:02d}_N{N:04d}_R{R:03d}_{method}_seed{seed:02d}"
    )


def run_grid():
    """Return the Experiment-F problem dimensions at the fixed particle count."""
    return [(d_x, d_y, N_PARTICLES) for d_x, d_y in PROBLEM_CONFIGS]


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


def run_exact(problem, R, seed):
    """
    Draw ``R`` exact posterior samples (the Monte Carlo floor).

    Returns
    -------
    dict
        Same keys as ``run_filters``; ``diagnostics`` is None.
    """
    start = perf_counter()
    rng = np.random.default_rng([seed, problem.d_x, problem.d_y, 3, R])
    samples = problem.sample_posterior(R, rng)
    return {
        "samples": samples,
        "diagnostics": None,
        "log_norm_const": None,
        "final_ess": None,
        "elapsed": perf_counter() - start,
    }


def run_smc(problem, N, seed, method):
    """
    Run ONE particle filter on the exact-score diffusion model and keep
    one sample.

    Same steps as ``experiments.run_mcgdiff``, with ``GMDiffusion`` in
    place of the pretrained network.

    Parameters
    ----------
    problem : InverseProblem
        Problem to solve (SVD basis).
    N : int
        Number of particles of the filter.
    seed : int
        Seed of this filter (NumPy global generator, which ``particles``
        uses, and the draw of the kept particle).
    method : str
        Key of ``METHODS`` other than ``"exact"``.

    Returns
    -------
    dict
        ``sample`` (one particle in the SVD basis, drawn from the final
        weighted particles), ``diagnostics`` (DataFrame), ``log_norm_const``
        and ``final_ess``.
    """
    model_class = METHODS[method]
    np.random.seed(seed)

    alphas_cumprod = linear_alphas_cumprod(
        T=CONFIG["T"],
        beta_start=CONFIG["beta_start"],
        beta_end=CONFIG["beta_end"],
    )
    diffusion = GMDiffusion(
        problem.prior_rot,
        eta=CONFIG["eta"],
        final_std=CONFIG["final_std"],
        alphas_cumprod=alphas_cumprod,
    )
    flat_mask = np.zeros(problem.d_x, dtype=bool)
    flat_mask[: problem.d_y] = True
    timesteps = make_timesteps(n_steps=CONFIG["n_steps"], alphas_cumprod=alphas_cumprod)
    fk = model_class(diffusion, problem.y_bar, flat_mask, timesteps)
    # Match the shared experiments.run_mcgdiff pipeline: do not override
    # particles.SMC defaults such as ESSrmin.
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=CONFIG["resampling"],
        store_history=False,  # only the final particles are needed here
        verbose=False,
    )
    diagnostics = SMCDiagnostics(N)
    for k, _ in enumerate(smc):
        diagnostics.update(smc=smc, k=k, diffusion_t=timesteps[k])

    # The last transition does not always resample: draw ONE particle
    # from the final weighted particles.
    idx = np.random.default_rng([seed, 4]).choice(N, p=smc.W)
    return {
        "sample": smc.X[idx].copy(),
        "diagnostics": diagnostics.to_dataframe(),
        "log_norm_const": float(smc.logLt),
        "final_ess": float(smc.wgts.ESS),
    }


def run_filters(problem, N, R, seed, method):
    """
    Run ``R`` independent filters of ``N`` particles; keep one sample each.

    Parameters
    ----------
    problem : InverseProblem
        Problem to solve.
    N : int
        Number of particles of each filter.
    R : int
        Number of independent filters.
    seed : int
        Seed of the problem; the seed of filter ``r`` is derived from
        ``(seed, d_x, d_y, r)``, the same for every method (paired runs).
    method : str
        Key of ``METHODS`` other than ``"exact"``.

    Returns
    -------
    dict
        ``samples`` (R samples in the SVD basis, one per filter),
        ``diagnostics`` (DataFrame of all filters, column ``run``),
        ``log_norm_const`` and ``final_ess`` (arrays of length R),
        ``elapsed`` (seconds for the R filters).
    """
    start = perf_counter()
    runs = []
    for r in range(R):
        run_seed = int(
            np.random.SeedSequence(
                [seed, problem.d_x, problem.d_y, 5, r]
            ).generate_state(1)[0]
        )
        runs.append(run_smc(problem, N, run_seed, method))
    return {
        "samples": np.stack([run["sample"] for run in runs]),
        "diagnostics": pd.concat(
            [run["diagnostics"].assign(run=r) for r, run in enumerate(runs)],
            ignore_index=True,
        ),
        "log_norm_const": np.array([run["log_norm_const"] for run in runs]),
        "final_ess": np.array([run["final_ess"] for run in runs]),
        "elapsed": perf_counter() - start,
    }


def summarize(result, problem, sw, d_x, d_y, N, R, seed, method):
    """
    Compute the scalar measures of one (problem, method) pair.

    Parameters
    ----------
    result : dict
        Output of ``run_filters`` or ``run_exact``.
    problem : InverseProblem
        Problem the run solves.
    sw : SlicedWassersteinReference
        Distance to the exact reference sample.
    d_x, d_y, N, R, seed : int
        Identify the run.
    method : str
        Key of ``METHODS``.

    Returns
    -------
    tuple
        ``(summary, frequencies)``: JSON-serialisable summary and the
        empirical share of the ``R`` samples in each mixture component.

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
    df = result["diagnostics"]

    summary = {
        **CONFIG,
        "d_x": d_x,
        "d_y": d_y,
        "N": N,
        "R": R,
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
    if df is not None:
        transitions = df[df["step"] > 0]  # step 0 is the initialisation
        last = df.groupby("run")["unique_lineages"].last()
        collapse = [
            g.loc[g["unique_lineages"] == 1, "step"].min() for _, g in df.groupby("run")
        ]  # NaN when a filter never collapses
        summary.update(
            log_norm_const=float(np.mean(result["log_norm_const"])),
            mean_aux_ess_ratio=float(transitions["aux_ess_normalized"].mean()),
            min_aux_ess_ratio=float(transitions["aux_ess_normalized"].min()),
            final_lineages=float(last.mean()),
            frac_single_lineage=float((last == 1).mean()),
            collapse_step=(
                None if np.all(np.isnan(collapse)) else float(np.nanmedian(collapse))
            ),
            n_transitions=int(transitions["step"].nunique()),
            n_resampled=float(transitions.groupby("run")["resampled"].sum().mean()),
            final_ess=float(np.mean(result["final_ess"])),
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
        ``smoke`` (bool), ``out_dir`` (pathlib.Path or None),
        ``n_seeds`` (int or None) and ``n_runs`` (int or None).
    """
    parser = argparse.ArgumentParser(
        description="Experiment F: MCGdiff weights on a Gaussian-mixture prior."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"quick check: {SMOKE_N_STEPS} steps, {SMOKE_N_RUNS} filters, "
        "one problem, one seed, all three methods",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="results folder (default: results/experiment_f at the root of the "
        "repository; '_smoke' is appended with --smoke)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=None,
        help=f"number of seeds, i.e. problems per (d_x, d_y) "
        f"(default {len(SEEDS)}); seeds are 0, 1, ...",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=None,
        help=f"independent filters (N=64 particles) per problem, one sample "
        f"each (default {CONFIG['n_runs']})",
    )
    return parser.parse_args()


def main():
    """Run every unfinished (seed, problem dimension, method) combination."""
    args = parse_args()

    out_dir = args.out_dir or DEFAULT_RESULTS_DIR
    grid, seeds = run_grid(), SEEDS
    if args.n_seeds is not None:
        seeds = list(range(args.n_seeds))
    if args.n_runs is not None:
        CONFIG["n_runs"] = args.n_runs
    if args.smoke:
        CONFIG["n_steps"] = SMOKE_N_STEPS
        if args.n_runs is None:
            CONFIG["n_runs"] = SMOKE_N_RUNS
        grid, seeds = SMOKE_GRID, SMOKE_SEEDS
        if args.out_dir is None:
            out_dir = smoke_dir(out_dir)
    R = CONFIG["n_runs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Results:", out_dir.resolve(), flush=True)
    print(
        f"{len(seeds)} seeds x {len(grid)} problem dimensions x "
        f"{len(METHODS)} methods, R={R} independent filters of N={N_PARTICLES} "
        "particles per problem",
        flush=True,
    )

    for seed in seeds:
        for d_x, d_y, N in grid:
            for method in METHODS:
                stem = run_stem(out_dir, d_x, d_y, N, R, method, seed)
                summary_path = stem.with_suffix(".json")
                label = f"d_x={d_x} d_y={d_y} N={N} R={R} {method} seed={seed}"
                # The JSON is written last, so it marks a complete run.
                if summary_path.exists():
                    check_saved_settings(summary_path, CONFIG)
                    print(f"Skip {label} (already saved)", flush=True)
                    continue

                print(f"Run  {label} ...", flush=True)
                cache = get_problem(d_x, d_y, seed)
                problem = cache["problem"]
                if method == "exact":
                    result = run_exact(problem, R, seed)
                else:
                    result = run_filters(problem, N, R, seed, method)

                summary, freq = summarize(
                    result, problem, cache["sw"], d_x, d_y, N, R, seed, method
                )
                np.savez_compressed(
                    stem.with_suffix(".npz"),
                    samples_x2=problem.to_original_basis(result["samples"])[:, :2],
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
