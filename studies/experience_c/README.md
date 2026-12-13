# Experiment C — Resampling schemes

`resampling_methods.py` runs the study; `analysis.ipynb` (image 6) and
`analysis_images.ipynb` (shared images) launch it and analyse the completed runs.

## Question

The four resampling schemes of `particles` (multinomial, residual, stratified,
systematic) are unbiased (E[O^n] = N W^n) and differ only in the noise they add when
they select ancestors. Theory predicts multinomial ≫ residual ≳ stratified ≈ systematic
(Gerber, Chopin and Whiteley, 2019). The experiment measures this noise inside MCGdiff,
everything else being equal.

## Protocol

- **Resampling forced at every step** (`ESSrmin = 1.0`, instead of the shared threshold
  0.5), so that the four schemes resample at the same steps. MCGdiff is a fully adapted
  auxiliary particle filter: after each resampling the weights are uniform and the
  standard ESS equals N for every scheme, so it cannot compare them. Every run records
  `n_resampled == n_transitions` as a check.
- **Measures:** distinct ancestors kept by each resampling step (`mean_unique_parents`),
  the direct trace of the scheme; standard deviation of `smc.logLt` across independent
  runs; auxiliary ESS, surviving lineages, `mse_hidden` and run time.
- **Shared settings:** N = 64, 100 diffusion transitions, eta = 1, final_std = 0.01,
  8×8 square mask in the **top-left corner** (as in experiment B; experiment D uses
  central masks).
- **Model:** `google/ddpm-cifar10-32`. The revision found in the caches used is
  `267b167dc01f0e4e61923ea244e8b988f84deb80`, the one pinned by experiment D. Summaries
  written by the current version record it (`model_revision`); the 320 existing runs
  predate this field.

Two studies:

| Study | Images | Seeds | Runs | Default local output |
|---|---|---|---|---|
| Image 6 (default) | CIFAR-10 test image 6 | 0–29 | 120 | `results/experiment_c/` |
| Shared images (`--images`) | first image of each class in `studies/shared/cifar10_test_20_seed42.json` (885, 4378, 837, 916, 7132, 5222, 4650, 1878, 6602, 5335) | 0–4 | 200 | `results/experiment_c_images/` |

The 10 images were fixed by this rule before any run (`--per-class 2` uses all 20).
Each image is checked against the SHA-256 hash stored in the shared selection. Seeds
are the outer loop, so a study stopped early stays balanced across schemes and images;
the same seed gives the same initial particles to every scheme (paired comparisons).

## Installation and execution

From the repository root:

```bash
uv sync --frozen --extra notebooks --python 3.11
uv run --frozen --extra notebooks python studies/experience_c/resampling_methods.py --smoke
uv run --frozen --extra notebooks python studies/experience_c/resampling_methods.py
uv run --frozen --extra notebooks python studies/experience_c/resampling_methods.py --images
```

`--smoke` checks the whole pipeline in a few minutes (N = 16, 10 steps, one seed) in a
separate `_smoke` folder. Other options: `--out-dir`, `--n-seeds`, `--per-class`,
`--batch-size` (particles per network call: 8 by default for image 6, 64 for the shared
images; it changes speed, not the settings). Repeat the same command after an
interruption: finished runs are skipped, and a run in progress resumes from its last
checkpoint (every 25 transitions, with the NumPy and PyTorch random states). A finished
run found with other settings stops the script instead of being mixed in.

The notebooks also run on Google Colab and Kaggle (links and instructions at the top of
each). On Colab, results are written to `MyDrive/mcgdiff/results/resampling_study` and
`.../resampling_images`, and CIFAR-10 and the model are cached on Drive. On Kaggle
("Save & Run All"), results are written to `/kaggle/working/results/resampling_images`
and zipped into `resampling_images.zip`. To analyse saved results without computing,
set `RUN_STUDY = False`.

## Output files (not committed)

One set of files per run, named `<scheme>_seedSS` (image 6) or
`imgIIII_<scheme>_seedSS` (shared images):

- `.json`: settings, scalar measures and environment (git commit, model revision,
  library versions, GPU, batch size); written last, it marks a finished run;
- `.csv`: SMC diagnostics at each diffusion step (auxiliary ESS, maximum auxiliary
  weight, resampling, distinct ancestors, surviving lineages);
- `.npz`: final particles, weights, timesteps, original image and mask;
- `.ckpt`: restart state while a run is in progress (deleted when it ends).

## Reproducibility and cost

NumPy and PyTorch seeds are fixed for every run and cuDNN runs in deterministic mode:
on the same hardware and software, a rerun gives the same `logLt` to the last digit
(checked). Another GPU or library version can change the last digits, not the
statistics.

| Study | Platform | Batch | Time per run |
|---|---|---|---|
| Image 6, 120 runs | Google Colab, T4 | 8 | about 92 s of computation (about 1.8 min with the saves to Drive) |
| Shared images, 200 runs | Kaggle, T4, PyTorch 2.11 | 64 | about 49 s |

## Analysis

`analysis.ipynb` and `analysis_images.ipynb` read the saved summaries and diagnostics
and run no simulation when `RUN_STUDY = False`. They show the forcing check, degeneracy
over diffusion time, the standard deviation of logLt with bootstrap intervals, distinct
ancestors, reconstruction quality and reconstruction grids. The cell "Statistical
tests" of `analysis.ipynb` recomputes every p-value quoted for image 6: ANOVA and
Brown–Forsythe on logLt, pairwise F and Brown–Forsythe tests in the direction predicted
by theory, Kruskal–Wallis and paired Wilcoxon tests on the distinct ancestors, and the
power analysis that motivated 30 seeds. For the shared images, logLt variances are
computed within each image and pooled (40 degrees of freedom per scheme), with Friedman
tests using images as blocks.

## References

- G. Cardoso, Y. Janati El Idrissi, S. Le Corff, E. Moulines (2023). *Monte Carlo guided
  Diffusion for Bayesian linear inverse problems*. arXiv:2308.07983.
- M. Gerber, N. Chopin, N. Whiteley (2019). *Negative association, ordering and
  convergence of resampling methods*. The Annals of Statistics, 47(4), 2236–2260.
- N. Chopin, O. Papaspiliopoulos (2020). *An Introduction to Sequential Monte Carlo*.
  Springer, chapter 9.
