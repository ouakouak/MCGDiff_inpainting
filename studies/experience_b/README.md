# Experiment B — Number of particles

`particle_count.py` runs the study; `analysis.ipynb` reads the completed runs and
performs no simulation.

## Question

What changes when MCGdiff is given more particles? The study measures, as a function
of N, the reconstruction quality, the diversity of the reconstructions, the
variability of the SMC estimates across independent runs, and the computational cost.

## Protocol

- **N:** 128, 64, 32, 16, 8 (run in this order).
- **Images:** default study on CIFAR-10 test image 6; with `--images`, the first image
  of each class in `studies/shared/cifar10_test_20_seed42.json` (885, 4378, 837, 916,
  7132, 5222, 4650, 1878, 6602, 5335), each checked against its SHA-256 hash.
  `--per-class 2` uses all 20 images and reuses the runs already done for the first 10.
- **Seeds:** 0–4. Seeds form the outer loop, then images, then N, so a study stopped
  early stays balanced.
- **Shared settings:** 8×8 square mask in the **top-left corner** (as in experiment C),
  100 diffusion transitions, eta = 1, final_std = 0.01, systematic resampling when the
  auxiliary ESS falls below N/2 (`ESSrmin = 0.5`, the shared threshold).
- **Model:** `google/ddpm-cifar10-32`.

Completed study: 10 images × 5 seeds × 5 values of N = 250 runs, on Google Colab
(T4 GPU, batch size 64).

## Installation and execution

From the repository root:

```bash
uv sync --frozen --extra notebooks --python 3.11
uv run --frozen --extra notebooks python studies/experience_b/particle_count.py --smoke --images
uv run --frozen --extra notebooks python studies/experience_b/particle_count.py --images
```

- `--smoke`: N = 4, 10 steps, seed 0 (2 images with `--images`), written to a separate
  `smoke_*` folder.
- `--images`, `--per-class {1,2}`: shared images, 10 (default) or 20.
- `--out-dir`: results folder (for example on Google Drive).
- `--batch-size`: particles per network call (8 by default, 64 on a GPU). It changes
  the speed, not the settings.

Repeat the same command after an interruption: finished runs are skipped, and a run in
progress resumes from its last checkpoint (every 25 transitions, with the NumPy and
PyTorch random states). A finished run found with other settings stops the script
instead of being mixed in.

## Output files (not committed)

Results go to `results/experiment_b/particle_study/` (image 6) or
`results/experiment_b/particle_images/` (shared images). One set of files per run,
named `N0128_seed00` (image 6) or `img0885_N0128_seed00` (shared images):

- `.json`: settings and scalar measures; written last, it marks a finished run;
- `.csv`: SMC diagnostics at each diffusion step (auxiliary ESS, maximum auxiliary
  weight, resampling, distinct ancestors, surviving lineages);
- `.npz`: final particles, weights, timesteps, original image and mask;
- `.ckpt`: restart state while a run is in progress (deleted when it ends).

## Analysis

`analysis.ipynb` reads the `.json`, `.csv` and `.npz` files. Set `RESULTS` in its
loading cell to the results folder. Pixel measures are converted from the model scale
[−1, 1] to **[0, 1]**, the scale chosen by the group: MSE and variances are divided by 4.

Because every image reuses the same seeds, confidence intervals are computed over the
5 seeds (images averaged within each seed), not over the 50 runs per N. The spread of
the log normalising constant gets bootstrap 95% intervals that redraw seeds.

Measures:

- `mse_hidden`: MSE on the hidden pixels between the weighted mean of the particles and
  the original image. It measures closeness to the original, not posterior accuracy.
- variance across seeds: variance between independent runs of the reconstruction of the
  hidden pixels, computed within each image and averaged over images;
- `within_filter_var`: weighted variance of the hidden pixels inside one run;
- `log_norm_const`: SMC estimate of the log normalising constant (`smc.logLt`);
- `collapse_step`: first step at which a single initial lineage remains;
- `elapsed_s`: run time.

## Results (shared images, 250 runs)

- **Collapse:** every run ends with a single lineage, within 1 to 6 steps, at every N.
  For a given N and seed, all 10 images collapse at the same step (25 of 25
  combinations): the collapse depends on the random draws, not on the image.
- **Diversity:** a run returns essentially one reconstruction. The pixel standard
  deviation is about 0.005 within a run (the noise of the last step) against 0.07 to
  0.10 across seeds, whatever N.
- **Quality:** the MSE on the hidden pixels does not change with N (0.023 to 0.028 on
  [0, 1]; 95% intervals overlap).
- **Cost:** linear in N, about 5.4 s + 0.74 s × N per run (T4, batch 64).
- **Normalising constant:** the spread of the log estimate decreases on average
  (874 → 635), far below the 1/√N rate, and the bootstrap intervals overlap for every
  pair of N: not significant with 5 seeds.

**Conclusion:** in this inpainting problem, increasing N beyond small values brings no
measurable benefit for its cost; several independent runs with small N are a better use
of compute. This agrees with the paper's use of several parallel filters with N = 64.

**Limitations:** 5 seeds per image; final_std = 0.01 at the last step instead of the
paper's σ₁²; adaptive resampling instead of resampling at every step (Algorithm 1);
a single mask (8×8, top left); no accuracy measure, since the true posterior on
CIFAR-10 is unknown.

## References

- G. Cardoso, Y. Janati El Idrissi, S. Le Corff, E. Moulines (2023). *Monte Carlo guided
  Diffusion for Bayesian linear inverse problems*. arXiv:2308.07983.
- N. Chopin, O. Papaspiliopoulos (2020). *An Introduction to Sequential Monte Carlo*.
  Springer.
