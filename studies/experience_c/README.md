# Experiment C — Mask geometry

This experiment investigates the influence of mask geometry on reconstruction accuracy, particle diversity and SMC degeneracy in noiseless image inpainting.

Two complementary studies are conducted:

- **Mask position:** varying the spatial position of a fixed-size square mask.
- **Mask size:** varying the size of a central square mask.

Both studies use the same shared CIFAR-10 image selection and are maintained independently.

## 1. Mask position

`mask_positions.py` runs the position study; `analysis.ipynb` reads completed runs.

### Protocol

- CIFAR-10 test selection: `studies/shared/cifar10_test_20_seed42.json`, two images per class, drawn once with selection seed 42. The runner checks image labels against the shared manifest.
- Nine spatial positions: `top_left`, `top`, `top_right`, `left`, `center`, `right`, `bottom_left`, `bottom`, `bottom_right`.
- Fixed square mask size: 8 × 8 pixels.
- Five simulation seeds: 0–4; 20 images × 9 positions × 5 seeds = 900 runs.
- 32 particles, 100 diffusion transitions, eta=1, final_std=0.01.
- Systematic resampling.
- Model: `google/ddpm-cifar10-32`.
- UNet batch size: 8.
- Existing experiment: 900 completed runs on Onyxia using an NVIDIA A2 GPU, with no failed runs.

The number of missing coordinates remains constant across positions (192 RGB values), allowing the spatial influence of the mask to be studied independently of the observation dimension.

### Installation and execution

From the repository root:

```bash
uv sync
```

Run the pilot experiment:

```bash
uv run python -u studies/experience_c/mask_positions.py --pilot --workers 1 --threads 2
```

The pilot uses two images, two seeds and three positions, resulting in 12 runs.

Run the full experiment:

```bash
uv run python -u studies/experience_c/mask_positions.py --workers 1 --threads 2
```

For background execution on Onyxia:

```bash
nohup uv run python -u studies/experience_c/mask_positions.py --workers 1 --threads 2 > experiment_c.log 2>&1 &
```

Defaults use the shared manifest and write full-study results under `results/experiment_c/`. The pilot uses `results/experiment_c_pilot/`.

The runner uses multiprocessing with the `spawn` start method. One worker is recommended when using a single GPU. The current runner explicitly initializes the diffusion model on CUDA.

Repeat the same command after interruption. Completed runs are skipped; unfinished runs restart from initialization. The saved experimental configuration must match the current configuration.

### Output files (not committed)

Root files: `config.json`, `summary.csv`.

Each `image_XXXX_seed_R_position/` directory contains:

- `diagnostics.csv`: iteration-level SMC diagnostics;
- `particles.npz`: final particles, weights, original image and observation mask;
- `metrics.csv`: scalar reconstruction and SMC metrics.

The `metrics.csv` file acts as the completion marker and is written only after the other result files.

The summary is refreshed when the requested run loop finishes. Individual run files are saved incrementally.

### Analysis of the completed experiment

Keep raw results outside Git. To archive the completed experiment:

```bash
tar -czf experiment_c_results.tar.gz results/experiment_c/
```

The archive must be obtained separately from the study author; it is not included in this repository.

Extract the archive from the repository root, preserving the original directory structure.

Open `studies/experience_c/analysis.ipynb` using the project Python environment and set:

```python
PILOT = False
```

The notebook reads completed runs and performs no additional simulations. No GPU is required for analysis.

Reconstruction metrics are computed on missing coordinates only. The runner saves metrics in the original model scale [-1,1]. During analysis, squared-error and variance metrics are divided by four, corresponding to a linear conversion of pixel values to [0,1] without clipping.

The main reconstruction metrics are:

- `posterior_mean_mse`: mean squared error between the weighted posterior mean reconstruction and the original image;
- `mean_mse`: weighted average of individual particle reconstruction errors;
- `best_mse`: minimum reconstruction error among the final particles;
- `diversity`: mean weighted posterior variance over missing coordinates.

The analysis also includes standard ESS, auxiliary ESS, maximum auxiliary weight, resampling frequency and genealogical diversity.

Position comparisons are performed using paired differences against the central position. Simulation seeds are averaged within each image, and images are resampled with replacement within each CIFAR-10 class.

The stratified bootstrap preserves the original class balance and the dependence between mask positions for each image. Pointwise 95% percentile confidence intervals are computed using 5,000 bootstrap replicates.

These intervals are exploratory, given the limited number of images per class, and are not adjusted for multiple comparisons.

### Main findings

Central masks produce the highest average posterior mean MSE.

| Position | Posterior mean MSE |
|---|---:|
| Top left | 0.0227 |
| Top | 0.0178 |
| Top right | 0.0292 |
| Left | 0.0280 |
| Center | 0.0387 |
| Right | 0.0293 |
| Bottom left | 0.0225 |
| Bottom | 0.0144 |
| Bottom right | 0.0212 |

Paired comparisons against the central position:

| Position | Mean MSE difference | 95% stratified bootstrap CI |
|---|---:|---|
| Top left | -0.016040 | [-0.026413, -0.006269] |
| Top | -0.020883 | [-0.027643, -0.014181] |
| Top right | -0.009520 | [-0.016561, -0.002473] |
| Left | -0.010680 | [-0.020803, -0.001119] |
| Right | -0.009400 | [-0.016326, -0.002379] |
| Bottom left | -0.016222 | [-0.022404, -0.010136] |
| Bottom | -0.024277 | [-0.032251, -0.016702] |
| Bottom right | -0.017535 | [-0.025726, -0.009667] |

- All eight peripheral positions have pointwise 95% confidence intervals excluding zero, suggesting lower reconstruction errors compared with the central position.
- Bottom masks achieve approximately 63% lower mean reconstruction error than central masks.
- Mean normalized auxiliary ESS remains between approximately 14.2% and 14.6% across positions.
- All 900 runs end with one surviving initial lineage, despite retaining 32 final particles.

These results suggest that mask position affects reconstruction accuracy more strongly than particle degeneracy.

Central regions may contain more complex object features, whereas peripheral regions may contain simpler backgrounds. This is a plausible explanation rather than a directly established result.

Genealogical collapse alone does not establish that the final posterior approximation is incorrect. Similarly, low reconstruction error does not guarantee accurate posterior uncertainty estimation.

## 2. Central mask size

`mask_sizes.py` runs the size study; `analysis_sizes.ipynb` reads completed runs.

The position study is maintained separately in `mask_positions.py`. No changes to its runner or notebook are required by the size study.

### Protocol

- CIFAR-10 test selection: `studies/shared/cifar10_test_20_seed42.json`, two images per class, drawn once with selection seed 42. The runner checks image hashes.
- Central square sides: 4, 8, 12, 16, 24 pixels; reference side: 8.
- Five simulation seeds: 0–4; 20 images × 5 sizes × 5 seeds = 500 runs.
- 64 particles, 100 diffusion transitions, eta=1, final_std=0.01.
- Systematic resampling, auxiliary ESS threshold 0.5.
- Model: `google/ddpm-cifar10-32`, revision `267b167dc01f0e4e61923ea244e8b988f84deb80`.
- Existing experiment: 83 completed runs on Colab (UNet batch 8), followed by 417 on Onyxia (batch 32). Batch size controls network evaluation, not N.

### Installation and execution

From the repository root:

```bash
uv sync --frozen --extra notebooks --python 3.11
uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py pilot
uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py run --batch-size 32
```

Defaults use the shared manifest and write new full-study results under `results/experiment_c_sizes/`; the pilot uses a separate directory. Override `--data-dir`, `--output`, `--device`, or `--batch-size` as needed. Do not select a new image panel based on reconstruction quality. The existing shared manifest must remain unchanged.

Repeat the same command after interruption. Completed runs are skipped; unfinished runs resume every 25 transitions, with RNG and SMC state restored. The saved configuration, source hashes and environment must match exactly. Use one runner per output directory. CPU tests do not certify GPU bitwise replay.

The relocated runner has a new source hash. It intentionally refuses to resume old partial checkpoints whose configuration contains the previous runner hash. Do not edit saved configuration files or completion signatures to bypass this check. Existing completed runs remain readable by the analysis notebook.

### Output files (not committed)

Root files: `config.json`, `images.json`, `requested_seeds.json`, `summary.csv`.

The summary is refreshed when the requested run loop finishes; per-run files are saved incrementally.

Each `runs/image_XXXX/mask_SS/seed_RRR/` contains:

- `config.json`: run identity and signature;
- `diagnostics.csv`: iteration-level SMC diagnostics;
- `final_particles.npz`: particles, weights, original image and observation mask;
- `metrics.json`: scalar reconstruction and SMC metrics;
- `checkpoint.pkl`: restart state, excluding network weights;
- `DONE`: completion signature, written after the result files.

These existing names are retained for compatibility with the 500 saved runs. Unlike the position runner, the size runner uses `DONE` as its completion marker.

Only load checkpoints created by your own study. An optional S3 mirror is available through `--s3-uri` and `--s3-endpoint` (requires boto3); `--restore` requires an empty output directory. Local operation does not require S3.

### Analysis of the completed experiment

Keep raw results outside Git. The archive `MCGDiff_results_500.tar.gz`, if created with the supplied backup command, contains `colab_backup/mask-full` and `mask-full-onyxia`. Extract both under `results/experiment_c_sizes/`, preserving their original configurations and signatures. The archive must be obtained separately from the study author; it is not included in this repository.

Set the notebook's `ROOTS` to:

```python
ROOTS = {
    'Colab': RESULTS / 'colab_backup' / 'mask-full',
    'Onyxia': RESULTS / 'mask-full-onyxia',
}
```

For a new study contained in one directory, use `ROOTS = {'study': RESULTS}`.

The notebook checks complete coverage and rejects duplicate completed runs. It performs no simulations and needs no GPU. Tables and PNG/PDF figures are exported under `results/experiment_c_sizes/analysis/`.

Metrics use a linear conversion to [0,1] without clipping. MSE is measured on missing coordinates and on the fixed central 4×4 core. PSNR is computed per run with peak value 1, then averaged. Image means receive equal weight. Pointwise 95% bootstrap intervals resample images within class, retaining all seeds and sizes together. The notebook includes descriptive methods and
