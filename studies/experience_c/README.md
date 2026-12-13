# Experiment C — Mask geometry

## Central mask size

`mask_sizes.py` runs the size study; `analysis_sizes.ipynb` reads completed runs.
The position study is maintained separately in `mask_positions.py`. No changes to
its runner or notebook are required by the size study.

### Protocol

- CIFAR-10 test selection: `studies/shared/cifar10_test_20_seed42.json`, two images
  per class, drawn once with selection seed 42. The runner checks image hashes.
- Central square sides: 4, 8, 12, 16, 24 pixels; reference side: 8.
- Five simulation seeds: 0–4; 20 images × 5 sizes × 5 seeds = 500 runs.
- 64 particles, 100 diffusion transitions, eta=1, final_std=0.01.
- Systematic resampling, auxiliary ESS threshold 0.5.
- Model: `google/ddpm-cifar10-32`, revision
  `267b167dc01f0e4e61923ea244e8b988f84deb80`.
- Existing experiment: 83 completed runs on Colab (UNet batch 8), followed by
  417 on Onyxia (batch 32). Batch size controls network evaluation, not N.

### Installation and execution

From the repository root:

```bash
uv sync --frozen --extra notebooks --python 3.11
uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py pilot
uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py run --batch-size 32
```

Defaults use the shared manifest and write new full-study results under
`results/experiment_c_sizes/`; the pilot uses a separate directory. Override
`--data-dir`, `--output`, `--device`, or `--batch-size` as needed. Do not select a
new image panel based on reconstruction quality. The existing shared manifest
must remain unchanged.

Repeat the same command after interruption. Completed runs are skipped;
unfinished runs resume every 25 transitions, with RNG and SMC state restored.
The saved configuration, source hashes and environment must match exactly.
Use one runner per output directory. CPU tests do not certify GPU bitwise replay.

The relocated runner has a new source hash. It intentionally refuses to resume
old partial checkpoints whose configuration contains the previous runner hash.
Do not edit saved configuration files or completion signatures to bypass this
check. Existing completed runs remain readable by the analysis notebook.

### Output files (not committed)

Root files: `config.json`, `images.json`, `requested_seeds.json`, `summary.csv`.
The summary is refreshed when the requested run loop finishes; per-run files
are saved incrementally.

Each `runs/image_XXXX/mask_SS/seed_RRR/` contains:

- `config.json`: run identity and signature;
- `diagnostics.csv`: iteration-level SMC diagnostics;
- `final_particles.npz`: particles, weights, original image and observation mask;
- `metrics.json`: scalar reconstruction and SMC metrics;
- `checkpoint.pkl`: restart state, excluding network weights;
- `DONE`: completion signature, written after the result files.

These existing names are retained for compatibility with the 500 saved runs.
Unlike the position runner, the size runner uses `DONE` as its completion marker.
Only load checkpoints created by your own study. An optional S3 mirror is
available through `--s3-uri` and `--s3-endpoint` (requires boto3); `--restore`
requires an empty output directory. Local operation does not require S3.

### Analysis of the completed experiment

Keep raw results outside Git. The archive `MCGDiff_results_500.tar.gz`, if created
with the supplied backup command, contains `colab_backup/mask-full` and
`mask-full-onyxia`. Extract both under `results/experiment_c_sizes/`, preserving
their original configurations and signatures. The archive must be obtained
separately from the study author; it is not included in this repository.

Set the notebook's `ROOTS` to:

```python
ROOTS = {
    'Colab': RESULTS / 'colab_backup' / 'mask-full',
    'Onyxia': RESULTS / 'mask-full-onyxia',
}
```

For a new study contained in one directory, use `ROOTS = {'study': RESULTS}`.
The notebook checks complete coverage and rejects duplicate completed runs.
It performs no simulations and needs no GPU. Tables and PNG/PDF figures are
exported under `results/experiment_c_sizes/analysis/`.

Metrics use a linear conversion to [0,1] without clipping. MSE is measured on
missing coordinates and on the fixed central 4×4 core. PSNR is computed per run
with peak value 1, then averaged. Image means receive equal weight. Pointwise
95% bootstrap intervals resample images within class, retaining all seeds and
sizes together. The notebook includes descriptive methods and results; oral
interpretations are kept separately.

To execute using the project environment:

```bash
uv run --frozen --extra notebooks python -m ipykernel install --sys-prefix --name mcgdiff-study
uv run --frozen --extra notebooks python -m nbconvert --to notebook --execute \
  studies/experience_c/analysis_sizes.ipynb --inplace \
  --ExecutePreprocessor.kernel_name=mcgdiff-study \
  --ExecutePreprocessor.timeout=1200
```

### Tests

```bash
uv run --frozen --extra notebooks --group dev pytest tests/test_mask_study.py -q
```

The tests exercise the real MCGdiff with an analytic Gaussian adapter: restart
identity, skip completed runs, configuration rejection, image checksum checking,
error decomposition and retry after an interrupted mirror upload.
