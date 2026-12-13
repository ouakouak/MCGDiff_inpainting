# MCGdiff — Bayesian Image Inpainting

Implementation of Monte Carlo Guided Diffusion (MCGdiff) for noiseless image inpainting on CIFAR-10, based on the paper [Monte Carlo guided Diffusion for Bayesian linear inverse problems](https://arxiv.org/abs/2308.07983).

The project combines a pretrained diffusion model with Sequential Monte Carlo (SMC) to approximate the posterior distribution of an image given its observed pixels. It uses DDIM transitions and the [`particles`](https://github.com/nchopin/particles) library developed by Nicolas Chopin.

No additional neural network training is required.

The project also includes a Gaussian-mixture experiment to assess MCGdiff against an analytically available posterior distribution.

## Problem formulation

Given a clean image $x_0$ and a binary observation mask, the noiseless inverse problem is

$$y = Ax_0,$$

where $A$ selects the observed coordinates. The objective is to sample plausible values for the missing coordinates from the posterior induced by the diffusion prior, while preserving the observed coordinates exactly.

MCGdiff introduces intermediate targets of the form

$$\phi_t^y(x_t) \propto p_t(x_t)g_t^y(x_t),$$

where $p_t$ is the diffusion marginal and $g_t^y$ is a guiding potential based on the forward-noised observation.

The implementation uses guided Gaussian proposals and auxiliary weights to select ancestors before propagation.

## Project structure

```text
MCGDiff_inpainting/
│
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
│
├── src/
│   ├── mcgdiff_inpainting/
│   │   ├── __init__.py
│   │   ├── diffusion.py
│   │   ├── mcgdiff.py
│   │   ├── images.py
│   │   ├── diagnostics.py
│   │   └── experiments.py
│   │
│   ├── notebooks/
│   │   └── tuto_inpainting_final.ipynb
│   │
│   └── select_study_images.py
│
├── studies/
│   ├── shared/
│   │   ├── cifar10_test_20_seed42.json
│   │   └── cifar10_test_20_seed42.png
│   │
│   ├── experience_a/
│   │   ├── README.md
│   │   ├── particle_count.py
│   │   └── analysis.ipynb
│   │
│   ├── experience_c/
│   │   ├── README.md
│   │   ├── mask_positions.py
│   │   ├── mask_sizes.py
│   │   ├── analysis.ipynb
│   │   └── analysis_sizes.ipynb
│   │
│   ├── experience_d/
│   │   ├── README.md
│   │   ├── resampling_methods.py
│   │   ├── analysis.ipynb
│   │   └── analysis_images.ipynb
│   │
│   └── experience_f/
│       ├── gaussian_mixture.py
│       ├── gaussian_mixture_study.py
│       └── analysis.ipynb
│
└── results/                         # Local outputs, ignored by Git
```

The CIFAR-10 dataset is cached locally under `src/data/`. Experimental outputs and downloaded datasets are not committed to the repository.

## Core implementation

### `diffusion.py`

Interface between the pretrained diffusion model and the particle filter.

- `EpsilonNet`: adapts flattened particle states to the image format expected by the UNet and returns flattened noise predictions.
- `Diffusion`: loads the pretrained CIFAR-10 diffusion model, selects the CPU or GPU, and evaluates DDIM transitions in batches.
- `transition()`: returns the conditional mean and standard deviation of a reverse diffusion transition between two selected timesteps.
- `make_timesteps()`: constructs a decreasing grid of diffusion timesteps ending at zero.

The final transition uses a small positive standard deviation (`final_std`, default `0.01`) to avoid a degenerate Gaussian density when computing the noiseless conditioning weights.

This modifies the terminal DDIM transition and is an implementation choice, not an exact reproduction of the original deterministic transition.

### `mcgdiff.py`

Core MCGdiff algorithm, expressed using the Feynman–Kac interface of `particles`.

- `M0(N)`: samples the initial particle population.
- `M(k, xp)`: propagates selected ancestors. Missing coordinates follow the diffusion transition; observed coordinates follow a guided Gaussian proposal. At the final step, observed coordinates are set exactly to the observation.
- `logG(k, xp, x)`: computes incremental log-weights.
- `logeta(k, x)`: computes auxiliary log-weights for ancestor selection.
- `time_to_resample(smc)`: controls the resampling criterion.

The fully adapted auxiliary particle filter (APF) construction yields uniform particle weights after a resampling and propagation step. The auxiliary weights, however, may be highly concentrated.

### `images.py`

Dataset loading, observation construction and image visualization.

- `load_cifar10_test_image()`: downloads the CIFAR-10 archive if needed, reuses the local cache, and loads one test image and its class label. Image values are normalized to `[-1, 1]`.
- `square_observed_mask()`: creates a square missing region with configurable size and position, including custom `(top, left)` coordinates.
- `make_observation()`: flattens the mask and extracts the observed coordinates.
- `display_image()`: converts flattened or channel-first image data to a displayable RGB image.
- `CLASS_NAMES`: CIFAR-10 class labels.

Mask convention: `True` means observed, `False` means missing. The same spatial mask is applied to all three RGB channels.

### `experiments.py`

Shared execution pipeline for the image experiments.

`run_mcgdiff()` prepares the observation, sets random seeds, creates the timestep grid and Feynman–Kac model, runs the particle filter, and collects diagnostics at each iteration.

A previously initialized diffusion model is passed as an argument so that it can be reused across runs.

The returned dictionary contains:

| Key | Description |
|---|---|
| `smc` | SMC object from `particles` |
| `particles` | Final reconstructed particles, shape `(N, image.size)` |
| `weights` | Final normalized particle weights |
| `timesteps` | Decreasing diffusion timestep grid |
| `elapsed` | SMC execution time in seconds |
| `diagnostics` | Pandas DataFrame with one row per SMC iteration |

### `diagnostics.py`

Collects particle-filter diagnostics without additional UNet evaluations.

`SMCDiagnostics.update()` records statistics after each SMC iteration, and `to_dataframe()` returns the collected records.

| Column | Description |
|---|---|
| `step`, `diffusion_t` | SMC iteration and corresponding diffusion timestep |
| `ess`, `ess_normalized` | Standard ESS and ESS divided by N |
| `aux_ess`, `aux_ess_normalized` | Auxiliary ESS and auxiliary ESS divided by N |
| `max_weight`, `max_aux_weight` | Maximum standard and auxiliary normalized weight |
| `resampled` | Whether resampling occurred |
| `unique_parents` | Number of distinct immediate ancestors |
| `unique_lineages` | Number of distinct initial ancestors still represented |
| `genealogical_diversity` | Fraction of surviving initial lineages |

Standard and auxiliary ESS values are read directly from `particles`. Auxiliary statistics are undefined at initialization and recorded as `NaN`.

The auxiliary statistics at a given timestep refer to the transition ending at that timestep.

In a fully adapted APF, the standard ESS is equal to N after resampling. Therefore, auxiliary ESS and genealogical diversity are particularly important for detecting degeneracy.

Genealogical diversity measures ancestry, not pixel-level diversity. A single surviving initial lineage does not imply that all final particles are identical.

### `tuto_inpainting_final.ipynb`

[Reference notebook](src/notebooks/tuto_inpainting_final.ipynb) and smoke test for the complete pipeline.

It loads an image, constructs and displays the mask, initializes the diffusion model, runs MCGdiff, visualizes reconstructions and plots the diagnostics.

It also checks finite particles and weights, normalized weights, exact observation matching, timestep alignment and non-increasing lineage counts.

## Installation

Install [uv](https://docs.astral.sh/uv/) and clone the repository:

```bash
git clone https://github.com/ouakouak/MCGDiff_inpainting.git
cd MCGDiff_inpainting

uv sync --frozen --extra notebooks --python 3.11
```

Open the reference notebook using the project Python environment (`.venv`).

Run it from `src/notebooks/` so that `../data` resolves to the local dataset cache.

CIFAR-10 and pretrained model files are downloaded on first use if not already cached.

A CUDA-compatible GPU is recommended for large image experiments. CPU execution is supported by the core implementation, although some experimental runners explicitly require CUDA.

## Quick start

```python
from mcgdiff_inpainting.diffusion import Diffusion
from mcgdiff_inpainting.images import (
    load_cifar10_test_image,
    square_observed_mask,
)
from mcgdiff_inpainting.experiments import run_mcgdiff

image, label = load_cifar10_test_image(
    index=6,
    data_dir="src/data",
)

mask = square_observed_mask(
    image_shape=image.shape,
    size=8,
    position="top_left",
)

diffusion = Diffusion(
    eta=1.0,
    batch_size=8,
    final_std=0.01,
)

result = run_mcgdiff(
    diffusion=diffusion,
    image=image,
    mask=mask,
    N=16,
    n_steps=100,
    resampling="systematic",
    seed=42,
    store_history=True,
)

reconstructions = result["particles"]
weights = result["weights"]
df = result["diagnostics"]
```

Run this example from the repository root.

The `batch_size` parameter controls UNet inference batching, not the number of SMC particles. The latter is controlled by `N`.

## Experimental studies

The experimental studies investigate the behaviour of MCGdiff in terms of reconstruction accuracy, particle degeneracy, posterior diversity, estimator variability and computational cost.

### Shared image selection

To ensure reproducibility and avoid selecting images based on reconstruction quality, a fixed CIFAR-10 test panel was generated using selection seed 42.

The panel contains 20 images, with two images per class.

- [Image selection manifest](studies/shared/cifar10_test_20_seed42.json)
- [Image selection script](src/select_study_images.py)

![Shared CIFAR-10 image selection](studies/shared/cifar10_test_20_seed42.png)

Experiments A and D use the first image of each class for their shared-image studies, while experiment C uses all 20 images.

### Overview

| Experiment | Variable | Objective | Completed image runs |
|---|---|---|---:|
| A — Number of particles | N = 8, 16, 32, 64, 128 | Reconstruction quality, diversity and computational cost | 250 |
| B — Particle degeneracy | SMC diagnostics | Weight concentration and genealogical collapse | Studied across experiments |
| C — Mask position | Nine spatial positions | Influence of spatial location | 900 |
| C — Mask size | Five central mask sizes | Influence of observation dimension | 500 |
| D — Resampling schemes | Four resampling methods | Ancestor selection and estimator variability | 320 |
| F — Gaussian mixture | State and observation dimensions | Comparison with an exact posterior | Synthetic study |

The completed CIFAR-10 studies comprise 1,970 runs.

Particle degeneracy, initially identified as experiment B, is investigated throughout the experimental studies using the shared diagnostic tools.

## Experiment A — Number of particles

### Objective

Investigate how increasing the number of particles affects reconstruction accuracy, particle diversity, estimator variability and computational cost.

### Protocol

- Particle counts: 8, 16, 32, 64 and 128.
- 10 shared CIFAR-10 images, one per class.
- Five simulation seeds: 0–4.
- Fixed 8×8 top-left square mask.
- 100 diffusion transitions.
- DDIM eta = 1.
- Final standard deviation = 0.01.
- Systematic resampling with auxiliary ESS threshold 0.5.
- Total: 250 runs.

### Analysis

The study investigates:

- Reconstruction MSE on missing coordinates.
- Within-filter particle variance.
- Reconstruction variability across independent seeds.
- Variability of the SMC log normalising constant.
- Genealogical collapse.
- Computational cost.

### Execution

```bash
uv run --frozen --extra notebooks python studies/experience_a/particle_count.py --smoke --images

uv run --frozen --extra notebooks python studies/experience_a/particle_count.py --images
```

Results are stored under `results/experiment_a/`.

For detailed instructions:

- [Experiment A README](studies/experience_a/README.md)
- [Analysis notebook](studies/experience_a/analysis.ipynb)

## Experiment B — Particle degeneracy

Particle degeneracy is studied across the experiments rather than through a separate runner.

The main diagnostics are:

- Standard and auxiliary effective sample size.
- Maximum normalized auxiliary weight.
- Resampling frequency.
- Number of distinct immediate ancestors.
- Number of surviving initial lineages.
- Genealogical diversity.
- Pixel-level particle diversity.

The distinction between standard ESS and auxiliary ESS is particularly important in MCGdiff.

Uniform weights after resampling do not imply that the particle population provides a diverse or accurate approximation of the posterior distribution.

## Experiment C — Mask geometry

### Objective

Investigate the influence of the geometry of the missing region on reconstruction accuracy, posterior diversity and particle degeneracy.

Two complementary studies are conducted.

### C.1 — Mask position

The size of the square mask is fixed, while its spatial position varies.

Protocol:

- 20 shared CIFAR-10 images.
- Five simulation seeds: 0–4.
- Nine spatial positions.
- Fixed 8×8 square mask.
- 32 particles.
- 100 diffusion transitions.
- DDIM eta = 1.
- Final standard deviation = 0.01.
- Systematic resampling.
- Total: 900 runs.

The nine positions are:

| | Left | Center | Right |
|---|---|---|---|
| Top | `top_left` | `top` | `top_right` |
| Middle | `left` | `center` | `right` |
| Bottom | `bottom_left` | `bottom` | `bottom_right` |

The number of missing coordinates remains constant across positions, allowing the spatial influence of the mask to be studied independently of the observation dimension.

The analysis compares reconstruction errors, particle diversity, auxiliary ESS and genealogical diversity.

Paired differences against the central position are evaluated using 5,000 class-stratified image-level bootstrap replicates, after averaging over simulation seeds.

Central masks yield the highest average reconstruction error. All eight peripheral positions have pointwise 95% confidence intervals excluding zero, suggesting lower reconstruction errors compared with the central position.

The intervals are exploratory given the limited number of images per class and are not adjusted for multiple comparisons.

Execution:

```bash
uv run --extra notebooks python -u studies/experience_c/mask_positions.py --pilot --workers 1 --threads 2

uv run --extra notebooks python -u studies/experience_c/mask_positions.py --workers 1 --threads 2
```

The position runner explicitly uses CUDA.

Results are stored under `results/experiment_c/`.

[Mask position analysis notebook](studies/experience_c/analysis.ipynb)

### C.2 — Mask size

The spatial position of the mask remains central, while its size varies.

Protocol:

- 20 shared CIFAR-10 images.
- Five simulation seeds: 0–4.
- Square mask sizes: 4, 8, 12, 16 and 24 pixels.
- 64 particles.
- 100 diffusion transitions.
- DDIM eta = 1.
- Final standard deviation = 0.01.
- Systematic resampling with auxiliary ESS threshold 0.5.
- Total: 500 runs.

Increasing the mask size simultaneously increases the number of missing coordinates and decreases the number of observed coordinates.

The analysis investigates reconstruction accuracy, particle diversity and the influence of observation dimension on particle degeneracy.

Reconstruction errors are measured both on the entire missing region and on a fixed central 4×4 region to support comparisons across mask sizes.

The analysis uses class-stratified image-level bootstrap confidence intervals.

Execution:

```bash
uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py pilot

uv run --frozen --extra notebooks python studies/experience_c/mask_sizes.py run --batch-size 32
```

Results are stored under `results/experiment_c_sizes/`.

[Mask size analysis notebook](studies/experience_c/analysis_sizes.ipynb)

For detailed protocols, output formats and analysis instructions, see the [Experiment C README](studies/experience_c/README.md).

## Experiment D — Resampling schemes

### Objective

Compare the influence of different resampling schemes on ancestor selection, particle degeneracy and estimator variability.

The four schemes are:

- Multinomial resampling.
- Residual resampling.
- Stratified resampling.
- Systematic resampling.

### Protocol

- 64 particles.
- Fixed 8×8 top-left square mask.
- 100 diffusion transitions.
- DDIM eta = 1.
- Final standard deviation = 0.01.
- Resampling forced at every transition (`ESSrmin = 1.0`).

Forcing resampling at every transition ensures that the four schemes resample at the same steps.

Two complementary studies are conducted:

| Study | Images | Seeds | Runs |
|---|---:|---:|---:|
| Single-image study | 1 | 30 | 120 |
| Shared-image study | 10 | 5 | 200 |
| Total | | | 320 |

The single-image study uses CIFAR-10 test image 6.

The shared-image study uses the first image of each class from the shared manifest.

### Analysis

The comparison focuses on:

- Number of distinct immediate ancestors.
- Auxiliary ESS.
- Surviving initial lineages.
- Variability of the SMC log normalising constant.
- Reconstruction accuracy.
- Computational cost.

The standard ESS cannot distinguish the schemes after resampling because MCGdiff uses a fully adapted APF and the resulting particle weights are uniform.

### Execution

```bash
uv run --frozen --extra notebooks python studies/experience_d/resampling_methods.py --smoke

uv run --frozen --extra notebooks python studies/experience_d/resampling_methods.py

uv run --frozen --extra notebooks python studies/experience_d/resampling_methods.py --images
```

Results are stored under:

- `results/experiment_d/`
- `results/experiment_d_images/`

Set `RUN_STUDY = False` in the analysis notebooks to analyse saved results without launching new simulations.

For detailed instructions:

- [Experiment D README](studies/experience_d/README.md)
- [Single-image analysis notebook](studies/experience_d/analysis.ipynb)
- [Shared-image analysis notebook](studies/experience_d/analysis_images.ipynb)

## Experiment F — Gaussian mixture

### Objective

Evaluate the quality of MCGdiff posterior approximations in a controlled setting where the true posterior distribution is analytically available.

For CIFAR-10 images, the true posterior is unknown. Reconstruction error alone cannot establish whether the algorithm correctly approximates the posterior distribution.

The Gaussian-mixture experiment addresses this limitation by using a prior for which both the score of the noisy marginals and the conditional posterior can be computed exactly.

### Problem formulation

The prior is a mixture of 25 Gaussian distributions.

The noiseless inverse problem is defined by

$$y = Ax^*.$$

Using the singular value decomposition (SVD) of the observation operator, the problem is transformed into an inpainting problem in a rotated coordinate system.

This allows the existing MCGdiff implementation to be reused without modifying its core algorithm.

### Methods

Three methods are compared:

- `exact`: independent samples from the exact posterior.
- `mcgdiff`: guided proposals combined with the MCGdiff SMC weights.
- `no_weights`: the same guided proposals with neutralised SMC weights.

The comparison evaluates the contribution of the SMC weighting mechanism to posterior approximation quality.

### Default protocol

| Parameter | Value |
|---|---|
| Gaussian components | 25 |
| State dimensions | 8, 80, 800 |
| Observation dimensions | 1, 2, 4 |
| Problem seeds | 30 |
| Particles per filter | 64 |
| Independent filters per problem and SMC method | 30 |
| Diffusion transitions | 20 |
| DDIM eta | 1 |
| Final standard deviation | 0.01 |
| Resampling | Systematic |
| Exact reference samples | 10,000 |
| Sliced Wasserstein projections | 500 |

One weighted sample is retained from each independent particle filter.

This avoids treating the dependent particles produced by a single filter as independent posterior samples.

### Implementation

- `gaussian_mixture.py`: implements the Gaussian-mixture prior, exact score, conditional posterior, inverse problem construction and evaluation metrics.
- `gaussian_mixture_study.py`: runs the comparative study across problem dimensions, seeds and methods.
- `analysis.ipynb`: analyses and visualizes the experimental results.

### Evaluation metrics

- Sliced Wasserstein distance to exact posterior samples.
- Total variation distance between estimated and exact mode frequencies.
- Missed posterior mode mass.
- Posterior mean error.
- Observation matching error.
- Auxiliary ESS.
- Genealogical diversity.
- Computational cost.

Unlike the image experiments, this study directly evaluates distributional approximation quality against an available reference posterior.

The remaining approximation errors may arise from the SMC approximation, DDIM discretisation and the modified final transition, rather than from neural network score estimation.

### Execution

```bash
uv run --extra notebooks python studies/experience_f/gaussian_mixture_study.py --smoke

uv run --extra notebooks python studies/experience_f/gaussian_mixture_study.py
```

The number of independent filters and problem seeds can be adjusted:

```bash
uv run --extra notebooks python studies/experience_f/gaussian_mixture_study.py --n-runs 100

uv run --extra notebooks python studies/experience_f/gaussian_mixture_study.py --n-seeds 3
```

No pretrained neural network or GPU is required.

Results are stored under `results/experiment_f/`.

[Experiment F analysis notebook](studies/experience_f/analysis.ipynb)

## Evaluation metrics

### Reconstruction accuracy

For image experiments, the weighted posterior mean reconstruction is defined as

$$\hat{x}_0 = \sum_{i=1}^{N} W_i x_0^{(i)}.$$

The reconstruction MSE is computed on missing coordinates only:

$$\mathrm{MSE} =
\frac{1}{|\mathcal{M}|}
\sum_{j \in \mathcal{M}}
(\hat{x}_{0,j} - x_{0,j})^2,$$

where $\mathcal{M}$ denotes the set of missing coordinates.

The diffusion model operates on the pixel scale `[-1, 1]`. Reconstruction metrics are converted to the `[0, 1]` pixel scale where specified in the analysis notebooks.

Under the linear transformation

$$x' = \frac{x+1}{2},$$

squared errors and variances are divided by four.

Clipping is used for image visualization, not for the reconstruction metrics in the mask geometry study.

### Effective sample size

For normalized particle weights $W_i$, the effective sample size is defined as

$$\mathrm{ESS} =
\frac{1}{\sum_{i=1}^{N} W_i^2}.$$

The normalized ESS is obtained by dividing the ESS by N.

The auxiliary ESS applies the same formula to the normalized auxiliary weights before ancestor selection.

### Genealogical diversity

Genealogical diversity is defined as

$$D_k =
\frac{L_k}{N},$$

where $L_k$ is the number of distinct initial ancestors still represented in the particle population at iteration $k$.

Genealogical diversity is non-increasing over SMC iterations.

It measures the diversity of particle ancestry rather than the diversity of the reconstructed pixel values.

### Posterior diversity

Pixel-level posterior diversity can be measured using the weighted variance of the final particles on the missing coordinates.

Within-filter diversity and variability across independent filters provide complementary information about the behaviour of MCGdiff.

### Statistical uncertainty

The experimental studies use repeated simulations across seeds and, where applicable, multiple images or synthetic inverse problems.

Confidence intervals are constructed according to the design of each study:

- Experiment A evaluates variability across independent simulation seeds.
- Experiment C uses class-stratified image-level bootstrap intervals.
- Experiment D uses bootstrap intervals and statistical comparisons adapted to its single-image and shared-image protocols.
- Experiment F compares approximate samples against exact posterior samples across independently generated inverse problems.

Repeated runs on the same image should not be treated as independent image observations.

## Reproducibility and experimental outputs

Each experiment provides an independent runner and one or more analysis notebooks.

Raw experimental outputs are stored locally under `results/` and are excluded from Git.

Depending on the experiment, the saved files include:

- Experimental configurations.
- Random seeds.
- Final particles and normalized weights.
- Original images and observation masks.
- Iteration-level SMC diagnostics.
- Scalar evaluation metrics.
- Restart checkpoints and completion markers.

The runners support restarting interrupted studies by skipping completed runs. Some runners also support resuming individual runs from saved checkpoints.

The exact output structure and restart procedure are documented in the corresponding experiment README or runner.

Analysis notebooks require the corresponding saved results. These results must be obtained separately when they are not available locally.

## Limitations

- The CIFAR-10 posterior distribution is unknown, preventing direct evaluation of posterior sampling accuracy in the image experiments.
- Reconstruction MSE measures closeness to the original image, not the correctness of the posterior distribution.
- A high standard ESS does not guarantee particle diversity or accurate posterior approximation.
- Genealogical collapse does not necessarily imply identical final particles.
- The number of images and simulation seeds limits the precision and generalizability of statistical comparisons.
- The final positive standard deviation modifies the deterministic terminal DDIM transition.
- Experimental settings differ across studies and should be considered when making direct comparisons.
- Computational cost depends on the hardware, software environment and UNet batch size.

The Gaussian-mixture experiment complements the image studies by providing a setting in which the approximate posterior can be compared directly with an exact reference.

## References

- Cardoso, G., Janati El Idrissi, Y., Le Corff, S., and Moulines, E. (2023). [Monte Carlo guided Diffusion for Bayesian linear inverse problems](https://arxiv.org/abs/2308.07983).
- Ho, J., Jain, A., and Abbeel, P. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Song, J., Meng, C., and Ermon, S. (2020). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- Chopin, N., and Papaspiliopoulos, O. (2020). *An Introduction to Sequential Monte Carlo*. Springer.
- Gerber, M., Chopin, N., and Whiteley, N. (2019). *Negative association, ordering and convergence of resampling methods*. The Annals of Statistics, 47(4), 2236–2260.
- [Original MCGdiff implementation](https://github.com/gabrielvc/mcg_diff).
- [particles library](https://github.com/nchopin/particles).
- [Pretrained CIFAR-10 diffusion model](https://huggingface.co/google/ddpm-cifar10-32).
