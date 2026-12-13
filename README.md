# MCGdiff --- Bayesian Image Inpainting

Implementation of Monte Carlo Guided Diffusion (MCGdiff) for noiseless image inpainting on CIFAR-10, based on the paper [Monte Carlo guided Diffusion for Bayesian linear inverse problems](https://arxiv.org/abs/2308.07983).

The project combines a pretrained diffusion model with Sequential Monte Carlo (SMC) to approximate the posterior distribution of an image given its observed pixels. It uses DDIM transitions and the [`particles`](https://github.com/nchopin/particles) library developed by Nicolas Chopin. No additional neural network training is required.

## Problem formulation

Given a clean image $x_0$ and a binary observation mask, the noiseless inverse problem is

$$y = Ax_0,$$

where $A$ selects the observed coordinates. The objective is to sample plausible values for the missing coordinates from the posterior induced by the diffusion prior, while preserving the observed coordinates exactly.

MCGdiff introduces intermediate targets of the form

$$\phi_t^y(x_t) \propto p_t(x_t)g_t^y(x_t),$$

where $p_t$ is the diffusion marginal and $g_t^y$ is a guiding potential based on the forward-noised observation. The implementation uses guided Gaussian proposals and auxiliary weights to select ancestors before propagation.

## Project structure

``` text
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
│   │   └── test_inpainting_final.ipynb
│   │
│   └── select_study_images.py
│
├── studies/
│   │
│   ├── shared/
│   │   ├── cifar10_test_20_seed42.json
│   │   └── cifar10_test_20_seed42.png
│   │
│   ├── experience_a/
│   │   ├── particle_count.py
│   │   ├── analysis.ipynb
│   │   └── README.md
│   │
│   ├── experience_b/
│   │   ├── particle_degeneracy.py
│   │   ├── analysis.ipynb
│   │   └── README.md
│   │
│   ├── experience_c/
│   │   ├── mask_positions.py
│   │   ├── mask_sizes.py
│   │   ├── analysis_positions.ipynb
│   │   ├── analysis_sizes.ipynb
│   │   └── README.md
│   │
│   └── experience_d/
│       ├── resampling_methods.py
│       ├── analysis.ipynb
│       └── README.md
│
└── results/                         # Ignored by Git
    ├── experiment_a/
    ├── experiment_b/
    ├── experiment_c/
    ├── experiment_c_sizes/
    └── experiment_d/
                       # Local dataset cache, ignored by Git
```

### `diffusion.py`

Interface between the pretrained diffusion model and the particle filter.

-   `EpsilonNet`: adapts flattened particle states to the image format expected by the UNet and returns flattened noise predictions.
-   `Diffusion`: loads the pretrained CIFAR-10 diffusion model, selects the CPU or GPU, and evaluates DDIM transitions in batches.
-   `transition()`: returns the conditional mean and standard deviation of a reverse diffusion transition between two selected timesteps.
-   `make_timesteps()`: constructs a decreasing grid of diffusion timesteps ending at zero.

The final transition uses a small positive standard deviation (`final_std`, default `0.01`) to avoid a degenerate Gaussian density when computing the noiseless conditioning weights. This modifies the terminal DDIM transition and is an implementation choice, not an exact reproduction of the original deterministic transition.

### `mcgdiff.py`

Core MCGdiff algorithm, expressed using the Feynman--Kac interface of `particles`.

-   `M0(N)`: samples the initial particle population.
-   `M(k, xp)`: propagates selected ancestors. Missing coordinates follow the diffusion transition; observed coordinates follow a guided Gaussian proposal. At the final step, observed coordinates are set exactly to the observation.
-   `logG(k, xp, x)`: computes incremental log-weights.
-   `logeta(k, x)`: computes auxiliary log-weights for ancestor selection.
-   `time_to_resample(smc)`: controls the resampling criterion.

The fully adapted APF construction yields uniform particle weights after a resampling and propagation step. The auxiliary weights, however, may be highly concentrated.

### `images.py`

Dataset loading, observation construction and image visualization.

-   `load_cifar10_test_image()`: downloads the CIFAR-10 archive if needed, reuses the local cache, and loads one test image and its class label. Image values are normalized to `[-1, 1]`.
-   `square_observed_mask()`: creates a square missing region with configurable size and position, including custom `(top, left)` coordinates.
-   `make_observation()`: flattens the mask and extracts the observed coordinates.
-   `display_image()`: converts flattened or channel-first image data to a displayable RGB image.
-   `CLASS_NAMES`: CIFAR-10 class labels.

Mask convention: `True` means observed, `False` means missing. The same spatial mask is applied to all three RGB channels.

### `experiments.py`

Shared execution pipeline for all experiments.

`run_mcgdiff()` prepares the observation, sets random seeds, creates the timestep grid and Feynman--Kac model, runs the particle filter, and collects diagnostics at each iteration. A previously initialized diffusion model is passed as an argument so that it can be reused across runs.

The returned dictionary contains:

  Key             Description
  --------------- --------------------------------------------------------
  `smc`           SMC object from `particles`
  `particles`     Final reconstructed particles, shape `(N, image.size)`
  `weights`       Final normalized particle weights
  `timesteps`     Decreasing diffusion timestep grid
  `elapsed`       SMC execution time in seconds
  `diagnostics`   Pandas DataFrame with one row per SMC iteration

### `diagnostics.py`

Collects particle-filter diagnostics without additional UNet evaluations. `SMCDiagnostics.update()` records statistics after each SMC iteration, and `to_dataframe()` returns the collected records.

  --------------------------------------------------------------------------------------------
  Column                              Description
  ----------------------------------- --------------------------------------------------------
  `step`, `diffusion_t`               SMC iteration and corresponding diffusion timestep

  `ess`, `ess_normalized`             Standard ESS and ESS divided by N

  `aux_ess`, `aux_ess_normalized`     Auxiliary ESS and auxiliary ESS divided by N

  `max_weight`, `max_aux_weight`      Maximum standard and auxiliary normalized weight

  `resampled`                         Whether resampling occurred

  `unique_parents`                    Number of distinct immediate ancestors

  `unique_lineages`                   Number of distinct initial ancestors still represented

  `genealogical_diversity`            Fraction of surviving initial lineages
  --------------------------------------------------------------------------------------------

Standard and auxiliary ESS values are read directly from `particles`. Auxiliary statistics are undefined at initialization and recorded as `NaN`. The auxiliary statistics at a given timestep refer to the transition ending at that timestep.

In a fully adapted APF, the standard ESS is equal to N after resampling. Therefore, auxiliary ESS and genealogical diversity are particularly important for detecting degeneracy. Genealogical diversity measures ancestry, not pixel-level diversity.

### `test_inpainting_final.ipynb`

Reference notebook and smoke test for the complete pipeline. It loads an image, constructs and displays the mask, initializes the diffusion model, runs MCGdiff, visualizes reconstructions and plots the diagnostics. It checks finite particles and weights, normalized weights, exact observation matching, timestep alignment and non-increasing lineage counts.

## Installation

Install [uv](https://docs.astral.sh/uv/) and clone the repository:

``` bash
git clone https://github.com/ouakouak/MCGDiff_inpainting.git
cd MCGDiff_inpainting
uv sync
```

Open the reference notebook using the project Python environment (`.venv`). Run it from `src/notebooks/` so that `../data` resolves to the local dataset cache. CIFAR-10 and pretrained model files are downloaded on first use if not already cached. A CUDA-compatible GPU is recommended for larger experiments; CPU execution is also supported.

## Quick start

``` python
from mcgdiff_inpainting.diffusion import Diffusion
from mcgdiff_inpainting.images import (
    load_cifar10_test_image,
    square_observed_mask,
)
from mcgdiff_inpainting.experiments import run_mcgdiff

image, label = load_cifar10_test_image(index=6, data_dir="../data")
mask = square_observed_mask(
    image_shape=image.shape,
    size=8,
    position="top_left",
)

diffusion = Diffusion(eta=1.0, batch_size=8, final_std=0.01)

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
df = result["diagnostics"]
```

The `batch_size` parameter controls UNet inference batching, not the number of SMC particles. The latter is controlled by `N`.

## Experimental study

The shared Python modules are intended to support independent experimental notebooks.

  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Experiment                  Variable                                                            Objective
  --------------------------- ------------------------------------------------------------------- ----------------------------------------------------------------------------------------
  A --- Number of particles   N = 8, 16, 32, 64                                                   Study reconstruction quality, diversity and computational cost

  B --- Particle degeneracy   SMC diagnostics                                                     Track auxiliary ESS, weight concentration, resampling frequency and genealogy

  C --- Mask difficulty       Mask size and position                                              Study reconstruction uncertainty and the effect of observation dimension on degeneracy

  D --- Resampling methods    Stratified, systematic, residual (and multinomial as a reference)   Compare estimator variability, diversity and convergence across particle counts

----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

For fair comparisons, keep the remaining parameters fixed and repeat runs across multiple seeds and test images. Reconstruction errors should be measured on missing coordinates only. Exact observation matching is necessary but does not establish posterior sampling correctness.

If resampling is forced at every transition, its frequency is always 100%; an adaptive variant is needed to study variation in resampling frequency. Increasing the number of diffusion steps or particles may improve the approximation, but this must be assessed empirically.

## References

-   Cardoso et al., *Monte Carlo guided Diffusion for Bayesian linear inverse problems*.
-   Ho et al., *Denoising Diffusion Probabilistic Models* (DDPM).
-   Song et al., *Denoising Diffusion Implicit Models* (DDIM).
-   Chopin and Papaspiliopoulos, *An Introduction to Sequential Monte Carlo*.
-   [Original MCGdiff implementation](https://github.com/gabrielvc/mcg_diff).
-   [particles library](https://github.com/nchopin/particles).
