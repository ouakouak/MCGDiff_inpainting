"""
Generic execution pipeline for MCGdiff experiments.

Provide a common interface to run MCGdiff with different experimental
configurations and collect reconstructed particles, execution time
and SMC diagnostics.
"""

import numpy as np
import torch
import particles

from time import perf_counter

from mcgdiff_inpainting.diffusion import make_timesteps
from mcgdiff_inpainting.mcgdiff import MCGdiff
from mcgdiff_inpainting.images import make_observation
from mcgdiff_inpainting.diagnostics import SMCDiagnostics


def run_mcgdiff(
    diffusion,
    image,
    mask,
    N=64,
    n_steps=100,
    resampling="systematic",
    seed=42,
    store_history=True,
    verbose=False,
):
    """
    Run MCGdiff on a masked image and collect experimental results.

    Prepare the observations, initialize the Feynman-Kac model,
    execute the SMC algorithm and collect particle filter diagnostics
    at each diffusion timestep.

    Parameters
    ----------
    diffusion : Diffusion
        Pretrained diffusion model providing backward DDIM
        transition parameters.
    image : numpy.ndarray of shape (3, 32, 32)
        Original CIFAR-10 image with pixel values in [-1, 1].
    mask : numpy.ndarray of shape (3, 32, 32)
        Boolean observation mask. True indicates observed
        coordinates and False indicates missing coordinates.
    N : int, optional
        Number of particles used in the SMC algorithm.
        Default is 64.
    n_steps : int, optional
        Number of backward DDIM transitions.
        Default is 100.
    resampling : str, optional
        Resampling scheme used by the SMC algorithm.
        Supported methods include "multinomial", "systematic",
        "stratified" and "residual".
        Default is "systematic".
    seed : int, optional
        Random seed for NumPy and PyTorch.
        Default is 42.
    store_history : bool, optional
        Whether to store the full particle history, including
        particles, weights and ancestor indices.
        Default is True.
    verbose : bool, optional
        Whether to display SMC progress during execution.
        Default is False.

    Returns
    -------
    dict
        Dictionary containing the following entries:

        smc : particles.SMC
            Completed SMC object.
        particles : numpy.ndarray of shape (N, 3072)
            Final reconstructed particles at diffusion level zero.
        weights : numpy.ndarray of shape (N,)
            Final normalized particle weights.
        timesteps : numpy.ndarray of shape (n_steps + 1,)
            Decreasing sequence of diffusion levels, from
            1000 to 0.
        elapsed : float
            Execution time of the SMC loop, including diagnostic
            collection, in seconds.
        diagnostics : pandas.DataFrame
            Diagnostic history containing standard and auxiliary
            ESS, maximum weights, resampling events and
            genealogical diversity at each SMC iteration.

    Notes
    -----
    The pretrained diffusion model is passed as an argument
    rather than loaded inside this function. This allows the same
    UNet to be reused across multiple experimental runs.

    The SMC algorithm is executed iteration by iteration instead
    of calling smc.run() directly, allowing diagnostics to be
    collected throughout the diffusion process.

    Diagnostic collection does not require additional UNet
    evaluations or modify the SMC algorithm.

    The store_history parameter controls the full particle
    history independently of the diagnostic history, which
    is always collected.

    This function provides a common experimental pipeline for
    studying the influence of particle count, particle degeneracy,
    mask difficulty and resampling methods.
    """

    # 1. Random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 2. Prepare observation
    flat_mask, y = make_observation(image, mask)

    # 3. Diffusion timesteps
    timesteps = make_timesteps(n_steps=n_steps)

    # 4. Feynman-Kac model
    fk = MCGdiff(
        diffusion=diffusion,
        observation=y,
        mask=flat_mask,
        timesteps=timesteps,
    )

    # 5. Initialize SMC
    smc = particles.SMC(
        fk=fk,
        N=N,
        resampling=resampling,
        store_history=store_history,
        verbose=verbose,
    )

    # 6. Initialize diagnostics
    diagnostics = SMCDiagnostics(N)

    # 7. Run SMC and collect diagnostics
    start = perf_counter()

    for k, _ in enumerate(smc):
        diagnostics.update(
            smc=smc,
            k=k,
            diffusion_t=timesteps[k],
        )

    elapsed = perf_counter() - start

    # 8. Return results
    return {
        "smc": smc,
        "particles": smc.X.copy(),
        "weights": smc.W.copy(),
        "timesteps": np.asarray(timesteps),
        "elapsed": elapsed,
        "diagnostics": diagnostics.to_dataframe(),
    }