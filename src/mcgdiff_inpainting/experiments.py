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