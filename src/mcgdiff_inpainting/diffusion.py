
"""DDIM diffusion adapter using Gabriel's mcg_diff package."""

import numpy as np
import torch
from diffusers import DDPMPipeline

from mcg_diff.sgm import ScoreModel, ddim_parameters


class EpsilonNet(torch.nn.Module):
    """Adapt flattened CIFAR-10 particles to Hugging Face UNet."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x, t):
        # x: (N, 3072) -> (N, 3, 32, 32)
        images = x.reshape(-1, 3, 32, 32)

        # Our timestep t corresponds to Hugging Face t-1
        eps = self.unet(images, int(t) - 1).sample

        return eps.reshape(-1, 3072)


class Diffusion:
    """Pretrained CIFAR-10 model with DDIM transitions."""

    def __init__(
        self,
        model_id="google/ddpm-cifar10-32",
        eta=1.0,
        device=None,
        batch_size=32,
        final_std=0.01,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.eta = eta
        self.batch_size = batch_size
        self.final_std = final_std

        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1.")

        if final_std <= 0:
            raise ValueError("final_std must be positive.")

        # Load pretrained DDPM model
        pipeline = DDPMPipeline.from_pretrained(model_id)

        unet = pipeline.unet.to(self.device)
        unet.eval()
        unet.requires_grad_(False)

        # HF indices: 0 ... 999
        # Our indices: 0 (clean) ... 1000
        alphas = pipeline.scheduler.alphas_cumprod

        alpha = torch.cat([
            torch.ones(1, dtype=alphas.dtype),
            alphas.cpu(),
        ]).to(self.device)

        # Interface expected by MCGdiff
        self.alphas_cumprod = alpha.cpu().numpy()

        # Gabriel's ScoreModel
        self.score_model = ScoreModel(
            net=EpsilonNet(unet).to(self.device),
            alphas_cumprod=alpha,
            device=self.device,
        )

    @torch.inference_mode()
    def transition(self, x, t, t_prev):
        """Compute backward DDIM transition parameters.

        Args:
            x: particles of shape (N, 3072)
            t: current diffusion level
            t_prev: next, less noisy level

        Returns:
            mean: NumPy array of shape (N, 3072)
            std: scalar standard deviation
        """

        if not 0 <= t_prev < t <= 1000:
            raise ValueError("Invalid diffusion timesteps.")

        x = np.asarray(x, dtype=np.float32)

        if x.ndim != 2 or x.shape[1] != 3072:
            raise ValueError("Expected shape (N, 3072).")

        means = []
        std = None

        for i in range(0, len(x), self.batch_size):

            batch = torch.as_tensor(
                x[i:i + self.batch_size],
                device=self.device,
            )

            # Reuse implementation directly
            mean, noise = ddim_parameters(
                x=batch,
                score_model=self.score_model,
                t=int(t),
                t_prev=int(t_prev),
                eta=self.eta,
            )

            means.append(mean.cpu().numpy())
            std = float(noise.item())

        # Standard DDIM has zero variance at clean level.
        # Our MCGdiff currently requires positive variance.
        if t_prev == 0:
            std = self.final_std

        return np.concatenate(means, axis=0), std


def make_timesteps(n_steps=100):
    """Generate decreasing levels from 1000 to 0."""

    if not 1 <= n_steps <= 1000:
        raise ValueError("n_steps must be between 1 and 1000.")

    return np.rint(
        np.linspace(1000, 0, n_steps + 1)
    ).astype(int).tolist()
