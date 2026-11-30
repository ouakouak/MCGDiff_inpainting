"""
DDIM diffusion adapter using Gabriel's mcg_diff package.

Load a pretrained CIFAR-10 diffusion model and compute backward
DDIM transition parameters for the MCGdiff algorithm.
"""

import numpy as np
import torch
from diffusers import DDPMPipeline

from mcg_diff.sgm import ScoreModel, ddim_parameters


class EpsilonNet(torch.nn.Module):
    """
    Adapt flattened CIFAR-10 particles to the Hugging Face UNet.

    Convert flattened particles into RGB images before noise
    prediction and flatten the predicted noise back into vectors.

    Parameters
    ----------
    unet : torch.nn.Module
        Pretrained UNet used to predict diffusion noise.

    Attributes
    ----------
    unet : torch.nn.Module
        Underlying noise prediction network.
    """

    def __init__(self, unet):
        """
        Initialize the noise prediction adapter.

        Parameters
        ----------
        unet : torch.nn.Module
            Pretrained Hugging Face UNet.
        """
        super().__init__()
        self.unet = unet

    def forward(self, x, t):
        """
        Predict the noise associated with a batch of particles.

        Parameters
        ----------
        x : torch.Tensor of shape (N, 3072)
            Flattened CIFAR-10 particles at diffusion level t.
        t : int
            Current diffusion timestep, between 1 and 1000.

        Returns
        -------
        torch.Tensor of shape (N, 3072)
            Predicted noise for each flattened particle.

        Notes
        -----
        CIFAR-10 images have shape (3, 32, 32).

        Our diffusion convention includes the clean level t = 0,
        whereas Hugging Face uses indices from 0 to 999.
        Therefore, our timestep t corresponds to Hugging Face t - 1.
        """

        # x: (N, 3072) -> (N, 3, 32, 32)
        images = x.reshape(-1, 3, 32, 32)

        # Our timestep t corresponds to Hugging Face t-1
        eps = self.unet(images, int(t) - 1).sample

        return eps.reshape(-1, 3072)


class Diffusion:
    """
    Pretrained CIFAR-10 diffusion model with DDIM transitions.

    Provide an interface between the Hugging Face pretrained DDPM
    model, Gabriel's DDIM implementation and the MCGdiff algorithm.

    Parameters
    ----------
    model_id : str, optional
        Hugging Face identifier of the pretrained diffusion model.
    eta : float, optional
        DDIM stochasticity parameter, between 0 and 1.
        A value of 0 gives deterministic standard DDIM transitions,
        while 1 corresponds to the fully stochastic DDIM setting.
    device : str or torch.device, optional
        Device used for model inference. CUDA is selected
        automatically when available, otherwise CPU is used.
    batch_size : int, optional
        Maximum number of particles processed simultaneously
        by the UNet.
    final_std : float, optional
        Positive standard deviation used for the final transition
        to avoid a degenerate Gaussian transition in MCGdiff.

    Attributes
    ----------
    device : torch.device
        Device on which the model is evaluated.
    eta : float
        DDIM stochasticity parameter.
    batch_size : int
        Number of particles processed per inference batch.
    final_std : float
        Regularized standard deviation of the final transition.
    alphas_cumprod : numpy.ndarray
        Cumulative diffusion coefficients, including alpha_bar[0] = 1.
    score_model : ScoreModel
        Noise prediction model compatible with Gabriel's DDIM
        implementation.
    """

    def __init__(
        self,
        model_id="google/ddpm-cifar10-32",
        eta=1.0,
        device=None,
        batch_size=32,
        final_std=0.01,
    ):
        """
        Initialize the pretrained diffusion model.

        Parameters
        ----------
        model_id : str, optional
            Identifier of the pretrained Hugging Face DDPM model.
        eta : float, optional
            DDIM stochasticity parameter.
        device : str or torch.device, optional
            Device used for inference.
        batch_size : int, optional
            Maximum number of particles per inference batch.
        final_std : float, optional
            Standard deviation of the regularized final transition.

        Raises
        ------
        ValueError
            If eta is outside [0, 1] or final_std is not positive.

        Notes
        -----
        The pretrained UNet is frozen and used only for inference.
        No additional training or gradient computation is required.

        The cumulative diffusion coefficients are shifted to include
        the clean level t = 0, for which alpha_bar[0] = 1.
        """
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
        """
        Compute the parameters of a backward DDIM transition.

        The transition is represented by an isotropic Gaussian
        distribution with a particle-dependent mean and a shared
        scalar standard deviation.

        Parameters
        ----------
        x : array-like of shape (N, 3072)
            Current flattened particles at diffusion level t.
        t : int
            Current diffusion timestep.
        t_prev : int
            Target diffusion timestep, corresponding to a less
            noisy level.

        Returns
        -------
        mean : numpy.ndarray of shape (N, 3072)
            Mean of the backward transition for each particle.
        std : float
            Standard deviation shared by all particles and
            coordinates.

        Raises
        ------
        ValueError
            If the timesteps do not satisfy
            0 <= t_prev < t <= 1000, or if the particle array
            does not have shape (N, 3072).

        Notes
        -----
        Transition parameters are computed using Gabriel's
        ddim_parameters function.

        Particles are processed in batches to reduce memory usage
        during UNet inference.

        Standard DDIM has zero transition variance at the clean
        level because alpha_bar[0] = 1. To avoid a degenerate
        Gaussian transition in MCGdiff, the final standard
        deviation is replaced by final_std.

        This regularization modifies the final transition of the
        original DDIM generative process.

        This method only computes transition parameters.
        Sampling from the transition is performed in MCGdiff.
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
    """
    Generate a decreasing sequence of diffusion timesteps.

    Construct a regularly spaced grid between the maximum noise
    level (1000) and the clean level (0), rounded to integers.

    Parameters
    ----------
    n_steps : int, optional
        Number of backward diffusion transitions, between
        1 and 1000.

    Returns
    -------
    list of int
        Decreasing sequence of n_steps + 1 diffusion levels,
        including both 1000 and 0.

    Raises
    ------
    ValueError
        If n_steps is outside the interval [1, 1000].

    Examples
    --------
    >>> make_timesteps(n_steps=4)
    [1000, 750, 500, 250, 0]

    Notes
    -----
    The number of diffusion levels is one greater than the
    number of transitions.
    """

    if not 1 <= n_steps <= 1000:
        raise ValueError("n_steps must be between 1 and 1000.")

    return np.rint(
        np.linspace(1000, 0, n_steps + 1)
    ).astype(int).tolist()