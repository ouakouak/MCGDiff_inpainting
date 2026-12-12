"""
Gaussian-mixture test bed for MCGdiff (Section 3 and Appendix B.3.1 of the paper).

With a Gaussian-mixture prior whose components have identity covariance,
everything needed to test MCGdiff is available in closed form:
- the score of every noisy marginal ``q_t``, hence the *optimal* noise
  predictor of Eq. (1.4): no neural network is involved;
- the posterior of a noiseless linear inverse problem, which is again a
  Gaussian mixture, so exact samples can be drawn.

The module provides a drop-in replacement of
``mcgdiff_inpainting.diffusion.Diffusion`` (same ``alphas_cumprod`` and
``transition`` interface) built on the exact score, so that the unchanged
``MCGdiff`` class can be run on it, plus the problem generator, the exact
posterior and the metrics used to compare samples with it.

"""

from dataclasses import dataclass

import numpy as np

from mcgdiff_inpainting.mcgdiff import MCGdiff


def linear_alphas_cumprod(T=1000, beta_start=0.2, beta_end=1e-4):
    """
    Cumulative products of the linearly DECREASING noise schedule of
    Annexe B.3.1 of the paper: betas from ``beta_start = 0.2`` down to
    ``beta_end = 1e-4``, hence ``alpha_bar[T] ~ 1e-47``.

    Note: the image pipeline (``diffusion.Diffusion`` with the pretrained
    HuggingFace model) uses the increasing DDPM schedule 1e-4 -> 0.02 of that
    model; this function is only for the synthetic Gaussian-mixture
    experiment, where there is no pretrained model.

    Parameters
    ----------
    T : int
        Number of diffusion steps.
    beta_start, beta_end : float
        First and last value of the linearly spaced ``betas``
        (``beta_start > beta_end``).

    Returns
    -------
    numpy.ndarray of shape (T + 1,)
        ``alphas_cumprod[0] = 1`` (clean level, repo convention) and
        ``alphas_cumprod[t]`` for ``t = 1, ..., T``.
    """
    betas = np.linspace(beta_start, beta_end, T)
    return np.concatenate([[1.0], np.cumprod(1.0 - betas)])


def make_timesteps(n_steps=20, T=1000, alphas_cumprod=None):
    """
    DDIM time grid, uniform in ``sqrt(alpha_bar)`` (2nd constraint of the
    paper's Fig. 8 caption, Annexe B.3.1): pick ``n_steps + 1`` values of
    ``sqrt(abar)`` uniformly in ``[sqrt(abar_T), sqrt(abar_0) = 1]`` and map
    them back to integer timesteps (``sqrt(abar_t)`` is strictly decreasing
    in ``t``). Returns timesteps from ``T`` down to ``0`` (repo convention).
    """
    if alphas_cumprod is None:
        alphas_cumprod = linear_alphas_cumprod(T=T)
    s = np.sqrt(np.asarray(alphas_cumprod, dtype=float))
    s_grid = np.linspace(s[-1], s[0], n_steps + 1)
    t_grid = np.interp(s_grid, s[::-1], np.arange(T, -1, -1))
    ts = np.rint(t_grid).astype(int)
    ts[0], ts[-1] = T, 0
    out = [T]
    for v in ts[1:]:
        if 0 <= v < out[-1]:
            out.append(int(v))
    if out[-1] != 0:
        out.append(0)
    return out


class GaussianMixturePrior:
    """
    Mixture ``q_data(x) = sum_k w_k N(x; mu_k, I)``.

    Parameters
    ----------
    means : array_like of shape (K, d)
        Component means.
    weights : array_like of shape (K,)
        Non-negative mixture weights (normalised internally).

    Notes
    -----
    Because every component has covariance ``I``, the noisy marginal
    ``q_t = sum_k w_k N(sqrt(abar_t) mu_k, I)`` is a mixture with identity
    covariance too: ``abar_t * I + (1 - abar_t) * I = I``.
    """

    def __init__(self, means, weights):
        self.means = np.asarray(means, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.weights = self.weights / self.weights.sum()
        self.log_w = np.log(self.weights)

    @classmethod
    def paper_grid(cls, dim, rng, spacing=8.0):
        """
        Prior of Appendix B.3.1: 25 components on a 5 x 5 grid.

        The mean of component ``(i, j)`` is ``(spacing*i, spacing*j,
        spacing*i, spacing*j, ...)`` in dimension ``dim``, with
        ``i, j in {-2, ..., 2}``; the unnormalised weights are drawn
        from a chi-squared law with one degree of freedom.
        """
        grid = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
        means = np.array([np.resize([spacing * i, spacing * j], dim) for i, j in grid])
        return cls(means, rng.chisquare(df=1, size=len(grid)))

    def rotated(self, Vbar):
        """
        Law of ``Vbar^T X`` for an orthonormal ``Vbar`` (shape (d, d)).

        The covariance stays ``I`` and the means become ``Vbar^T mu_k``,
        so the rotated prior is again a Gaussian mixture.
        """
        return GaussianMixturePrior(self.means @ Vbar, self.weights)

    def sample(self, n, rng):
        """Draw ``n`` independent samples, shape ``(n, d)``."""
        k = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.means[k] + rng.standard_normal((n, self.means.shape[1]))

    def responsibilities(self, x, scale=1.0):
        """
        Posterior component probabilities ``p(k | x)``.

        Parameters
        ----------
        x : numpy.ndarray of shape (n, d)
            Points.
        scale : float
            Mixture is taken as ``sum_k w_k N(scale * mu_k, I)``
            (``scale = sqrt(abar_t)`` for the noisy marginal ``q_t``).

        Returns
        -------
        numpy.ndarray of shape (n, K)
            Rows sum to one.
        """
        m = scale * self.means
        # ||x||^2 is common to all components and cancels.
        logp = self.log_w + x @ m.T - 0.5 * np.sum(m**2, axis=1)
        logp -= logp.max(axis=1, keepdims=True)
        r = np.exp(logp)
        return r / r.sum(axis=1, keepdims=True)

    def eps(self, x, alpha_bar):
        """
        Optimal noise predictor of Eq. (1.4), in closed form.

        ``eps(x, t) = -sqrt(1 - abar_t) * grad log q_t(x)`` with
        ``grad log q_t(x) = sum_k r_k(x) (sqrt(abar_t) mu_k - x)``.
        """
        s = np.sqrt(alpha_bar)
        r = self.responsibilities(x, scale=s)
        score = s * (r @ self.means) - x
        return -np.sqrt(1.0 - alpha_bar) * score


class GMDiffusion:
    """
    Diffusion model with the EXACT score of a Gaussian-mixture prior: no
    neural network is involved.

    Drop-in replacement for ``mcgdiff_inpainting.diffusion.Diffusion``: same
    interface (``alphas_cumprod`` with ``alphas_cumprod[0] = 1``, and
    ``transition(x, t, t_prev) -> (mean, std)``), so the unchanged ``MCGdiff``
    class runs on it. As in Annexe B.3.1 of the paper ("Score"), every noisy
    marginal ``q_t`` of a Gaussian mixture with identity covariances is
    itself a Gaussian mixture, so its score is available in closed form and
    is the optimum of the training objective (1.4).

    Parameters
    ----------
    prior : GaussianMixturePrior
        Prior in the basis in which the filter runs (e.g. the SVD basis
        ``Vbar`` of Section 2.1; the covariance stays ``I`` there).
    eta : float, optional
        DDIM stochasticity. ``eta = 1`` gives the DDPM variance, as in the
        paper. Default is 1.0.
    final_std : float, optional
        Standard deviation of the last transition ``t_1 -> 0``. DDIM with
        ``eta = 1`` has zero variance there, so it must be set by hand.
        Default is ``0.01``, i.e. ``kappa^2 = 1e-4`` of Annexe B.3.1 (the
        CIFAR-10 experiments of the repo use the same value). ``None``
        falls back to ``sqrt(1 - alpha_bar[t_1])``.
    alphas_cumprod : numpy.ndarray, optional
        Noise schedule with ``alphas_cumprod[0] = 1``. Default is
        ``linear_alphas_cumprod()``, the DECREASING schedule of Annexe B.3.1
        (betas 0.2 -> 1e-4, ``alpha_bar[T] ~ 1e-47``). Do NOT use this class
        for the image pipeline: there, keep the DDPM schedule of the
        pretrained HF model via ``diffusion.Diffusion``.

    Attributes
    ----------
    prior : GaussianMixturePrior
    eta : float
    final_std : float or None
    alphas_cumprod : numpy.ndarray
    """

    def __init__(self, prior, eta=1.0, final_std=0.01, alphas_cumprod=None):
        self.prior = prior
        self.eta = eta
        self.final_std = final_std
        self.alphas_cumprod = (
            linear_alphas_cumprod() if alphas_cumprod is None else alphas_cumprod
        )

    def transition(self, x, t, t_prev):
        """
        DDIM backward kernel ``p_{t_prev}(. | x_t)``, Eq. (1.3), with the
        exact score of the mixture.

        Parameters
        ----------
        x : numpy.ndarray of shape (n, d)
            Current states.
        t, t_prev : int
            Current and next (smaller) diffusion timesteps.

        Returns
        -------
        mean : numpy.ndarray of shape (n, d)
        std : float
            Common standard deviation of the Gaussian kernel.

        Notes
        -----
        ``x0_hat`` is Tweedie's ``E[x0 | x_t]`` written in the numerically
        stable form ``sqrt(a) * x + (1 - a) * E[mu | x_t]``. It is
        algebraically identical to ``(x + (1 - a) grad log q_t) / sqrt(a)``
        but, unlike the latter, stays correct when ``alpha_bar ~ 1e-47``
        (the paper's decreasing schedule): there ``1 - a`` rounds to ``1.0``
        in float64 and the naive form cancels catastrophically and divides
        by ``sqrt(a) ~ 1e-23``.
        """
        a_t, a_p = self.alphas_cumprod[t], self.alphas_cumprod[t_prev]
        r = self.prior.responsibilities(x, scale=np.sqrt(a_t))
        mu_bar = r @ self.prior.means  # E[mu | x_t]
        x0_hat = np.sqrt(a_t) * x + (1.0 - a_t) * mu_bar  # stable Tweedie
        eps = np.sqrt(1.0 - a_t) * (
            x - np.sqrt(a_t) * mu_bar
        )  # -sqrt(1-a) * grad log q_t
        sigma = self.eta * np.sqrt((1 - a_p) / (1 - a_t) * (1 - a_t / a_p))
        mean = (
            np.sqrt(a_p) * x0_hat + np.sqrt(max(0.0, 1 - a_p - sigma**2)) * eps
        )  # Eq. (1.3)
        if t_prev == 0:
            sigma = np.sqrt(1 - a_t) if self.final_std is None else self.final_std
        return mean, float(sigma)


class GuidedProposalNoWeights(MCGdiff):
    """
    Ablation of MCGdiff: same guided proposal, SMC weights removed.

    ``logG = logeta = 0`` makes every particle weight equal, so the filter
    never resamples and the particles are independent runs of the guided
    backward process of Eq. (2.3). What separates this class from
    ``MCGdiff`` is exactly the weight function of Eq. (2.4).
    """

    def logG(self, k, xp, x):
        return np.zeros(x.shape[0])

    def logeta(self, k, x):
        return np.zeros(x.shape[0])


@dataclass
class InverseProblem:
    """
    Noiseless linear inverse problem ``y = A x*`` with a mixture prior.

    The problem is stored in the SVD basis of Section 2.1, where it is an
    inpainting of the first ``d_y`` coordinates: ``x_bar = Vbar^T x``,
    ``y_bar = S^{-1} U^T y`` equals ``x_bar[:d_y]``.

    Attributes
    ----------
    prior : GaussianMixturePrior
        Prior in the original basis.
    prior_rot : GaussianMixturePrior
        Prior in the SVD basis (where the filter runs).
    A : numpy.ndarray of shape (d_y, d_x)
    y : numpy.ndarray of shape (d_y,)
    x_star : numpy.ndarray of shape (d_x,)
        Ground truth used to generate ``y``.
    Vbar : numpy.ndarray of shape (d_x, d_x)
        Orthonormal matrix; first ``d_y`` columns span the row space of A.
    y_bar : numpy.ndarray of shape (d_y,)
        Observation in the SVD basis.
    post_w : numpy.ndarray of shape (K,)
        Exact posterior weights of the mixture components.
    """

    prior: GaussianMixturePrior
    prior_rot: GaussianMixturePrior
    A: np.ndarray
    y: np.ndarray
    x_star: np.ndarray
    Vbar: np.ndarray
    y_bar: np.ndarray
    post_w: np.ndarray

    @property
    def d_x(self):
        return self.prior.means.shape[1]

    @property
    def d_y(self):
        return len(self.y_bar)

    @property
    def effective_modes(self):
        """``1 / sum_k post_w_k^2``: number of posterior modes that matter."""
        return float(1.0 / np.sum(self.post_w**2))

    def exact_mean(self):
        """Posterior mean in the SVD basis, shape ``(d_x,)``."""
        free = self.post_w @ self.prior_rot.means[:, self.d_y :]
        return np.concatenate([self.y_bar, free])

    def sample_posterior(self, n, rng):
        """
        Exact posterior samples in the SVD basis, shape ``(n, d_x)``.

        The observed coordinates equal ``y_bar``; the free ones follow
        ``sum_k post_w_k N(mu_k[d_y:], I)``.
        """
        k = rng.choice(len(self.post_w), size=n, p=self.post_w)
        free = self.prior_rot.means[k, self.d_y :]
        free = free + rng.standard_normal(free.shape)
        return np.concatenate(
            [np.broadcast_to(self.y_bar, (n, self.d_y)), free], axis=1
        )

    def to_original_basis(self, x_bar):
        """Map SVD-basis samples ``(n, d_x)`` back to the original ``x``."""
        return x_bar @ self.Vbar.T


def make_problem(d_x, d_y, seed, spacing=8.0, operator="random"):
    """
    Draw a random prior, measurement operator and observation.

    Parameters
    ----------
    d_x, d_y : int
        State and observation dimensions (``0 < d_y < d_x``).
    seed : int
        The problem is a deterministic function of ``(seed, d_x, d_y)``.
    spacing : float
        Distance scale of the mixture grid.
    operator : {"random", "inpainting"}
        ``"random"``: ``A = U diag(s) V^T`` with Gaussian ``U, V`` and
        singular values uniform in ``[0.1, 1]`` (Appendix B.3.1);
        ``"inpainting"``: ``A`` selects the first ``d_y`` coordinates.

    Returns
    -------
    InverseProblem
    """
    rng = np.random.default_rng([seed, d_x, d_y])
    prior = GaussianMixturePrior.paper_grid(d_x, rng, spacing)

    if operator == "inpainting":
        U, s, Vt = np.eye(d_y), np.ones(d_y), np.eye(d_x)
    elif operator == "random":
        U, _, Vt = np.linalg.svd(rng.standard_normal((d_y, d_x)), full_matrices=True)
        s = np.sort(rng.uniform(0.1, 1.0, size=d_y))[::-1]
    else:
        raise ValueError(f"Unknown operator: {operator!r}")

    A = (U * s) @ Vt[:d_y]
    x_star = prior.sample(1, rng)[0]
    y = A @ x_star  # noiseless observation
    Vbar = Vt.T
    y_bar = (U.T @ y) / s  # S^{-1} U^T y  (= Vbar[:, :d_y]^T x_star)

    prior_rot = prior.rotated(Vbar)
    # Exact posterior weights: w_k * N(y_bar; mu_k[:d_y], I)
    logw = prior_rot.log_w - 0.5 * np.sum(
        (y_bar - prior_rot.means[:, :d_y]) ** 2, axis=1
    )
    post_w = np.exp(logw - logw.max())
    post_w /= post_w.sum()
    return InverseProblem(prior, prior_rot, A, y, x_star, Vbar, y_bar, post_w)


class SlicedWassersteinReference:
    """
    Sliced Wasserstein-2 distance to a fixed reference sample.

    The random directions and the reference quantiles are computed once,
    so that several samples can be compared with the same reference and
    the same directions (paired comparison, and much faster).

    Parameters
    ----------
    reference : numpy.ndarray of shape (n_ref, d)
        Exact samples.
    n_proj : int
        Number of random one-dimensional projections.
    rng : numpy.random.Generator
        Draws the directions.
    """

    LEVELS = np.linspace(0.005, 0.995, 200)

    def __init__(self, reference, n_proj, rng):
        theta = rng.standard_normal((reference.shape[1], n_proj))
        self.theta = theta / np.linalg.norm(theta, axis=0)
        self.ref_quantiles = np.quantile(reference @ self.theta, self.LEVELS, axis=0)

    def distance(self, x):
        """Estimated ``SW_2`` between the samples ``x`` and the reference."""
        qx = np.quantile(x @ self.theta, self.LEVELS, axis=0)
        return float(np.sqrt(np.mean((qx - self.ref_quantiles) ** 2)))


def mode_frequencies(x_bar, prior_rot):
    """
    Empirical share of samples in each mixture component.

    Each sample is assigned to its most probable component
    (``argmax_k p(k | x)``). Returns an array of shape ``(K,)`` summing to 1.
    """
    k = prior_rot.responsibilities(x_bar).argmax(axis=1)
    return np.bincount(k, minlength=len(prior_rot.weights)) / len(k)
