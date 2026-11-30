"""
MCGdiff for noiseless image inpainting using Chopin's particles library.

Implement the Feynman-Kac representation of MCGdiff, including
guided backward diffusion transitions, incremental potentials
and auxiliary weights for the Auxiliary Particle Filter (APF).
"""

from __future__ import annotations

import numpy as np
import particles


class MCGdiff(particles.FeynmanKac):
    """
    MCGdiff for noiseless image inpainting.

    Define a Feynman-Kac model targeting the posterior distribution
    of missing image coordinates given exactly observed pixels.

    The model combines pretrained backward diffusion transitions
    with Gaussian guiding potentials and uses an Auxiliary Particle
    Filter (APF) to approximate successive intermediate distributions.

    Parameters
    ----------
    diffusion : Diffusion
        Pretrained diffusion model adapter providing:

        - alphas_cumprod:
            Array of cumulative diffusion coefficients,
            with alpha[0] = 1.

        - transition(x, t, t_prev):
            Returns the mean and standard deviation of the
            backward transition from diffusion level t to t_prev.

            x has shape (N, d).
            mean has shape (N, d).
            std is a positive scalar or broadcastable array.

    observation : array-like of shape (d_obs,)
        Observed pixel values.
    mask : array-like of shape (d,)
        Boolean observation mask.
        True indicates an observed coordinate.
        False indicates a missing coordinate.
    timesteps : sequence of int
        Strictly decreasing diffusion levels ending at zero.
        Level zero represents the clean image.

    Attributes
    ----------
    diffusion : Diffusion
        Pretrained diffusion model adapter.
    mask : numpy.ndarray of shape (d,)
        Flattened boolean observation mask.
    obs_idx : numpy.ndarray
        Indices of observed coordinates.
    free_idx : numpy.ndarray
        Indices of missing coordinates.
    d : int
        Total dimension of the image.
    y : numpy.ndarray of shape (d_obs,)
        Observed pixel values.
    timesteps : tuple of int
        Decreasing sequence of diffusion levels.
    alpha : numpy.ndarray
        Cumulative diffusion coefficients.
    T : int
        Number of SMC iterations, including initialization.

    Notes
    -----
    The SMC iteration index k increases from 0 to T - 1,
    while the corresponding diffusion timestep decreases
    from the maximum noise level to zero.

    At intermediate diffusion levels, the target distribution is

        phi_t(x_t) proportional to p_t(x_t) * g_t(x_t),

    where p_t is the diffusion marginal and g_t is the guiding
    potential constructed from the observed pixels.

    The incremental weights depend only on the ancestor particles,
    allowing a fully adapted APF construction.
    """


    def __init__(self, diffusion, observation, mask, timesteps):
        """
        Initialize the MCGdiff Feynman-Kac model.

        Parameters
        ----------
        diffusion : Diffusion
            Pretrained diffusion model adapter.
        observation : array-like of shape (d_obs,)
            Observed pixel values.
        mask : array-like
            Boolean observation mask, flattened internally.
        timesteps : sequence of int
            Strictly decreasing diffusion levels ending at zero.

        Raises
        ------
        ValueError
            If fewer than two timesteps are provided, the final
            timestep is not zero, the timesteps are not strictly
            decreasing, the observation size does not match the
            mask, or the diffusion coefficients are invalid.

        Notes
        -----
        The Feynman-Kac horizon T is the number of diffusion
        levels, including the initial and final levels.

        Consequently, T - 1 backward transitions are performed.
        """

        self.diffusion = diffusion

        # Observation mask
        self.mask = np.asarray(mask, dtype=bool).reshape(-1)

        self.obs_idx = np.flatnonzero(self.mask)
        self.free_idx = np.flatnonzero(~self.mask)

        self.d = self.mask.size

        # Observed pixel values
        self.y = np.asarray(
            observation, dtype=float
        ).reshape(-1)

        # Diffusion levels: n -> ... -> 0
        self.timesteps = tuple(int(t) for t in timesteps)

        if len(self.timesteps) < 2:
            raise ValueError("At least two timesteps are required.")

        if self.timesteps[-1] != 0:
            raise ValueError("The final timestep must be 0.")

        if any(
            a <= b
            for a, b in zip(
                self.timesteps,
                self.timesteps[1:]
            )
        ):
            raise ValueError(
                "Timesteps must be strictly decreasing."
            )

        if len(self.y) != len(self.obs_idx):
            raise ValueError(
                "Observation size does not match the mask."
            )

        # Diffusion noise schedule
        self.alpha = np.asarray(
            self.diffusion.alphas_cumprod,
            dtype=float
        )

        if not np.isclose(self.alpha[0], 1.0):
            raise ValueError(
                "alpha[0] must equal 1 (clean image level)."
            )

        for t in self.timesteps[:-1]:
            if not 0 < self.alpha[t] < 1:
                raise ValueError(
                    "Noisy levels must satisfy 0 < alpha[t] < 1."
                )

        super().__init__(T=len(self.timesteps))


    @staticmethod
    def _log_normal_diag(x, mean, variance):
        """
        Compute the log density of a diagonal Gaussian distribution.

        Parameters
        ----------
        x : numpy.ndarray
            Points at which the Gaussian density is evaluated.
        mean : numpy.ndarray
            Gaussian mean, broadcastable to the shape of x.
        variance : float or numpy.ndarray
            Diagonal Gaussian variance, broadcastable to the
            shape of x.

        Returns
        -------
        numpy.ndarray
            Log density evaluated at each point, summed over
            the last dimension.

        Raises
        ------
        ValueError
            If any variance is non-positive.

        Notes
        -----
        For a diagonal Gaussian distribution, the log density is

            log N(x; mean, variance)
                = -0.5 * sum(
                    (x - mean)**2 / variance
                    + log(2 * pi * variance)
                ).

        Log densities are used to improve numerical stability
        when computing weights in high-dimensional spaces.
        """

        variance = np.asarray(variance, dtype=float)

        if np.any(variance <= 0):
            raise ValueError(
                "Gaussian variance must be strictly positive."
            )

        return -0.5 * np.sum(
            (x - mean) ** 2 / variance
            + np.log(2 * np.pi * variance),
            axis=-1
        )


    def M0(self, N):
        """
        Sample particles from the initial Feynman-Kac distribution.

        Parameters
        ----------
        N : int
            Number of particles to sample.

        Returns
        -------
        x : numpy.ndarray of shape (N, d)
            Initial particles at the highest diffusion level.

        Notes
        -----
        The initial target distribution is

            phi_t(x) proportional to p_t(x) * g_t(x),

        where the diffusion prior p_t is taken to be a standard
        Gaussian distribution.

        Missing coordinates are sampled from N(0, 1).

        Observed coordinates are sampled from the normalized
        product of the standard Gaussian prior and the Gaussian
        guiding potential.

        Their mean and variance are

            mean = sqrt(alpha) * y / (2 - alpha)

            variance = (1 - alpha) / (2 - alpha).

        Since particles are sampled directly from the initial
        target distribution, their initial weights are uniform.
        """

        t = self.timesteps[0]
        alpha = self.alpha[t]

        # Initial gaussian prior of diffusion ~ N(0, Id)
        x = np.random.standard_normal((N,self.d)) # Matrix of size (N, d) from N(0, 1)

        # Filled observed pixels with diffusion correction
        mean = np.sqrt(alpha) * self.y / (2 - alpha)
        std = np.sqrt((1 - alpha) / (2 - alpha))

        x[:, self.obs_idx] = (
            mean
            + std
            * np.random.standard_normal(
                (N, len(self.obs_idx))
            )
        )

        return x

    # ---------------------------------------------------------
    # Diffusion transition parameters
    # ---------------------------------------------------------

    def _step_info(self, k, xp):
        """
        Retrieve the parameters of a backward diffusion transition.

        Parameters
        ----------
        k : int
            Current SMC iteration index, greater than zero.
        xp : numpy.ndarray of shape (N, d)
            Ancestor particles at the previous SMC iteration.

        Returns
        -------
        parent_t : int
            Diffusion level of the ancestor particles.
        child_t : int
            Target diffusion level after propagation.
        mean : numpy.ndarray of shape (N, d)
            Mean of the backward transition for each particle.
        std : numpy.ndarray
            Scalar or broadcastable standard deviation of the
            backward transition.

        Notes
        -----
        The SMC iteration index k is mapped to two consecutive
        levels in the selected diffusion timestep sequence.

        The transition is computed by the pretrained diffusion
        adapter and corresponds to

            p(x_child | x_parent) = N(mean, std**2).

        This method computes transition parameters only.
        No particle propagation is performed here.
        """

        parent_t = self.timesteps[k - 1]
        child_t = self.timesteps[k]

        mean, std = self.diffusion.transition(
            xp,
            parent_t,
            child_t
        )

        mean = np.asarray(mean, dtype=float)
        std = np.asarray(std, dtype=float)

        # if mean.shape != xp.shape:
        #     raise ValueError(
        #         "Transition mean must have shape (N, d)."
        #     )

        # if np.any(std <= 0):
        #     raise ValueError(
        #         "Transition std must be positive."
        #     )

        return parent_t, child_t, mean, std


    # ---------------------------------------------------------
    # Guiding potential for guided diffusion
    # ---------------------------------------------------------

    def _log_g(self, x, t):
        """
        Evaluate the log guiding potential at a diffusion level.

        Parameters
        ----------
        x : numpy.ndarray of shape (N, d)
            Particles at diffusion level t.
        t : int
            Positive diffusion timestep.

        Returns
        -------
        numpy.ndarray of shape (N,)
            Log guiding potential for each particle.

        Notes
        -----
        The guiding potential is defined on the observed
        coordinates using the forward diffusion distribution
        of the observation y:

            g_t(x) = N(
                x_obs;
                sqrt(alpha_t) * y,
                (1 - alpha_t) * I
            ).

        Here, alpha_t denotes the cumulative diffusion
        coefficient at level t.

        This potential encourages particles whose observed
        coordinates are consistent with the diffused observation.

        Missing coordinates do not contribute directly to the
        guiding potential.

        At t = 0, the guiding potential becomes an exact
        observation constraint and cannot be evaluated as an
        ordinary Gaussian density.
        """

        a = self.alpha[t]

        return self._log_normal_diag(
            x[:, self.obs_idx],
            np.sqrt(a) * self.y,
            1 - a
        )


    # ---------------------------------------------------------
    # Auxiliary weights
    # ---------------------------------------------------------

    def _log_omega(self, k, xp):
        """
        Compute the log incremental weight for each ancestor.

        Parameters
        ----------
        k : int
            Current SMC iteration index, greater than zero.
        xp : numpy.ndarray of shape (N, d)
            Ancestor particles at the parent diffusion level.

        Returns
        -------
        numpy.ndarray of shape (N,)
            Unnormalized log incremental weights.

        Notes
        -----
        The MCGdiff incremental weight is defined as

            omega(x_parent)
                = C(x_parent) / g_parent(x_parent),

        where C is the normalization constant of the guided
        backward transition:

            C(x_parent)
                = integral [
                    p(x_child | x_parent)
                    * g_child(x_child)
                ] dx_child.

        Since the backward transition and the guiding potential
        are Gaussian on the observed coordinates, the integral
        is available in closed form:

            C(x_parent) = N(
                sqrt(alpha_child) * y;
                mean_obs,
                var_transition + 1 - alpha_child
            ).

        The log weight is therefore

            log_omega = log_C - log_g_parent.

        At the final diffusion level, alpha_child = 1 and
        the guiding potential becomes a Dirac constraint.
        The normalization constant reduces to the backward
        transition density evaluated at the observation y.

        This requires a positive final transition variance,
        provided by the diffusion adapter through final_std.

        The incremental weight depends only on the ancestor
        particle, which makes the fully adapted APF possible.

        See equations (2.3)-(2.6) of the MCGdiff paper for
        the guided transition and auxiliary weight construction.
        """

        parent_t, child_t, mean, std = (
            self._step_info(k, xp)
        )

        a = self.alpha[child_t]

        # Normalization constant of guided transition
        #
        # C = integral p(child | parent) g_child(child) dchild
        #
        # At child_t = 0, g_0 is an exact observation
        # constraint (Dirac), handled by the same formula.

        mean_obs = mean[:, self.obs_idx]

        var_transition = np.broadcast_to(
            std**2,
            mean.shape
        )[:, self.obs_idx]

        log_C = self._log_normal_diag(
            np.broadcast_to(
                np.sqrt(a) * self.y,
                mean_obs.shape
            ),
            mean_obs,
            var_transition + (1 - a)
        )

        log_g_parent = self._log_g(
            xp,
            parent_t
        )

        return log_C - log_g_parent

    # ---------------------------------------------------------
    # Feynman-Kac incremental potential
    # ---------------------------------------------------------

    def logG(self, k, xp, x):
        """
        Evaluate the log incremental Feynman-Kac potential.

        Parameters
        ----------
        k : int
            Current SMC iteration index.
        xp : numpy.ndarray of shape (N, d) or None
            Ancestor particles. Not used at initialization.
        x : numpy.ndarray of shape (N, d)
            Current particles after propagation.

        Returns
        -------
        numpy.ndarray of shape (N,)
            Log incremental potential for each particle.

        Notes
        -----
        At initialization, particles are sampled directly from
        the initial target distribution through M0. Therefore,

            G_0(x) = 1,

        and the corresponding log potential is zero.

        For subsequent iterations,

            G_k(xp, x) = omega_k(xp).

        The incremental potential depends only on the ancestor
        xp because the propagation kernel is constructed as
        the normalized product of the backward diffusion
        transition and the guiding potential.

        This method is called by the particles library during
        the particle reweighting step.
        """
        if k == 0:
            return np.zeros(x.shape[0])

        return self._log_omega(k, xp)


    # ---------------------------------------------------------
    # Feynman-Kac auxiliary potential
    # ---------------------------------------------------------

    def logeta(self, k, x):
        """
        Evaluate the log auxiliary potential for the APF.

        Parameters
        ----------
        k : int
            Current SMC iteration index, before the next
            propagation step.
        x : numpy.ndarray of shape (N, d)
            Current particles used as candidate ancestors.

        Returns
        -------
        numpy.ndarray of shape (N,)
            Log auxiliary potential for each candidate ancestor.

        Notes
        -----
        The auxiliary potential anticipates the incremental
        weight associated with the next SMC iteration:

            eta_k(x) = omega_{k+1}(x).

        Consequently, the auxiliary resampling weights are

            W_aux[i] proportional to W[i] * eta_k(x[i]).

        Since the auxiliary potential matches the next
        incremental potential, the APF is fully adapted.

        When resampling is performed, the subsequent importance
        weight correction cancels the incremental potential:

            G_{k+1}(x, x_next) / eta_k(x) = 1.

        The resulting particles therefore have uniform weights
        after resampling and propagation.

        Defining this method activates the auxiliary particle
        filter mechanism in the particles library.
        """
        return self._log_omega(k + 1, x)


    def M(self, k, xp):
        """
        Sample particles from the guided backward diffusion transition.

        Parameters
        ----------
        k : int
            Current SMC iteration index, greater than zero.
        xp : numpy.ndarray of shape (N, d)
            Ancestor particles selected for propagation.

        Returns
        -------
        x : numpy.ndarray of shape (N, d)
            New particles at the target diffusion level.

        Notes
        -----
        The guided transition is defined as

            M_k(x | xp) = p(x | xp) * g_child(x) / C(xp),

        where p is the backward diffusion transition,
        g_child is the guiding potential and C is the
        normalization constant.

        Missing coordinates are sampled directly from the
        ordinary backward diffusion transition.

        Observed coordinates are sampled from the normalized
        product of two Gaussian distributions:

            1. Backward diffusion transition:
               mean = mean_obs
               variance = var_p

            2. Guiding potential:
               mean = sqrt(alpha) * y
               variance = var_g = 1 - alpha

        The resulting guided Gaussian has parameters

            guided_var = var_p * var_g / (var_p + var_g)

            guided_mean = (
                var_g * mean_obs
                + var_p * sqrt(alpha) * y
            ) / (var_p + var_g).

        At the final diffusion level, observed coordinates
        are set exactly to y, satisfying the noiseless
        observation constraint.

        Missing coordinates are sampled using the final
        transition provided by the diffusion adapter.

        See equation (2.3) of the MCGdiff paper for the
        instrumental guided transition.
        """

        # 1. Get backward diffusion parameters
        _, child_t, mean, std = self._step_info(k, xp)

        # 2. Sample from the ordinary backward transition
        x = np.random.normal(loc=mean, scale=std)

        # 3. Final step: observed pixels are fixed exactly to y
        if child_t == 0:
            x[:, self.obs_idx] = self.y
            return x

        # 4. Gaussian guidance on observed coordinates
        alpha = self.alpha[child_t]

        var_p = np.broadcast_to(std**2, mean.shape)[:, self.obs_idx]
        var_g = 1 - alpha

        # Product of the two Gaussian distributions
        guided_var = (var_p * var_g) / (var_p + var_g)

        guided_mean = (
            var_g * mean[:, self.obs_idx]
            + var_p * np.sqrt(alpha) * self.y
        ) / (var_p + var_g)

        # 5. Replace observed coordinates with guided samples
        x[:, self.obs_idx] = np.random.normal(
            loc=guided_mean,
            scale=np.sqrt(guided_var)
        )

        return x