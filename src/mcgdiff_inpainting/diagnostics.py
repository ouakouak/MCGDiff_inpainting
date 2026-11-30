"""
Diagnostics for Sequential Monte Carlo (SMC) runs.

Monitor particle weight concentration, effective sample sizes,
resampling events and genealogical degeneracy during MCGdiff.
"""

import numpy as np
import pandas as pd


class SMCDiagnostics:
    """
    Collect particle filter diagnostics at each SMC iteration.

    Track standard and auxiliary weights, effective sample sizes,
    resampling events and particle genealogy throughout the diffusion
    process.

    Parameters
    ----------
    N : int
        Number of particles.

    Attributes
    ----------
    N : int
        Number of particles.
    records : list of dict
        Diagnostics collected at each SMC iteration.
    lineages : ndarray of shape (N,)
        Index of the initial ancestor of each current particle.
    """

    def __init__(self, N):
        """
        Initialize the diagnostic collector.

        Parameters
        ----------
        N : int
            Number of particles in the SMC algorithm.

        Notes
        -----
        Each particle initially belongs to a distinct lineage.
        """
        self.N = N
        self.records = []
        self.lineages = np.arange(N)

    def update(self, smc, k, diffusion_t):
        """
        Collect diagnostics after one SMC iteration.

        Parameters
        ----------
        smc : particles.SMC
            Current SMC object containing particle weights,
            auxiliary weights and ancestor indices.
        k : int
            SMC iteration index, starting at zero.
        diffusion_t : int
            Corresponding diffusion timestep.

        Returns
        -------
        None

        Notes
        -----
        Standard and auxiliary ESS values are directly retrieved
        from the particles library.

        Auxiliary diagnostics are undefined at initialization
        (k = 0) and are therefore stored as NaN.

        Genealogical diversity is measured by the proportion of
        distinct initial ancestors still represented in the
        current particle population.

        This method must be called sequentially after each SMC
        iteration to correctly track particle genealogy.
        """

        # 1. Standard weights and ESS
        weights = smc.W
        ess = smc.wgts.ESS
        max_weight = np.max(weights)

        # 2. Auxiliary weights and ESS
        if k == 0:
            aux_ess = np.nan
            max_aux_weight = np.nan

        else:
            aux_weights = smc.aux.W
            aux_ess = smc.aux.ESS
            max_aux_weight = np.max(aux_weights)

        # 3. Resampling and genealogy
        if k == 0:
            resampled = False
            n_unique_parents = self.N

        else:
            resampled = bool(smc.rs_flag)

            if resampled:
                ancestors = np.asarray(smc.A)
            else:
                ancestors = np.arange(self.N)

            n_unique_parents = len(np.unique(ancestors))

            self.lineages = self.lineages[ancestors]

        n_unique_lineages = len(np.unique(self.lineages))

        # 4. Store diagnostics
        self.records.append({
            "step": k,
            "diffusion_t": diffusion_t,

            "ess": ess,
            "ess_normalized": ess / self.N,

            "aux_ess": aux_ess,
            "aux_ess_normalized": aux_ess / self.N,

            "max_weight": max_weight,
            "max_aux_weight": max_aux_weight,

            "resampled": resampled,

            "unique_parents": n_unique_parents,
            "unique_lineages": n_unique_lineages,

            "genealogical_diversity":
                n_unique_lineages / self.N,
        })

    def to_dataframe(self):
        """
        Convert the collected diagnostics into a pandas DataFrame.

        Returns
        -------
        pandas.DataFrame
            Diagnostic history with one row per SMC iteration
            and one column per diagnostic metric.
        """
        return pd.DataFrame(self.records)