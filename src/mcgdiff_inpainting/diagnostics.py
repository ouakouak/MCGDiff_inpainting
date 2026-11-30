import numpy as np
import pandas as pd


class SMCDiagnostics:

    def __init__(self, N):
        self.N = N
        self.records = []
        self.lineages = np.arange(N)

    def update(self, smc, k, diffusion_t):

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
        """Return diagnostics as a pandas DataFrame."""
        return pd.DataFrame(self.records)