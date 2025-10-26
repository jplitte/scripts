import numpy as np
import pandas as pd
import scipy.sparse as sp


class SpeciesAnnotator:
    def __init__(self, human_prefix="ENSG", pig_prefix="ENSSSCG"):
        self.human_prefix = human_prefix
        self.pig_prefix = pig_prefix

    def masks_from_varnames(self, adata):
        v = adata.var_names.astype(str).to_numpy()
        vu = np.char.upper(v)
        human = np.char.startswith(vu, self.human_prefix.upper())
        pig = np.char.startswith(vu, self.pig_prefix.upper())
        return human, pig
