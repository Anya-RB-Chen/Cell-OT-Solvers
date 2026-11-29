"""Export the per-cell annotations the experiments need (cell-cycle scores and phase) for every
cached Tahoe-100M cell, so that the released cache is self-contained (no vcdata store needed).

Writes data/cache/tahoe/cellcycle.parquet with columns store_row, g2m_score, s_score, phase.
Usage:  python data/export_obs.py        (needs the VirtCell vcdata store, see build_embeddings.py)
"""
import os
import sys

import numpy as np
import pandas as pd

import instances as I

VCDATA = os.environ.get("VCDATA", "/filesdir/AI4Science/VirtCell/data/build")


def main():
    sys.path.insert(0, VCDATA)
    from vcdata.api import PerturbData
    obs = PerturbData("tahoe").obs
    g2m, sph, ph = obs.g2m_score.to_numpy(), obs.s_score.to_numpy(), obs.phase.astype(str).to_numpy()
    rows = []
    for f in sorted((I.CACHE / "tahoe").glob("*.npz")):
        rows.append(I.load_line("tahoe", f.stem)[3]["store_row"])
        I.load_line.cache_clear()
    r = np.unique(np.concatenate(rows))
    df = pd.DataFrame({"store_row": r, "g2m_score": g2m[r].astype(np.float32),
                       "s_score": sph[r].astype(np.float32), "phase": pd.Categorical(ph[r])})
    df.to_parquet(I.CACHE / "tahoe" / "cellcycle.parquet", index=False)
    print(len(df), "cells ->", I.CACHE / "tahoe" / "cellcycle.parquet")


if __name__ == "__main__":
    main()
