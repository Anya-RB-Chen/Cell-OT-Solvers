"""E10 - dose response of the VC-UOT survival scores and transport field (data for the dose row of the case figure).

Tahoe-100M A549: the 600 DMSO controls of e9 against each drug at 0.05, 0.5 and 5 uM. The UMAP of e9 is refitted
on exactly the same cells (same seed), and the treated cells of every dose are placed on it with UMAP.transform,
so all maps share the coordinates of Fig. 1 and the case figure.
Per drug and dose: viability rho, VC-UOT survival s_i of every control cell, barycentric target of every control
cell on the map, Spearman(survival, cell-cycle score).
Output: results/e10_dose.json
"""
import math

import numpy as np

from common import DEV, I, O, save_json
from e9_visuals import CASES, CONCEPT, EPS, LINE, N_CTRL, N_TRT, TAU, bary, cells_and_umap, ratios

DRUGS = ["palbociclib", "Panobinostat", "Dinaciclib", "Rapamycin", "Homoharringtonine", "Trametinib"]


def main():
    import json
    import umap
    from scipy.stats import spearmanr
    from common import RESULTS
    X, Ys, drugs, top, emb, phase, cyc = cells_and_umap()
    # refit the same reducer to be able to transform new cells (same data and seed as e9)
    Z = np.concatenate([X] + Ys)
    red = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit(Z)
    raw = red.embedding_
    mu, sd = raw.mean(0), raw.std(0)
    e9 = np.array(json.loads((RESULTS / "e9_visuals.json").read_text())["control"]["xy"])
    dev_ = np.abs((raw[:N_CTRL] - mu) / sd - e9).max()
    print("max deviation from e9 control coordinates:", round(float(dev_), 3), flush=True)
    cond = I.tahoe_conditions(LINE)
    out = {"control_xy": np.round((raw[:N_CTRL] - mu) / sd, 3).tolist(), "cycle": np.round(cyc, 4).tolist(),
           "drugs": {}}
    for d in DRUGS:
        rows = cond[cond.drug == d].sort_values("dose")
        recs = []
        for _, c in rows.iterrows():
            Y = I.cells_of("tahoe", LINE, c.group_ids, n=N_TRT, seed=1)
            ey = (red.transform(Y) - mu) / sd
            rho = float(c.rho)
            prob = O.Problem.from_points(X, Y, normalize=None, b=np.full(len(Y), rho / len(Y)), dev=DEV)
            vc = O.aa_uot(prob, EPS, (TAU, math.inf), tol=1e-9)
            P, s, r = ratios(prob, vc.f, vc.g, prob.a, prob.b)
            recs.append({"dose": float(c.dose), "rho": rho, "xy": np.round(ey, 3).tolist(),
                         "s": np.round(s, 4).tolist(), "bary": np.round(bary(P, ey), 3).tolist(),
                         "mass": float(P.sum()), "spearman_cycle": float(spearmanr(s, cyc).statistic)})
            print(d, c.dose, f"rho={rho:.2f} mass={recs[-1]['mass']:.3f} r_s={recs[-1]['spearman_cycle']:+.2f}", flush=True)
        out["drugs"][d] = recs
    save_json(out, "e10_dose.json")


if __name__ == "__main__":
    main()
