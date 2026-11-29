"""E9 - data for the concept, mechanism and case figures.

(a) concept: Tahoe-100M A549 DMSO cells vs dinaciclib 5 uM (rho = 0.11), solved as balanced OT,
    symmetric KL-UOT and VC-UOT; per cell the outgoing / incoming mass ratios and barycentric targets.
(b) cases: survival maps (VC-UOT) of drugs with different mechanisms on one shared UMAP, with the
    control cells' cell-cycle phase and score.
(c) mechanism: dual iterates of UOT Sinkhorn, TI-Sinkhorn and AA-TI on one VC-UOT problem, split into
    the translation component <a, f_k - f*> and the remaining shape component.
(d) bio: Spearman correlation of every expressed gene with the VC-UOT survival of the A549 controls
    (per drug), and a shared UMAP of control cells from all 50 Tahoe-100M lines.
Output: results/e9_visuals.json, results/e9_bio.json (python e9_visuals.py bio)
"""
import json
import math
import sys

import numpy as np
import scipy.sparse as sp
import torch

from common import DEV, I, O, RESULTS, save_json, sciplex_instance
from otsolvers.unbalanced import uot_map

LINE, EPS, TAU, N_CTRL, N_TRT = "CVCL_0023", 0.05, 1.0, 600, 200
CONCEPT = "Dinaciclib"
CASES = ["palbociclib", "Trametinib", "Rapamycin", "Panobinostat", "Homoharringtonine", "Aspirin"]


def ratios(prob, f, g, a, b):
    P = O.plan(prob.C, f, g, a, b, EPS)
    return P, (P.sum(1) / a).cpu().numpy(), (P.sum(0) / b).cpu().numpy()


def bary(P, ey):
    P = P.cpu().numpy()
    return (P @ ey) / np.maximum(P.sum(1, keepdims=True), 1e-300)


def cells_and_umap():
    X, xrows = I.control_cells("tahoe", LINE, n=N_CTRL, seed=0, return_rows=True)
    cc = I.cellcycle(xrows)                           # released cache annotations
    cond = I.tahoe_conditions(LINE)
    top = cond[cond.dose == cond.dose.max()].set_index("drug")
    drugs = [CONCEPT] + CASES
    Ys = [I.cells_of("tahoe", LINE, top.loc[d, "group_ids"], n=N_TRT, seed=1) for d in drugs]
    import umap
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(np.concatenate([X] + Ys))
    emb = (emb - emb.mean(0)) / emb.std(0)
    cyc = np.maximum(cc.g2m_score.to_numpy(), cc.s_score.to_numpy())
    return X, Ys, drugs, top, emb, cc.phase.to_numpy(), cyc


def concept_and_cases(X, Ys, drugs, top, emb, phase, cyc):
    from scipy.stats import spearmanr
    out = {"control": {"xy": np.round(emb[:N_CTRL], 3).tolist(), "phase": phase.tolist(),
                       "cycle": np.round(cyc, 4).tolist()}, "drugs": {}}
    off = N_CTRL
    for d, Y in zip(drugs, Ys):
        ey = emb[off:off + len(Y)]
        off += len(Y)
        rho = float(top.loc[d, "rho"])
        prob = O.Problem.from_points(X, Y, normalize=None, b=np.full(len(Y), rho / len(Y)), dev=DEV)
        a, b = prob.a, prob.b
        vc = O.aa_uot(prob, EPS, (TAU, math.inf), tol=1e-9)
        P, s, r = ratios(prob, vc.f, vc.g, a, b)
        rec = {"rho": rho, "xy": np.round(ey, 3).tolist(), "vc_out": np.round(s, 4).tolist(),
               "vc_in": np.round(r, 4).tolist(), "vc_mass": float(P.sum()), "vc_bary": np.round(bary(P, ey), 3).tolist(),
               "spearman_cycle": float(spearmanr(s, cyc).statistic)}
        sym = O.aa_uot(prob, EPS, TAU, tol=1e-9)
        Ps, ss, rs = ratios(prob, sym.f, sym.g, a, b)
        rec.update({"sym_mass": float(Ps.sum()), "sym_in_range": [float(rs.min()), float(rs.max())]})
        if d == CONCEPT:
            bn = b / b.sum()
            bal = O.sinkhorn(O.Problem(prob.C, a, bn), EPS, tol=1e-9)
            Pb, sb, rb = ratios(prob, bal.f, bal.g, a, bn)
            rec.update({"bal_out": np.round(sb, 4).tolist(), "bal_in": np.round(rb * float(bn[0] / b[0]), 4).tolist(),
                        "bal_mass": float(Pb.sum()), "bal_bary": np.round(bary(Pb, ey), 3).tolist(),
                        "sym_out": np.round(ss, 4).tolist(), "sym_in": np.round(rs, 4).tolist(),
                        "sym_mass": float(Ps.sum()), "sym_bary": np.round(bary(Ps, ey), 3).tolist()})
        out["drugs"][d] = rec
        print(d, f"rho={rho:.2f} mass={rec['vc_mass']:.3f} sym={rec['sym_mass']:.3f} spearman={rec['spearman_cycle']:+.3f}", flush=True)
    return out


def traces(tau=10.0, n_iter=400):
    """Translation / shape split of f_k - f* for the three UOT solvers on one VC-UOT problem."""
    prob, path = sciplex_instance()
    rho = path["rho"][3]
    prob = O.Problem(prob.C, prob.a, prob.b / prob.b.sum() * rho)
    C, a, b = prob.C, prob.a, prob.b
    taus = (tau, math.inf)
    fstar = O.aa_uot(prob, EPS, taus, tol=1e-13, max_iter=100_000).f

    def split(f):
        e = f - fstar
        t = float(a @ e)
        return abs(t), float((e - t).abs().max())

    out = {"tau": tau, "eps": EPS, "lam": tau / (tau + EPS)}
    for name, translate in (("Sinkhorn", False), ("TI-Sinkhorn", True)):
        T = uot_map(C, a, b, EPS, taus, translate)
        f, rows = torch.zeros_like(a), []
        for _ in range(n_iter):
            f, _g = T(f)
            rows.append(split(f))
        out[name] = rows
    # AA-TI with the same safeguard as otsolvers.aa_uot, recording the accepted iterate
    T = uot_map(C, a, b, EPS, taus, True)
    f, rows, Fs, Rs, prev_err, prev_T = torch.zeros_like(a), [], [], [], math.inf, None
    for _ in range(n_iter):
        Tf, _g = T(f)
        err = float((Tf - f).abs().max())
        res = float((Tf - f).max() - (Tf - f).min())       # osc residual of the VC-UOT safeguard
        rows.append(split(Tf))
        if err < 1e-13:
            break
        if res > (1 - 1e-3) * prev_err and prev_T is not None:
            Fs, Rs, f, prev_err = [], [], prev_T, math.inf
            continue
        prev_err, prev_T = res, Tf
        Fs.append(Tf); Rs.append(Tf - f)
        if len(Rs) > 6:
            Fs.pop(0); Rs.pop(0)
        if len(Rs) == 1:
            f = Tf
            continue
        dR = torch.stack([Rs[k + 1] - Rs[k] for k in range(len(Rs) - 1)], 1)
        dF = torch.stack([Fs[k + 1] - Fs[k] for k in range(len(Fs) - 1)], 1)
        A = dR.T @ dR
        A += 1e-10 * torch.trace(A) * torch.eye(A.shape[0], dtype=A.dtype, device=A.device) + 1e-300
        f = Tf - dF @ torch.linalg.solve(A, dR.T @ Rs[-1])
    out["AA-TI-Sinkhorn"] = rows
    print("traces:", {k: len(v) for k, v in out.items() if isinstance(v, list)}, flush=True)
    return out


def log1p_cells(pdata, rows):
    X = pdata.store.rows(rows).astype(np.float32).tocsr()
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def gene_survival(pdata, e9, min_frac=0.1, keep=400):
    """Spearman(gene expression, survival s_i) over the A549 controls, for each drug in e9."""
    from scipy.stats import rankdata
    _, xrows = I.control_cells("tahoe", LINE, n=N_CTRL, seed=0, return_rows=True)
    X = log1p_cells(pdata, xrows)
    det = np.asarray((X > 0).mean(0)).ravel()
    cols = np.flatnonzero(det >= min_frac)
    R = np.apply_along_axis(rankdata, 0, X[:, cols].toarray())
    R = (R - R.mean(0)) / R.std(0)
    out = {}
    for d, rec in e9["drugs"].items():
        s = rankdata(rec["vc_out"])
        s = (s - s.mean()) / s.std()
        out[d] = R.T @ s / len(s)
    M = np.stack(list(out.values()), 1)
    top = np.argsort(-np.abs(M).max(1))[:keep]
    sym = pdata.genes.symbol.to_numpy()[cols[top]]
    return {"genes": sym.tolist(), "drugs": list(out), "r": np.round(M[top], 4).tolist(),
            "detected": np.round(det[cols[top]], 3).tolist()}


def atlas_umap(pdata, at_lines, per=300, n_hvg=2000):
    """Control cells of every Tahoe line on one UMAP (log1p, top-variance genes, PCA-50)."""
    from sklearn.decomposition import PCA
    import umap
    rows, line = [], []
    for ln in at_lines:
        _, r = I.control_cells("tahoe", ln, n=per, seed=0, return_rows=True)
        rows.append(r); line += [ln] * len(r)
    rows = np.concatenate(rows)
    X = log1p_cells(pdata, rows)
    mu = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mu ** 2
    hv = np.argsort(-var)[:n_hvg]
    Z = PCA(50, random_state=0).fit_transform(X[:, hv].toarray() - mu[hv])
    emb = umap.UMAP(n_neighbors=30, min_dist=0.4, random_state=0).fit_transform(Z)
    emb = (emb - emb.mean(0)) / emb.std(0)
    g = pdata.groups
    meta = g[g.cell_line.isin(at_lines)].drop_duplicates("cell_line").set_index("cell_line")
    return {"xy": np.round(emb, 3).tolist(), "line": line,
            "organ": {ln: meta.at[ln, "organ"] for ln in at_lines}, "name": {ln: meta.at[ln, "cell_name"] for ln in at_lines}}


def bio():
    import json
    import pandas as pd
    sys.path.insert(0, "/filesdir/AI4Science/VirtCell/data/build")
    from vcdata.api import PerturbData
    pdata = PerturbData("tahoe")
    e9 = json.loads((RESULTS / "e9_visuals.json").read_text())
    out = {"genes": gene_survival(pdata, e9)}
    print("genes:", out["genes"]["genes"][:20], flush=True)
    lines = sorted(pd.read_parquet(RESULTS / "e7_atlas.parquet").line.unique())
    out["atlas"] = atlas_umap(pdata, lines)
    save_json(out, "e9_bio.json")


def main():
    out = concept_and_cases(*cells_and_umap())
    out["traces"] = traces()
    save_json(out, "e9_visuals.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["bio"]:
        bio()
    elif sys.argv[1:] == ["traces"]:                      # recompute only the Fig. 3b traces
        out = json.load(open(RESULTS / "e9_visuals.json"))
        out["traces"] = traces()
        save_json(out, "e9_visuals.json")
    else:
        main()
