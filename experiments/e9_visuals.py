"""E9 - data for the concept, mechanism and case figures.

(a) concept: Tahoe-100M A549 DMSO cells vs pralsetinib 5 uM (rho = 0.41), solved as balanced OT,
    symmetric KL-UOT and VC-UOT; per cell the outgoing / incoming mass ratios and barycentric targets.
(b) cases: survival maps (VC-UOT) of drugs with different mechanisms on one shared UMAP, with the
    control cells' cell-cycle phase and score.
(c) mechanism: dual iterates of UOT Sinkhorn, TI-Sinkhorn and AA-TI on one VC-UOT problem, split into
    the translation component <a, f_k - f*> and the remaining shape component.
Output: results/e9_visuals.json
"""
import math
import sys

import numpy as np
import torch

from common import DEV, I, O, save_json, sciplex_instance
from otsolvers.unbalanced import uot_map

LINE, EPS, TAU, N_CTRL, N_TRT = "CVCL_0023", 0.05, 1.0, 600, 200
CONCEPT = "Pralsetinib"
CASES = ["palbociclib", "Trametinib", "Rapamycin", "Panobinostat", "Homoharringtonine", "Aspirin"]


def ratios(prob, f, g, a, b):
    P = O.plan(prob.C, f, g, a, b, EPS)
    return P, (P.sum(1) / a).cpu().numpy(), (P.sum(0) / b).cpu().numpy()


def bary(P, ey):
    P = P.cpu().numpy()
    return (P @ ey) / np.maximum(P.sum(1, keepdims=True), 1e-300)


def cells_and_umap():
    sys.path.insert(0, "/filesdir/AI4Science/VirtCell/data/build")
    from vcdata.api import PerturbData
    obs = PerturbData("tahoe").obs
    X, xrows = I.control_cells("tahoe", LINE, n=N_CTRL, seed=0, return_rows=True)
    cond = I.tahoe_conditions(LINE)
    top = cond[cond.dose == cond.dose.max()].set_index("drug")
    drugs = [CONCEPT] + CASES
    Ys = [I.cells_of("tahoe", LINE, top.loc[d, "group_ids"], n=N_TRT, seed=1) for d in drugs]
    import umap
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(np.concatenate([X] + Ys))
    emb = (emb - emb.mean(0)) / emb.std(0)
    cyc = np.maximum(obs.g2m_score.to_numpy()[xrows], obs.s_score.to_numpy()[xrows])
    return X, Ys, drugs, top, emb, obs.phase.to_numpy()[xrows], cyc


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
        rows.append(split(Tf))
        if err < 1e-13:
            break
        if err > prev_err and prev_T is not None:
            Fs, Rs, f, prev_err = [], [], prev_T, math.inf
            continue
        prev_err, prev_T = err, Tf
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


def main():
    out = concept_and_cases(*cells_and_umap())
    out["traces"] = traces()
    save_json(out, "e9_visuals.json")


if __name__ == "__main__":
    main()
