"""E7 - atlas scale: every treated condition of Tahoe-100M (50 cell lines, ~56k OT problems).

For each line, one plate-stratified pooled DMSO sample (n = 512) is the shared source; every
condition (<= 256 stored cells) is a target with mass rho. All problems of a line are solved in
padded batches by the batched semi-relaxed AA-TI-Sinkhorn (eps = 0.05, tau_a = 1; --solver ti for
batched TI-Sinkhorn). Per condition we
store iterations, OT effect size <C,P>/rho, survival heterogeneity CV(s), and the Spearman
correlation of s with the cell-cycle score of the control cells.
Throughput on a random subset: batched AA-TI / TI (GPU, fp32 and fp64), sequential AA-TI, TI and
UOT Sinkhorn (GPU), and POT's unbalanced solver (CPU).
Output: results/e7_atlas.parquet, results/e7_throughput.json
"""
import argparse
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common import DEV, I, O, RESULTS, save_json
from otsolvers import batched as BT

EPS, TAU, N_CTRL, BATCH = 0.05, (1.0, math.inf), 512, 512


def cycle_score(rows):
    """Cell-cycle score max(G2M, S) of Tahoe cells by store row (released cache annotations)."""
    cc = I.cellcycle(rows)
    return np.maximum(cc.g2m_score.to_numpy(), cc.s_score.to_numpy())


def run_line(line, dtype=torch.float32, solver="aa"):
    X, xrows = I.control_cells("tahoe", line, n=N_CTRL, seed=0, return_rows=True)
    cx = cycle_score(xrows)
    cond = I.tahoe_conditions(line)
    cond = cond[cond.n_cells >= 20].reset_index(drop=True)
    Ys = [I.cells_of("tahoe", line, gids, n=256) for gids in cond.group_ids]
    out = []
    t_total, it_total = 0.0, 0
    for s in range(0, len(cond), BATCH):
        sl = slice(s, s + BATCH)
        Xb, Yb, la, lb = BT.pad_batch([X] * len(Ys[sl]), Ys[sl], wb=cond.rho.values[sl], dtype=dtype, dev=DEV)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        C = BT.cost(Xb, Yb)
        if solver == "aa":
            f, g, iters, err, _ = BT.aa_sinkhorn_batched(C, la, lb, EPS, tau=TAU, tol=1e-5, max_iter=3000)
        else:
            f, g, iters, err = BT.sinkhorn_batched(C, la, lb, EPS, tau=TAU, tol=1e-5, max_iter=3000)
        P = BT.plan_batched(C, f, g, la, lb, EPS)
        surv = (P.sum(2) / la.exp())
        cost = (C * P).sum((1, 2)) / P.sum((1, 2))
        torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        surv = surv.cpu().numpy()
        for k in range(surv.shape[0]):
            sk = surv[k]
            out.append({"iters": int(iters[k]), "err": float(err[k]), "cost": float(cost[k]),
                        "s_cv": float(sk.std() / sk.mean()), "spearman_cycle": float(spearmanr(sk, cx).statistic)})
        del C, P, Xb, Yb
    df = pd.concat([cond.drop(columns=["group_ids"]), pd.DataFrame(out)], axis=1)
    df["line"] = line
    return df, t_total


def pot_baseline(X, Ys, rhos, k=16):
    """POT's stabilised semi-relaxed Sinkhorn on the CPU (run with OMP_NUM_THREADS=1), at its default
    threshold (1e-5) and at 1e-8. Accuracy: max relative error of the survival scores against AA-TI
    solved to 1e-10. POT's stopping rule (relative change of the scalings) is fooled by the slow
    translation mode, so at 1e-5 it stops long before the survival scores are correct."""
    import ot
    out = {}
    refs = []
    for Y, rho in zip(Ys[:k], rhos[:k]):
        b = np.full(len(Y), rho / len(Y))
        p = O.Problem.from_points(X, Y, normalize=None, b=b, dev=torch.device("cpu"))
        refs.append(O.aa_uot(p, EPS, TAU, tol=1e-10).extra["survival"].numpy())
    for thr, key in ((1e-5, "pot_default"), (1e-8, "pot")):
        ts, errs = [], []
        for Y, rho, s_ref in zip(Ys[:k], rhos[:k], refs):
            a = np.full(len(X), 1 / len(X)); b = np.full(len(Y), rho / len(Y))
            M = ot.dist(X.astype(np.float64), Y.astype(np.float64))
            t0 = time.perf_counter()
            P = ot.unbalanced.sinkhorn_unbalanced(a, b, M, EPS, (1.0, np.inf), method="sinkhorn_stabilized",
                                                  stopThr=thr, numItermax=100_000)
            ts.append(time.perf_counter() - t0)
            errs.append(float(np.abs(P.sum(1) / a - s_ref).max() / s_ref.mean()))
        out.update({f"{key}_median": float(np.median(ts)), f"{key}_mean": float(np.mean(ts)),
                    f"{key}_max_err": max(errs), f"{key}_n_bad": int(sum(e > 1e-2 for e in errs)), f"{key}_k": k})
    print(out, flush=True)
    return out


def throughput(line="CVCL_0023", k=64):
    import ot
    X = I.control_cells("tahoe", line, n=N_CTRL, seed=0)
    cond = I.tahoe_conditions(line).sample(k, random_state=0)
    Ys = [I.cells_of("tahoe", line, gids, n=256) for gids in cond.group_ids]
    res = {"k": k}
    # batched GPU (float32 and float64)
    solvers = (("batched", BT.sinkhorn_batched), ("batched_aa", BT.aa_sinkhorn_batched))
    for dt, sfx in ((torch.float32, "_f32"), (torch.float64, "_f64")):
        Xb, Yb, la, lb = BT.pad_batch([X] * k, Ys, wb=cond.rho.values, dtype=dt, dev=DEV)
        for name, fn in solvers:
            fn(BT.cost(Xb, Yb), la, lb, EPS, tau=TAU, tol=1e-5, max_iter=10)   # warm-up
            ts = []
            for _ in range(5):                                                # median of 5 repeats
                torch.cuda.synchronize(); t0 = time.perf_counter()
                out = fn(BT.cost(Xb, Yb), la, lb, EPS, tau=TAU, tol=1e-5, max_iter=3000)
                torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) / k)
            res[name + sfx] = float(np.median(ts))
            res[name + sfx + "_median_iters"] = float(out[2].float().median())
    # sequential GPU solvers
    for name, fn in (("seq_aa_ti", O.aa_uot), ("seq_ti", O.ti_sinkhorn), ("seq_plain", O.uot_sinkhorn)):
        t0 = time.perf_counter()
        for Y, rho in zip(Ys, cond.rho.values):
            p = O.Problem.from_points(X, Y, normalize=None, b=np.full(len(Y), rho / len(Y)), dev=DEV)
            with O.time_limit(30):
                fn(p, EPS, TAU, tol=1e-5, max_iter=100_000)
        res[name] = (time.perf_counter() - t0) / k
    res.update(pot_baseline(X, Ys, cond.rho.values))
    print(res)
    save_json(res, "e7_throughput.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", nargs="*")
    ap.add_argument("--skip_throughput", action="store_true")
    ap.add_argument("--solver", choices=["aa", "ti"], default="aa")
    ap.add_argument("--pot_only", action="store_true", help="only (re)measure the POT baseline")
    a = ap.parse_args()
    if a.pot_only:
        import json
        line = "CVCL_0023"
        X = I.control_cells("tahoe", line, n=N_CTRL, seed=0)
        cond = I.tahoe_conditions(line).sample(64, random_state=0)
        Ys = [I.cells_of("tahoe", line, gids, n=256) for gids in cond.group_ids]
        res = json.load(open(RESULTS / "e7_throughput.json"))
        res.pop("pot_cpu", None)
        res.update(pot_baseline(X, Ys, cond.rho.values))
        save_json(res, "e7_throughput.json")
        return
    if not a.skip_throughput:
        throughput()
    lines = a.lines or sorted(p.name.split(".")[0] for p in (I.CACHE / "tahoe").glob("*.npz"))
    dfs, times = [], {}
    for line in lines:
        df, t = run_line(line, solver=a.solver)
        dfs.append(df)
        times[line] = t
        print(line, len(df), f"{t:.1f}s", f"median iters {df.iters.median():.0f}", flush=True)
        pd.concat(dfs).to_parquet(RESULTS / "e7_atlas.parquet")
    save_json({"solver": a.solver, "solve_time_per_line": times, "n_problems": int(sum(len(d) for d in dfs)),
               "total_time": float(sum(times.values()))}, "e7_timing.json")


if __name__ == "__main__":
    main()
