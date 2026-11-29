"""Export the compact JSON (and figure PNGs) the web demo in docs/ reads from docs/assets/."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, OUT = ROOT / "results", ROOT / "figures", ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
from make_figures import CLASSES, drug_table  # noqa: E402

load = lambda name: json.loads((RES / name).read_text())


def r(x, nd=3):
    """Round floats (recursively) so the JSON stays small."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


# 1. Fig. 1 data: three models on A549 (Tahoe-100M), seven drugs
vis = load("e9_visuals.json")
drugs = {}
for d, v in vis["drugs"].items():
    e = {"rho": v["rho"], "xy": v["xy"], "spearman": v["spearman_cycle"]}
    for k in ("vc", "sym", "bal"):
        if k + "_out" in v:
            e[k] = {"out": v[k + "_out"], "in": v[k + "_in"], "mass": v[k + "_mass"], "bary": v[k + "_bary"]}
    drugs[d] = e
dump("concept.json", r({"control": {"xy": vis["control"]["xy"], "phase": vis["control"]["phase"],
                                    "cycle": vis["control"]["cycle"]}, "drugs": drugs}))

# 2. mass vs viability over all top-dose conditions (Prop. 1)
m = pd.DataFrame(load("e6_mass.json"))
dump("mass.json", {k: r(m[m["mode"] == k][["rho", "mass"]].to_numpy().tolist()) for k in ("symmetric", "semi")})

# 3. sweeps vs tau (semi = VC-UOT, eps = 0.01), Prop. 2 prediction, speed-ups of AA-TI over each baseline
sw = pd.DataFrame(load("e6_sweep.json"))
d = sw[(sw["mode"] == "semi") & (sw.eps == 0.01)]
curves = {}
for s, g in d.groupby("solver"):
    g = g.groupby("tau")
    curves[s] = {"tau": list(g.iters.median().index), "med": list(g.iters.median()), "lo": list(g.iters.quantile(0.1)),
                 "hi": list(g.iters.quantile(0.9)), "conv": list(g.converged.mean())}
p = sw[sw.solver == "Sinkhorn"]
pv = sw.pivot_table(index=["instance", "eps", "tau", "mode"], columns="solver", values="iters")
cv = sw.pivot_table(index=["instance", "eps", "tau", "mode"], columns="solver", values="converged")
speed = {s: {"v": r((pv[s] / pv["AA-TI-Sinkhorn"]).tolist(), 2), "lower": (cv[s] < 0.5).tolist()}
         for s in pv.columns if s != "AA-TI-Sinkhorn"}
dump("sweeps.json", r({"curves": curves, "pred": p[["pred_iters", "iters", "mode"]].to_numpy().tolist(), "speedup": speed,
                       "traces": vis["traces"]}, 4))

# 4. atlas: control cells of the 50 lines, timing of the batched solvers
bio = load("e9_bio.json")
at = bio["atlas"]
idx = np.random.default_rng(0).permutation(len(at["xy"]))[:9000]
lines = sorted(at["organ"])
li = {l: i for i, l in enumerate(lines)}
th = load("e7_throughput.json")
tm = load("e7_timing.json")
dump("atlas.json", r({"xy": [at["xy"][i] for i in idx], "line": [li[at["line"][i]] for i in idx],
                      "lines": [[at["name"][l], at["organ"][l]] for l in lines],
                      "timing": {"POT (CPU)": th["pot_median"], "UOT Sinkhorn": th["seq_plain"],
                                 "TI-Sinkhorn": th["seq_ti"], "AA-TI": th["seq_aa_ti"],
                                 "TI-Sinkhorn, batched": th["batched_f32"], "AA-TI, batched": th["batched_aa_f32"]},
                      "n_problems": tm["n_problems"], "total_time": tm["total_time"]}, 5))

# 5. dose response on A549 (survival scores at three doses) and the 379-drug map
dose = load("e10_dose.json")
dump("dose.json", r({"control": dose["control_xy"], "cycle": dose["cycle"],
                     "drugs": {k: [{"dose": e["dose"], "rho": e["rho"], "xy": e["xy"], "s": e["s"], "bary": e["bary"],
                                    "rs": e["spearman_cycle"]} for e in v] for k, v in dose["drugs"].items()}}))
_, g = drug_table(pd.read_parquet(RES / "e7_atlas.parquet"))
dump("drugmap.json", {"classes": list(CLASSES),
                      "drugs": [[n, r(row.rs), r(row.eff), row.cls if isinstance(row.cls, str) else None,
                                 row.get("moa") if isinstance(row.get("moa"), str) else None]
                                for n, row in g.iterrows() if np.isfinite(row.rs)]})

for png in FIG.glob("fig_*.png"):
    shutil.copy(png, OUT / png.name)
print({p.name: f"{p.stat().st_size / 1024:.0f} KB" for p in sorted(OUT.iterdir())})
