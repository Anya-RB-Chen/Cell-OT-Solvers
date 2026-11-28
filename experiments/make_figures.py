"""Paper figures from results/*.json. Usage: python make_figures.py [teaser balanced uot atlas ...]
Writes figures/<name>.pdf (+ .png) and copies the PDFs to the paper repo if it exists."""
from __future__ import annotations

import glob
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
PAPER = ROOT.parent / "paper" / "figures"
FIG.mkdir(exist_ok=True)

# ── style: one fixed colour + marker per solver across every figure (colour follows the entity) ──
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SOLVER = {   # name in results -> (label, colour, marker, linestyle)
    "Sinkhorn": ("Sinkhorn", BLUE, "o", "-"),
    "Anderson-Sinkhorn": ("Anderson-Sinkhorn", ORANGE, "s", "-"),
    "ε-scaling": ("ε-scaling", AQUA, "^", "-"),
    "Greenkhorn": ("Greenkhorn", YELLOW, "D", "-"),
    "APDAGD": ("APDAGD", MAGENTA, "v", "-"),
    "L-BFGS (semi-dual)": ("L-BFGS", GREEN, "P", "-"),
    "Sinkhorn-Newton-Sparse": ("Sinkhorn–Newton", VIOLET, "X", "-"),
    "Network simplex (EMD)": ("network simplex", INK2, "h", "--"),
    "Interior point (HiGHS)": ("interior point", MUTED, "p", "--"),
    "Restarted PDHG": ("restarted PDHG", INK, "*", "--"),
}
BAL_ORDER = ["Sinkhorn", "Greenkhorn", "ε-scaling", "Anderson-Sinkhorn", "APDAGD", "L-BFGS (semi-dual)",
             "Sinkhorn-Newton-Sparse"]
LP_ORDER = ["Network simplex (EMD)", "Interior point (HiGHS)", "Restarted PDHG"]
UOT = {
    "Sinkhorn": ("UOT Sinkhorn", BLUE, "o", "-"),
    "TI-Sinkhorn": ("TI-Sinkhorn", AQUA, "^", "-"),
    "AA-Sinkhorn": ("Anderson, no TI (ablation)", ORANGE, "s", "--"),
    "AA-TI-Sinkhorn": ("AA-TI (ours)", RED, "*", "-"),
}
SEQ = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 4, "pdf.fonttype": 42, "savefig.dpi": 300,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
W = 5.5   # NeurIPS text width (in)


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    if PAPER.parent.exists():
        PAPER.mkdir(exist_ok=True)
        shutil.copy(FIG / f"{name}.pdf", PAPER / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", fontsize=7.5)


def style_of(name, table=SOLVER):
    return table.get(name, (name, MUTED, "o", "-"))


def handle(lab, col, mk, ls, ms=4, lw=1.4):
    return Line2D([], [], color=col, marker=mk, ls=ls, ms=ms, lw=lw, label=lab, mec="white", mew=0.4)


def top_legend(fig, handles, ncol, y=1.0, **kw):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=2.0,
               columnspacing=1.3, handletextpad=0.5, borderaxespad=0, **kw)


def note(ax, x, y, s, color=INK2, ha="left", va="center", size=5.8, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=color, **kw)


def clean_drug(d):
    d = re.sub(r"\s*\(.*?\)", "", d).strip()
    return d[:1].upper() + d[1:]


# ── Fig. 1: concept on real cells ───────────────────────────────────────────────────────────
FATE = mpl.colors.LinearSegmentedColormap.from_list("fate", ["#e9e8e4", "#8a8985", INK])   # faded = died
REL = mpl.colors.LinearSegmentedColormap.from_list("rel", [RED, "#f0efec", BLUE])          # depleted / enriched
CLASSES = {   # drug class -> (Tahoe drug names, colour)
    "PI3K / AKT / mTOR": (["Alpelisib", "BAY1125976", "Bimiralisib", "Capivasertib", "Everolimus", "Ipatasertib",
                           "Rapamycin", "Sapanisertib", "Temsirolimus"], BLUE),
    "MEK / RAS / RAF": (["Adagrasib", "Binimetinib", "Cobimetinib", "Dabrafenib", "Encorafenib", "RMC-6236",
                         "Temuterkib", "Trametinib", "Vemurafenib"], BLUE),
    "CDK4/6": (["Abemaciclib", "Ribociclib", "palbociclib"], BLUE),
    "inert (NSAIDs, …)": (["Allantoin", "Aspirin", "Celecoxib", "Citalopram (hydrobromide)", "Meloxicam", "Naproxen"], MUTED),
    "proteasome": (["Bortezomib", "Ixazomib"], ORANGE),
    "HDAC": (["Belinostat", "Panobinostat", "Tucidinostat"], ORANGE),
    "translation": (["Harringtonine", "Homoharringtonine"], ORANGE),
    "cardiac glycoside": (["Digitoxin", "Ouabain (Octahydrate)"], ORANGE),
}


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_concept():
    e9 = load("e9_visuals.json")
    d = e9["drugs"]["Dinaciclib"]
    cx, ty, rho = np.array(e9["control"]["xy"]), np.array(d["xy"]), d["rho"]
    fig = plt.figure(figsize=(W, 2.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.0], wspace=0.24)
    lnorm = mpl.colors.LogNorm(vmin=0.03, vmax=1.0)
    pick = np.random.default_rng(5).choice(len(cx), 24, replace=False)
    lo, hi = d["sym_in_range"]
    msgs = {"bal": ("every cell survives;\ntreated cells inflated "
                    f"{d['bal_in'][0]:.0f}×", INK2, "normal"),
            "sym": (f"moves {d['sym_mass']:.2f} ≠ ρ; treated\ncells inflated {lo:.1f}–{hi:.1f}×", INK2, "normal"),
            "vc": (f"moves exactly ρ = {rho:.2f};\ntreated cells untouched", INK, "bold")}
    for k, (key, L, title) in enumerate((("bal", "a", "Balanced OT"), ("sym", "b", "Symmetric UOT"),
                                          ("vc", "c", "VC-UOT (ours)"))):
        ax = fig.add_subplot(gs[k])
        bare(ax)
        sv, r, bxy = np.array(d[key + "_out"]), np.array(d[key + "_in"]), np.array(d[key + "_bary"])
        ax.scatter(ty[:, 0], ty[:, 1], s=4.5 * np.clip(r, 0.3, 4), color=ORANGE, alpha=0.65, lw=0, zorder=1)
        o = np.argsort(sv)
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=sv[o], cmap=FATE, norm=lnorm, s=4, lw=0, zorder=2)
        for i in pick:
            ax.annotate("", bxy[i], cx[i], zorder=3, arrowprops=dict(
                arrowstyle="-|>", lw=0.6, color=BLUE, alpha=float(np.clip(sv[i], 0.12, 1)), mutation_scale=4.5,
                shrinkA=0, shrinkB=1, connectionstyle="arc3,rad=0.2"))
        panel(ax, L, title)
        m, c, w = msgs[key]
        note(ax, 0.5, -0.02, m, ha="center", va="top", size=5.6, color=c, fontweight=w)
    # encodings: survival colour bar + treated-cell key, under panels a-c
    cax = fig.add_axes([0.16, -0.07, 0.2, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0.03, 0.1, 0.3, 1], labels=["0.03", "0.1", "0.3", "1"])
    cb.ax.tick_params(labelsize=5, length=1.5)
    cb.outline.set_visible(False)
    cb.set_label("control cell: survival $s_i$ (faded = died)", fontsize=5.4, color=INK2, labelpad=1.5)
    hs = [Line2D([], [], ls="none", marker="o", ms=m, color=ORANGE, alpha=0.75) for m in (2.6, 4.2, 6)]
    fig.legend(hs, ["1×", "2×", "4×"], loc="center left", bbox_to_anchor=(0.43, -0.055), ncol=3, fontsize=5.4,
               handletextpad=0.1, columnspacing=0.6, title="treated cell: mass explained (should be 1×)",
               title_fontsize=5.4, borderaxespad=0)
    # (d) mass moved for a dying, an inert and a growing condition
    ax = fig.add_subplot(gs[3])
    cases = [("Dinaciclib", "dies"), ("Aspirin", "inert"), ("Trametinib", "grows")]
    width = 0.27
    for j, (name, tag) in enumerate(cases):
        dd = e9["drugs"][name]
        vals = [1.0, dd["sym_mass"], dd["vc_mass"]]
        for k, (v, col) in enumerate(zip(vals, (MUTED, BLUE, RED))):
            ax.bar(j + (k - 1) * width, v, width * 0.9, color=col, lw=0)
        ax.plot([j - 1.6 * width, j + 1.6 * width], [dd["rho"]] * 2, color=INK, lw=1.0, ls=(0, (2, 1)))
    ax.set_xticks(range(3), [f"{clean_drug(n)}\n{t}\nρ={e9['drugs'][n]['rho']:.2f}" for n, t in cases], fontsize=4.7)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("transported mass")
    ax.set_ylim(0, 2.75)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(False)
    hs = [mpl.patches.Patch(color=MUTED, label="balanced"), mpl.patches.Patch(color=BLUE, label="symmetric"),
          mpl.patches.Patch(color=RED, label="VC-UOT"), Line2D([], [], color=INK, lw=1, ls=(0, (2, 1)), label="measured ρ")]
    ax.legend(handles=hs, loc="upper left", fontsize=5.2, handlelength=1.1, borderaxespad=0.0, ncol=2, columnspacing=0.6,
              handletextpad=0.3)
    panel(ax, "d", "Mass = viability?")
    save(fig, "fig_concept")


# ── Fig. 5: cases — what the survival scores reveal ──────────────────────────────────────────
def fig_cases():
    e9 = load("e9_visuals.json")
    cx = np.array(e9["control"]["xy"])
    cyc = np.array(e9["control"]["cycle"])
    at = pd.read_parquet(RES / "e7_atlas.parquet")
    fig = plt.figure(figsize=(W, 3.35))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.25], hspace=0.38)
    top = outer[0].subgridspec(1, 5, wspace=0.24)
    # (a) cell-cycle state of the control cells
    ax = fig.add_subplot(top[0])
    bare(ax)
    o = np.argsort(cyc)
    ax.scatter(cx[o, 0], cx[o, 1], c=cyc[o], cmap=mpl.colors.LinearSegmentedColormap.from_list("c", SEQ[1:]), s=4, lw=0,
               vmin=np.percentile(cyc, 5), vmax=np.percentile(cyc, 98))
    panel(ax, "a", "Cell cycle")
    note(ax, 0.5, -0.02, "A549 controls\ndark = S/G2M phase", ha="center", va="top", size=5.6)
    cases = [("palbociclib", "CDK4/6"), ("Rapamycin", "mTOR"), ("Panobinostat", "HDAC"), ("Homoharringtonine", "translation")]
    norm = mpl.colors.TwoSlopeNorm(vcenter=1.0, vmin=0.7, vmax=1.3)
    for k, (name, cls) in enumerate(cases):
        dd = e9["drugs"][name]
        rel = np.array(dd["vc_out"]) / dd["rho"]
        ax = fig.add_subplot(top[k + 1])
        bare(ax)
        o = np.argsort(np.abs(rel - 1))
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=rel[o], cmap=REL, norm=norm, s=4, lw=0)
        panel(ax, "bcde"[k], {"Homoharringtonine": "HHT"}.get(name, clean_drug(name)))
        note(ax, 0.5, -0.02, f"{cls} inhibitor\n$r_s$ = {dd['spearman_cycle']:+.2f}", ha="center", va="top",
             size=5.6, color=BLUE if dd["spearman_cycle"] < 0 else ORANGE)
    cax = fig.add_axes([0.92, 0.66, 0.008, 0.2])
    cb = fig.colorbar(sc, cax=cax, extend="both")
    cb.ax.tick_params(labelsize=5, length=1.5)
    cb.outline.set_visible(False)
    cb.set_label("survival $s_i/ρ$", fontsize=5.4, color=INK2)
    bot = outer[1].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.75)
    # (f) consistency across 50 cell lines
    ax = fig.add_subplot(bot[0])
    t = at[at.dose == at.dose.max()]
    base = t[~t.drug.isin(sum((v[0] for v in CLASSES.values()), []))].spearman_cycle.median()
    names = list(CLASSES)
    for k, name in enumerate(names):
        drugs, col = CLASSES[name]
        v = t[t.drug.isin(drugs)].spearman_cycle.dropna().to_numpy()
        y = k + np.random.default_rng(k).uniform(-0.22, 0.22, len(v))
        ax.scatter(v, y, s=1.5, color=col, alpha=0.35, lw=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [k, k], color=col, lw=3.2, solid_capstyle="butt", alpha=0.9)
        ax.plot(med, k, marker="|", ms=7, mew=1.6, color=INK)
    ax.axvline(base, color=INK2, lw=0.7, ls="--")
    ax.text(base, -0.95, "other drugs", fontsize=5.2, color=INK2, ha="center")
    ax.set_yticks(range(len(names)), names, fontsize=5.6)
    ax.set_ylim(len(names) - 0.4, -1.2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.75, 0.75)
    ax.set_xlabel("$r_s$ = Spearman(survival, cell-cycle score)\n← cycling cells depleted        cycling cells spared →", fontsize=5.8)
    panel(ax, "f", f"Consistent across 50 cell lines")
    # (g) atlas response map
    ax = fig.add_subplot(bot[1])
    top5 = t.copy()
    top5["eff"] = top5.cost / top5.groupby("line").cost.transform("median")
    piv = top5.pivot_table(index="drug", columns="line", values="eff")
    med = piv.median(1).sort_values(ascending=False)
    rows = list(med.index[:12]) + list(med.index[-3:])
    piv = piv.loc[rows, piv.loc[rows[:12]].mean().sort_values(ascending=False).index]
    vals = np.insert(piv.to_numpy().copy(), 12, np.nan, axis=0)
    cm = mpl.colors.LinearSegmentedColormap.from_list("b", SEQ)
    cm.set_bad("white")
    im = ax.imshow(vals, aspect="auto", cmap=cm, vmin=0.9, vmax=1.8, interpolation="nearest")
    labels = [clean_drug(r) for r in rows[:12]] + [""] + [clean_drug(r) for r in rows[12:]]
    ax.set_yticks(range(len(labels)), labels, fontsize=5.0)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xticks([])
    ax.set_xlabel(f"50 cell lines · {len(at):,} OT problems · {load('e7_timing.json')['total_time'] / 60:.0f} GPU-min",
                  fontsize=5.6)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-0.5, 12, "inert controls ↓", fontsize=5.0, color=MUTED, va="center", ha="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=16, extend="max")
    cb.ax.tick_params(labelsize=5, length=1.5)
    cb.outline.set_visible(False)
    cb.set_label("OT effect (× line median)", fontsize=5.4, color=INK2)
    panel(ax, "g", "Strongest responses, 5 µM")
    save(fig, "fig_cases")


# ── Fig. 2: balanced benchmark (P1/P2) ───────────────────────────────────────────────────────
def perf_profile(df, key="time"):
    piv = df.pivot_table(index=["instance", "eps"], columns="solver", values=key)
    conv = df.pivot_table(index=["instance", "eps"], columns="solver", values="converged")
    piv = piv.where(conv > 0.5)
    return piv.div(piv.min(1), axis=0)


def fig_balanced():
    cur = load("e2_curves.json")["curves"]
    e1, e3 = load("e1_correctness.json"), load("e3_stability.json")
    stats = pd.concat([pd.DataFrame(json.loads(Path(f).read_text())) for f in glob.glob(str(RES / "e2_stats_*of10.json"))])
    e4 = pd.DataFrame(load("e4_scaling.json"))
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.5))
    plt.subplots_adjust(wspace=0.55, hspace=0.62)
    # (a, b) convergence curves
    for ax, eps, L in zip(axes[0, :2], (0.05, 0.01), "ab"):
        for name in BAL_ORDER:
            r = next(c for c in cur if c["eps"] == eps and c["solver"] == name)
            lab, col, mk, ls = style_of(name)
            w, e = np.array(r["hist"]["work"], float), np.array(r["hist"]["err"], float)
            keep = e > 0
            w, e = w[keep], e[keep]
            ax.plot(w, e, color=col, ls=ls, lw=1.3, marker=mk, markevery=max(1, len(w) // 5), ms=3, mec="white", mew=0.3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(1e-10, 5); ax.set_xlim(1, 2e4)
        ax.set_yticks([1, 1e-3, 1e-6, 1e-9])
        ax.set_xlabel("kernel passes ($O(nm)$ each)")
        panel(ax, L, f"Convergence, ε={eps}")
    axes[0, 0].set_ylabel("marginal violation")
    # (c) performance profile
    ratio = perf_profile(stats, "time")
    ax = axes[0, 2]
    taus = np.logspace(0, 2.5, 300)
    for name in BAL_ORDER:
        lab, col, mk, ls = style_of(name)
        r = np.nan_to_num(ratio[name].to_numpy(), nan=np.inf)
        ax.step(taus, [(r <= t).mean() for t in taus], where="post", color=col, lw=1.3)
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.03); ax.set_xlim(1, 10 ** 2.5)
    ax.set_xlabel("time / fastest time")
    ax.set_ylabel(f"fraction of {len(ratio)} runs")
    note(ax, 0.97, 0.06, "APDAGD: 0 / 90\nwithin 60 s", color=INK2, ha="right", va="bottom", size=5.4)
    panel(ax, "c", "Performance profile")
    # (d) scaling
    ax = axes[1, 0]
    for name in BAL_ORDER + LP_ORDER:
        d = e4[(e4.solver == name) & e4.converged].sort_values("n")
        if d.empty:
            continue
        lab, col, mk, ls = style_of(name)
        ax.plot(d.n, d.time, color=col, ls=ls, marker=mk, ms=3, lw=1.1 if ls == "--" else 1.3, mec="white", mew=0.3)
    nn = np.array([2048, 16384])
    ax.plot(nn, 13 * (nn / 4096) ** 3, color=MUTED, lw=0.7, ls=":")
    ax.text(5200, 400, "∝$n^3$", fontsize=5.6, color=MUTED, ha="right")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([256, 1024, 4096, 16384], ["256", "1k", "4k", "16k"])
    ax.set_xlabel("problem size $n = m$")
    ax.set_ylabel("wall time (s)")
    panel(ax, "d", "Scaling")
    # (e) linear rate + numerical stability
    sw = pd.DataFrame(e3["eps_sweep"])
    ax = axes[1, 1]
    gap = 1 - sw.rate_emp
    fit = sw.eps <= 0.1
    p_, c_ = np.polyfit(np.log(sw.eps[fit]), np.log(gap[fit]), 1)
    xx = np.logspace(-3, 0, 50)
    ax.axvspan(7e-4, 0.0025, color=RED, alpha=0.08, lw=0)
    ax.plot(xx, np.exp(c_) * xx ** p_, color=MUTED, ls="--", lw=0.8)
    ax.plot(sw.eps, gap, color=BLUE, marker="o", ms=3, lw=1.3, mec="white", mew=0.3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7e-4, 1.4); ax.set_ylim(2e-3, 3)
    ax.text(0.03, 0.1, f"fit  $1-\\hat\\lambda \\propto ε^{{{p_:.1f}}}$", fontsize=5.8, color=INK2, transform=ax.transData)
    note(ax, 0.03, 0.97, "kernel-domain\nSinkhorn\nunderflows", color=RED, va="top", size=5.4)
    vac = sw.eps[(1 - sw.rate_bound) < 1e-6].max()
    note(ax, 0.97, 0.05, f"theory bound:\n$1-\\lambda<10^{{-6}}$ for ε ≤ {vac:g}", ha="right", va="bottom", size=5.4)
    ax.set_xlabel("entropic regularisation ε")
    ax.set_ylabel("contraction gap  $1-\\hat\\lambda$")
    panel(ax, "e", "Linear rate & stability")
    # (f) price of entropy
    b = pd.DataFrame(e1["bias"])
    bias = (b.cost - e1["lp_cost"]) / e1["lp_cost"]
    ax = axes[1, 2]
    ax.plot(b.iters, bias, color=BLUE, marker="o", ms=3, lw=1.3, mec="white", mew=0.3)
    for x, y, e in zip(b.iters, bias, b.eps):
        if e in (1.0, 0.1, 0.01, 0.002):
            ax.annotate(f"ε={e:g}", (x, y), textcoords="offset points", xytext=(3, 2), fontsize=5.4, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3, 6000); ax.set_ylim(3e-5, 1)
    ax.set_xlabel("Sinkhorn sweeps to $10^{-8}$")
    ax.set_ylabel("rel. bias vs. exact LP")
    panel(ax, "f", "Price of entropy")
    hs = [handle(*style_of(n)) for n in BAL_ORDER] + [handle(*style_of(n), lw=1.1) for n in LP_ORDER]
    top_legend(fig, hs, ncol=5, y=0.955)
    save(fig, "fig_balanced")


# ── Fig. 3: unbalanced OT ───────────────────────────────────────────────────────────────────
def fig_uot():
    sw = pd.DataFrame(load("e6_sweep.json"))
    mass = pd.DataFrame(load("e6_mass.json"))
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    plt.subplots_adjust(wspace=0.55)
    # (a) mechanism: where the error of each solver sits
    tr = load("e9_visuals.json")["traces"]
    ax = axes[0]
    S, TI, AA = (np.array(tr[k]) for k in ("Sinkhorn", "TI-Sinkhorn", "AA-TI-Sinkhorn"))
    k = np.arange(1, len(S) + 1)
    ax.plot(k, S[:, 0] * 0 + S[0, 0] * tr["lam"] ** (k - 1), color=MUTED, lw=2.6, alpha=0.35, solid_capstyle="round")
    ax.plot(k, S[:, 0], color=BLUE, lw=1.3)
    upto = lambda v: v[: int(np.argmax(v < 1e-13)) + 1] if (v < 1e-13).any() else v   # stop at round-off level
    sh, ti = upto(S[:, 1]), upto(TI[:, 0])
    ax.plot(k[:len(sh)], sh, color=BLUE, lw=1.1, ls=(0, (2, 1.2)))
    ax.plot(k[:len(ti)], ti, color=AQUA, lw=1.1)
    ax.plot(np.arange(1, len(AA) + 1), AA.max(1), color=RED, lw=1.8, marker="*", ms=4, markevery=4, mec="white", mew=0.3)
    ax.set_yscale("log"); ax.set_ylim(1e-15, 30); ax.set_xlim(0, 150)
    ax.set_yticks([1, 1e-4, 1e-8, 1e-12])
    ax.text(75, 3.0, "translation $= λ^k t_0$", color=BLUE, fontsize=5.6, ha="center")
    ax.text(48, 1e-5, "shape", color=BLUE, fontsize=5.6, ha="left")
    ax.text(62, 1e-10, "TI: no\ntranslation", color=AQUA, fontsize=5.4, ha="left", va="center")
    ax.text(24, 3e-12, "AA-TI", color=RED, fontsize=5.6, ha="left", va="center", fontweight="bold")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel("error of $f_k$ (sup-norm)")
    panel(ax, "a", "The slow mode")
    for ax, eps, L in zip(axes[1:2], (0.01,), "b"):
        d = sw[(sw["mode"] == "semi") & (sw.eps == eps)]
        for s in ("Sinkhorn", "AA-Sinkhorn", "TI-Sinkhorn", "AA-TI-Sinkhorn"):
            g = d[d.solver == s].groupby("tau")
            lab, col, mk, ls = UOT[s]
            med, lo, hi, conv = g.iters.median(), g.iters.quantile(0.1), g.iters.quantile(0.9), g.converged.mean()
            ours = s == "AA-TI-Sinkhorn"
            ax.fill_between(med.index, lo.values, hi.values, color=col, alpha=0.13, lw=0)
            ax.plot(med.index, med.values, color=col, ls=ls, lw=1.8 if ours else 1.2, zorder=4 if ours else 3)
            full, part = conv >= 0.999, conv < 0.999
            ax.plot(med.index[full], med.values[full], ls="none", marker=mk, ms=6 if ours else 3.3, color=col,
                    mec="white", mew=0.4, zorder=5)
            ax.plot(med.index[part], med.values[part], ls="none", marker=mk, ms=3.3, mfc="white", mec=col, mew=0.8, zorder=5)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(8, 4e4)
        ax.set_xlabel("marginal penalty τ")
        tau = 100.0
        ti = d[(d.solver == "TI-Sinkhorn") & (d.tau == tau)].iters.median()
        aa = d[(d.solver == "AA-TI-Sinkhorn") & (d.tau == tau)].iters.median()
        ax.annotate("", (tau * 1.25, aa), (tau * 1.25, ti), arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
        ax.text(tau * 1.4, np.sqrt(ti * aa), f"{ti / aa:.1f}×", color=RED, fontsize=6, va="center", fontweight="bold")
        ax.set_xlim(0.07, 900)
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        panel(ax, L, f"Sweeps, ε={eps}")
    axes[1].set_ylabel("sweeps to $10^{-8}$")
    note(axes[1], 0.03, 0.97, "hollow: some runs hit\nthe 30 s budget", color=INK2, va="top", size=5.2)
    # (c) Prop. 2
    ax = axes[2]
    d = sw[(sw.solver == "Sinkhorn") & sw.converged]
    for mode, mk, col, lab in (("symmetric", "o", BLUE, "symm. ($λ^2$)"), ("semi", "^", RED, "VC-UOT ($λ$)")):
        q = d[d["mode"] == mode]
        ax.scatter(q.pred_iters, q.iters, marker=mk, s=7, color=col, alpha=0.75, lw=0.3, edgecolor="white", label=lab)
    lim = [10, 5e4]
    ax.plot(lim, lim, color=MUTED, ls="--", lw=0.8, zorder=0)
    r = np.corrcoef(np.log(d.pred_iters), np.log(d.iters))[0, 1]
    note(ax, 0.97, 0.05, f"$r$ = {r:.3f}", ha="right", va="bottom", size=6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted by Prop. 2")
    ax.set_ylabel("measured sweeps")
    ax.legend(loc="upper left", fontsize=5.6, handletextpad=0.1, borderaxespad=0.1, markerscale=1.3)
    panel(ax, "c", "Prop. 2 holds")
    # (d) Prop. 1
    ax = axes[3]
    x = np.linspace(0.15, 1.7, 100)
    ax.plot(x, x, color=INK2, lw=0.8, ls="--", zorder=0)
    ax.plot(x, np.sqrt(x), color=MUTED, lw=0.8, ls=":", zorder=0)
    for mode, mk, col, lab in (("symmetric", "o", BLUE, "symmetric UOT"), ("semi", "^", RED, "VC-UOT (ours)")):
        q = mass[mass["mode"] == mode]
        ax.scatter(q.rho, q.mass, s=6, marker=mk, color=col, alpha=0.6, lw=0, label=lab)
    ax.text(1.72, 1.72, "ρ", fontsize=6, color=INK2, ha="left", va="center")
    ax.text(1.62, np.sqrt(1.62) + 0.06, "√ρ", fontsize=6, color=MUTED, ha="left", va="center")
    ax.set_xlim(0.1, 1.85); ax.set_ylim(0, 1.8)
    ax.set_xlabel("measured viability ρ")
    ax.set_ylabel("transported mass")
    ax.legend(loc="upper left", fontsize=5.6, handletextpad=0.1, borderaxespad=0.1, markerscale=1.6)
    panel(ax, "d", "Prop. 1 holds")
    hs = [handle(lab, col, mk, ls, ms=6 if "ours" in lab else 4, lw=1.8 if "ours" in lab else 1.3)
          for lab, col, mk, ls in UOT.values()]
    top_legend(fig, hs, ncol=4, y=0.99)
    save(fig, "fig_uot")


# ── Fig. 4: atlas throughput + warm start ───────────────────────────────────────────────────
def load_e5(eps):
    rows = []
    for f in glob.glob(str(RES / f"e5_*_{eps}_*of8.json")):
        d = json.loads(Path(f).read_text())
        for p in d["paths"]:
            for k in range(4):
                r = {"line": d["line"], "drug": p["drug"], "dose": k}
                for m in ("cold", "anderson", "dpws", "dpws_aa"):
                    r[m] = p[m][k]["iters"]
                r.update({k2: p["dpws"][k][k2] for k2 in ("rate", "osc_star", "osc_gap", "pred_saving")})
                rows.append(r)
    return pd.DataFrame(rows)


def fig_atlas():
    th = load("e7_throughput.json")
    at = pd.read_parquet(RES / "e7_atlas.parquet")
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.8), gridspec_kw={"width_ratios": [1.3, 1, 0.95, 1]})
    plt.subplots_adjust(wspace=0.6)
    # (a) throughput
    ax = axes[0]
    items = [("POT (CPU)", th["pot_cpu"], MUTED), ("UOT Sinkhorn", th["seq_plain"], BLUE),
             ("TI-Sinkhorn", th["seq_ti"], AQUA), ("AA-TI (ours)", th["seq_aa_ti"], RED),
             ("batched, fp64", th["batched_f64"], "#f0a3a2"), ("batched, fp32", th["batched_f32"], RED)]
    y = np.arange(len(items))[::-1]
    ms = np.array([v for _, v, _ in items]) * 1e3
    ax.barh(y, ms, color=[c for *_, c in items], height=0.62, lw=0)
    for yi, v in zip(y, ms):
        lab = f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"
        if yi == 0:
            lab += f"  ({th['pot_cpu'] / th['batched_f32']:.0f}× POT)"
        ax.text(v * 1.18, yi, lab, va="center", fontsize=5.4, color=RED if yi == 0 else INK2,
                fontweight="bold" if yi == 0 else "normal")
    ax.set_yticks(y, [n for n, *_ in items], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log"); ax.set_xlim(1, 3000)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time per problem")
    ax.set_xticks([1, 10, 100, 1000], ["1 ms", "10", "100", "1 s"])
    panel(ax, "a", "Throughput")
    # (b) atlas sweeps
    ax = axes[1]
    bins = np.unique(np.round(np.logspace(np.log10(8), np.log10(200), 40))) + 0.5
    cnt, *_ = ax.hist(at.iters, bins=bins, color=RED, alpha=0.9, lw=0.3, edgecolor="white")
    ax.set_ylim(0, cnt.max() * 1.55)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100], ["10", "30", "100"])
    ax.axvline(at.iters.median(), color=INK, lw=0.7, ls="--")
    note(ax, 0.03, 0.97, f"{len(at):,} problems\nall converged\nmedian {at.iters.median():.0f} sweeps",
         ha="left", va="top", size=5.2)
    ax.set_xlabel("sweeps per condition")
    ax.set_ylabel("conditions")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    panel(ax, "b", "Atlas sweeps")
    # (c) warm start
    ax = axes[2]
    cols = [("cold", "cold", BLUE), ("dpws", "warm", BLUE), ("anderson", "AA", ORANGE), ("dpws_aa", "AA+warm", ORANGE)]
    for i, eps in enumerate((0.05, 0.01)):
        df = load_e5(eps)
        df = df[df.dose > 0]
        pos = np.arange(len(cols)) + i * (len(cols) + 1)
        bp = ax.boxplot([df[c].to_numpy() for c, *_ in cols], positions=pos, widths=0.62, patch_artist=True,
                        showfliers=False, whis=(10, 90))
        for patch, (c, _, colr) in zip(bp["boxes"], cols):
            patch.set_facecolor(colr if c in ("cold", "anderson") else "white")
            patch.set_edgecolor(colr); patch.set_linewidth(0.8)
        for k, part in enumerate(("whiskers", "caps")):
            for ln, colr in zip(bp[part], np.repeat([c for *_, c in cols], 2)):
                ln.set_color(colr); ln.set_linewidth(0.7)
        for med, (c, _, colr) in zip(bp["medians"], cols):
            med.set_color("white" if c in ("cold", "anderson") else colr); med.set_linewidth(1.0)
        ax.text(pos.mean(), 1500, f"ε={eps}", ha="center", fontsize=5.6, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(8, 3000)
    ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8], [l for _, l, _ in cols] * 2, rotation=60, fontsize=5.2, ha="right",
                  rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Sinkhorn sweeps")
    panel(ax, "c", "Warm start")
    # (d) why: oscillation ratio
    ax = axes[3]
    for eps, col, lab in ((0.05, "#9ec5f4", "ε = 0.05"), (0.01, BLUE, "ε = 0.01")):
        df = load_e5(eps)
        df = df[df.dose > 0]
        ratio = df.osc_gap / df.osc_star
        ax.hist(ratio, bins=np.linspace(0.3, 1.7, 36), color=col, alpha=0.85, lw=0, label=lab)
    ax.axvline(1, color=INK, lw=0.7, ls="--")
    ax.set_xlabel(r"$\mathrm{osc}(f^\star_k-f^\star_{k-1})\,/\,\mathrm{osc}(f^\star_k)$")
    ax.set_ylabel("dose steps")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
    note(ax, 0.02, 0.97, "≈ 1: previous dose is\nno closer than a cold start", va="top", size=5.2)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8), fontsize=5.2, handlelength=1, borderaxespad=0)
    panel(ax, "d", "Why: Eq. (4)")
    save(fig, "fig_atlas")


FIGS = {"concept": fig_concept, "cases": fig_cases, "balanced": fig_balanced, "uot": fig_uot, "atlas": fig_atlas}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
