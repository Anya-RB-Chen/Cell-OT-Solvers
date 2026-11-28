"""Paper figures from results/*.json. Usage: python make_figures.py [concept landscape balanced uot atlas cases]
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
META = ROOT / "data" / "meta" / "metadata" / "drug_metadata.parquet"   # Tahoe-100M drug annotations (MoA)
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

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 6.8,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.3, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "legend.frameon": False, "axes.titleweight": "normal",
    "axes.titlelocation": "center", "axes.titlepad": 3.5, "axes.titlecolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelpad": 2,
})
W = 5.5        # NeurIPS text width (in)
SMALL = 5.8    # annotation size: the smallest text in any figure (~6 pt in print)


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, name, tight=True):
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    fig.savefig(FIG / f"{name}.pdf", **kw)
    fig.savefig(FIG / f"{name}.png", dpi=220, **kw)
    if PAPER.parent.exists():
        PAPER.mkdir(exist_ok=True)
        shutil.copy(FIG / f"{name}.pdf", PAPER / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, title, **kw):
    """CS-venue panel title: '(a) Title', regular weight, centred."""
    ax.set_title(f"({letter}) {title}", **kw)


def style_of(name, table=SOLVER):
    return table.get(name, (name, MUTED, "o", "-"))


def handle(lab, col, mk, ls, ms=4, lw=1.4):
    return Line2D([], [], color=col, marker=mk, ls=ls, ms=ms, lw=lw, label=lab, mec="white", mew=0.4)


def note(ax, x, y, s, color=INK2, ha="left", va="center", size=SMALL, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=color, **kw)


def clean_drug(d):
    d = re.sub(r"\s*\(.*?\)", "", d).strip()
    return d[:1].upper() + d[1:]


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def thin_cbar(cb, label, ticks, size=SMALL):
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=size, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=size, color=INK2, labelpad=1.5)


REL = mpl.colors.LinearSegmentedColormap.from_list("rel", [RED, "#f0efec", BLUE])          # depleted / spared
SURV = mpl.colors.LinearSegmentedColormap.from_list("surv", ["#ebeae6", "#b9d4f4", "#5b9be6", "#1d5fb4", "#0d366b"])
PHASE = {"G1": "#c9c7c1", "S": AQUA, "G2M": VIOLET}
CLASSES = {   # drug class -> Tahoe drug names (hand-curated from the Tahoe-100M MoA annotations)
    "PI3K/AKT/mTOR": ["Alpelisib", "BAY1125976", "Bimiralisib", "Capivasertib", "Everolimus", "Ipatasertib",
                          "Rapamycin", "Sapanisertib", "Temsirolimus"],
    "MEK/RAS/RAF": ["Adagrasib", "Binimetinib", "Cobimetinib", "Dabrafenib", "Encorafenib", "RMC-6236",
                        "Temuterkib", "Trametinib", "Vemurafenib"],
    "CDK4/6": ["Abemaciclib", "Ribociclib", "palbociclib"],
    "inert (NSAIDs)": ["Allantoin", "Aspirin", "Celecoxib", "Citalopram (hydrobromide)", "Meloxicam", "Naproxen"],
    "proteasome": ["Bortezomib", "Ixazomib"],
    "HDAC": ["Belinostat", "Panobinostat", "Tucidinostat"],
    "translation": ["Harringtonine", "Homoharringtonine"],
    "cardiac glycos.": ["Digitoxin", "Ouabain (Octahydrate)"],
}
CLASS_COL = {"PI3K/AKT/mTOR": RED, "MEK/RAS/RAF": ORANGE, "CDK4/6": MAGENTA, "inert (NSAIDs)": MUTED,
             "proteasome": YELLOW, "HDAC": BLUE, "translation": VIOLET, "cardiac glycos.": AQUA}


def umap_limits(ax, xy, lo=0.8, hi=99.6, pad=0.06):
    """Frame a UMAP on its bulk (drops a handful of far outliers that would otherwise leave the panel empty)."""
    a, b = np.percentile(xy, lo, axis=0), np.percentile(xy, hi, axis=0)
    span = b - a
    ax.set_xlim(a[0] - pad * span[0], b[0] + pad * span[0])
    ax.set_ylim(a[1] - pad * span[1], b[1] + pad * span[1])


# ── Fig. 1: concept on real cells ───────────────────────────────────────────────────────────
def dish(ax, cx, cy, r, alive, dead, col, seed):
    """A culture well drawn as cells: filled = alive, dashed outline = died."""
    ax.add_patch(mpl.patches.Circle((cx, cy), r, fc="#f7f6f3", ec=MUTED, lw=0.7, zorder=1))
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < alive + dead:
        p = rng.uniform(-r * 0.82, r * 0.82, 2)
        if np.hypot(*p) < r * 0.82 and all(np.hypot(*(p - q)) > r * 0.24 for q in pts):
            pts.append(p)
    for k, (x, y) in enumerate(pts):
        if k < alive:
            ax.add_patch(mpl.patches.Ellipse((cx + x, cy + y), r * 0.22, r * 0.18, angle=rng.uniform(0, 180),
                                             fc=col, ec="white", lw=0.4, alpha=0.95, zorder=2))
            ax.add_patch(mpl.patches.Circle((cx + x, cy + y), r * 0.04, fc="white", alpha=0.8, lw=0, zorder=3))
        else:
            ax.add_patch(mpl.patches.Ellipse((cx + x, cy + y), r * 0.2, r * 0.16, angle=rng.uniform(0, 180),
                                             fc="none", ec=MUTED, lw=0.5, ls=(0, (1.5, 1.2)), zorder=2))


def fig_concept():
    e9 = load("e9_visuals.json")
    d = e9["drugs"]["Dinaciclib"]
    cx, ty, rho = np.array(e9["control"]["xy"]), np.array(d["xy"]), d["rho"]
    fig = plt.figure(figsize=(W, 2.1))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.74, 1, 1, 1, 1.1], wspace=0.05, left=0, right=1, bottom=0.2, top=0.9)
    # (a) the experiment
    ax = fig.add_subplot(gs[0])
    bare(ax)
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.4); ax.set_aspect("equal", adjustable="datalim")
    dish(ax, 0.36, 0.98, 0.27, 28, 0, BLUE, 1)
    dish(ax, 0.36, 0.3, 0.27, 3, 25, ORANGE, 2)
    ax.annotate("", (0.36, 0.6), (0.36, 0.71), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=7))
    ax.text(0.44, 0.655, "+ dinaciclib\n5 µM, 24 h", fontsize=SMALL, color=INK, va="center", linespacing=1.05)
    ax.text(0.36, 1.3, "control (DMSO)", fontsize=SMALL, color=BLUE, ha="center", va="bottom")
    ax.text(0.36, 0.0, f"treated: only\nρ = {rho:.0%} remain", fontsize=SMALL, color=ORANGE, ha="center", va="top",
            linespacing=1.05)
    panel(ax, "a", "Experiment")
    # (b-d) three formulations on the same cells; the verdict sits in the empty top-left corner of each panel
    lnorm = mpl.colors.LogNorm(vmin=0.03, vmax=1.0)
    pick = np.random.default_rng(5).choice(len(cx), 40, replace=False)
    lo, hi = d["sym_in_range"]
    verdict = {"bal": (f"✗ no cell can die:\ntreated cells must\nabsorb {d['bal_in'][0]:.0f}× their mass", INK2),
               "sym": (f"✗ moves {d['sym_mass']:.2f}, not ρ;\ntreated cells still\nrescaled {lo:.1f}–{hi:.1f}×", INK2),
               "vc": (f"✓ moves exactly ρ;\nscores which\ncontrol cells died", GREEN)}
    allxy = np.vstack([cx, ty])
    for k, (key, L, title) in enumerate((("bal", "b", "Balanced OT"), ("sym", "c", "Symmetric UOT"),
                                          ("vc", "d", "VC-UOT (ours)"))):
        ax = fig.add_subplot(gs[k + 1])
        bare(ax)
        sv, r, bxy = np.array(d[key + "_out"]), np.array(d[key + "_in"]), np.array(d[key + "_bary"])
        for i in pick:   # flow of mass: control cell -> barycentric target, opacity = survival
            ax.annotate("", bxy[i], cx[i], zorder=1, arrowprops=dict(
                arrowstyle="-", lw=0.55, color=SURV(lnorm(sv[i])), alpha=float(np.clip(sv[i] * 1.6, 0.15, 0.9)),
                shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=0.25"))
        o = np.argsort(sv)
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=sv[o], cmap=SURV, norm=lnorm, s=4, lw=0, zorder=2)
        ax.scatter(ty[:, 0], ty[:, 1], s=3.4 * np.clip(r, 0.3, 9), color=ORANGE, alpha=0.55, lw=0.25,
                   edgecolor="white", zorder=3)
        umap_limits(ax, allxy, lo=0.3, hi=99.7, pad=0.03)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.42 * (y1 - y0))   # headroom for the verdict
        ours = key == "vc"
        panel(ax, L, title, fontweight="bold" if ours else "normal", color=RED if ours else INK)
        msg, col = verdict[key]
        note(ax, 0.02, 0.99, msg, ha="left", va="top", color=col, fontweight="bold" if ours else "normal",
             linespacing=1.05)
    # shared encodings in one row under (b-d), each with its title on the left
    x0 = gs[1].get_position(fig).x0
    cax = fig.add_axes([x0 + 0.02, 0.1, 0.13, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0.03, 0.1, 0.3, 1], labels=["0.03", "0.1", "0.3", "1"])
    cb.ax.tick_params(labelsize=SMALL, length=1.5, pad=1)
    cb.outline.set_visible(False)
    fig.text(x0 + 0.16, 0.111, "control cell:\nsurvival $s_i$", fontsize=SMALL, color=BLUE, ha="left", va="center",
             linespacing=1.05)
    hs = [Line2D([], [], ls="none", marker="o", ms=np.sqrt(3.4 * m), color=ORANGE, alpha=0.7, mec="white", mew=0.25)
          for m in (1, 3, 9)]
    x1 = gs[3].get_position(fig).x0
    fig.legend(hs, ["1× (correct)", "3×", "9×"], loc="center left", bbox_to_anchor=(0.51, 0.105), ncol=3,
               fontsize=SMALL, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)
    fig.text(0.415, 0.111, "treated cell:\nassigned mass", fontsize=SMALL, color=ORANGE, ha="left",
             va="center", linespacing=1.05)
    # (e) across all conditions
    ax = fig.add_subplot(gs[4])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.045, pos.y0 + 0.02, pos.width - 0.045, pos.height - 0.02])
    ax.set_anchor("N")
    mass = pd.DataFrame(load("e6_mass.json"))
    x = np.linspace(0.1, 1.8, 100)
    ax.plot(x, np.sqrt(x), color=BLUE, lw=0.7, ls=":", zorder=1)
    ax.plot(x, x, color=RED, lw=0.7, ls="--", zorder=1)
    ax.plot(x, np.ones_like(x), color=MUTED, lw=1.4, zorder=1)
    for mode, mk, col in (("symmetric", "o", BLUE), ("semi", "^", RED)):
        q = mass[mass["mode"] == mode]
        ax.scatter(q.rho, q.mass, s=4.5, marker=mk, color=col, alpha=0.55, lw=0, zorder=2)
    ax.text(0.14, 1.04, "balanced", fontsize=SMALL, color=INK2, ha="left", va="bottom")
    ax.text(1.78, 0.62, "symmetric\n≈ √ρ", fontsize=SMALL, color=BLUE, ha="right", va="top")
    ax.text(0.14, 1.6, "VC-UOT\n= ρ", fontsize=SMALL, color=RED, ha="left", va="center", fontweight="bold")
    ax.set_xlim(0.1, 1.8); ax.set_ylim(0, 1.8)
    ax.set_xticks([0.5, 1, 1.5]); ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_aspect("equal")
    ax.set_xlabel("measured viability ρ\n(539 sci-Plex3 conditions)", labelpad=1, linespacing=1.1)
    ax.set_ylabel("transported mass", labelpad=1)
    panel(ax, "e", "Mass vs. viability")
    save(fig, "fig_concept")


# ── Fig. 2 (method): the translation valley of the UOT dual ───────────────────────────────────
def fig_landscape():
    """Exact VC-UOT dual restricted to constant shifts (f* + u1, g* + v1). By Prop. 2, Sinkhorn started in this plane
    stays in it, and D(u, v) = -tau rho e^{-u/tau} + rho v - eps rho e^{(u+v)/eps} + const for any cost and data."""
    tau, eps, rho = 1.0, 0.05, 0.4
    lam = tau / (tau + eps)
    D = lambda u, v: -tau * rho * np.exp(-u / tau) + rho * v - eps * rho * np.exp((u + v) / eps)
    gap = lambda u, v: D(0.0, 0.0) - D(u, v)
    u0, v0 = 1.7, -0.75
    path, u, v = [(u0, v0)], u0, v0
    n_sw = 30
    for _ in range(n_sw):
        v = -u; path.append((u, v))          # g-block: exact maximiser, lands on the valley floor
        u = -lam * v; path.append((u, v))    # f-block: shrinks the translation by lambda
    path = np.array(path)
    fig, ax = plt.subplots(figsize=(2.1, 2.0))
    lim = (-0.4, 2.0)
    U, V = np.meshgrid(np.linspace(*lim, 500), np.linspace(-lim[1], -lim[0], 500))
    G = np.log10(np.maximum(gap(U, V), 1e-6))
    lev = np.linspace(-3.0, 1.8, 17)
    cm = mpl.colors.LinearSegmentedColormap.from_list("land", ["#ffffff", "#e9f1fb", "#d2e2f6", "#c3d7f1"])
    ax.contourf(U, V, G, levels=lev, cmap=cm, extend="both")
    ax.contour(U, V, G, levels=lev[::2], colors="#9fb6d6", linewidths=0.35)
    t = np.linspace(-0.4, 2.0, 2)
    ax.plot(t, -t, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.text(0.62, -0.56, "flat translation valley", fontsize=SMALL, color=INK2, rotation=-45,
            rotation_mode="anchor", ha="left", va="bottom", transform_rotates_text=True)
    ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=0.9, solid_joinstyle="miter", zorder=4)
    ax.plot(*path[2::2].T, ls="none", marker="o", ms=1.6, color=BLUE, zorder=5)
    ax.plot([u0, u0], [v0, -u0], color=AQUA, lw=1.6, zorder=5)
    ax.annotate("", (0.0, 0.0), (u0, -u0), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=1.6, mutation_scale=8, shrinkA=0, shrinkB=4,
                                connectionstyle="arc3,rad=-0.38"))
    ax.plot(0, 0, marker="*", ms=8, color="white", mec=INK, mew=0.5, zorder=7)
    ax.plot(u0, v0, marker="o", ms=3.5, color="white", mec=INK, mew=0.6, zorder=7)
    ax.text(u0 - 0.06, v0 + 0.02, "start", fontsize=SMALL, color=INK, ha="right", va="center")
    ax.text(-0.05, -0.12, "optimum", fontsize=SMALL, color=INK, ha="right", va="top")
    ax.text(0.7, -0.08, f"UOT Sinkhorn:\n{n_sw} sweeps, still far;\nerror × λ = {lam:.2f}\nper sweep (Prop. 2)",
            fontsize=SMALL, color="#184f95", ha="left", va="center", linespacing=1.05, fontweight="bold")
    ax.text(-0.32, -1.75, "TI-Sinkhorn: one exact\nstep along the valley", fontsize=SMALL, color=AQUA, ha="left",
            va="center", fontweight="bold", linespacing=1.05)
    ax.set_xlim(*lim); ax.set_ylim(-lim[1], -lim[0])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([-2, -1, 0])
    ax.set_xlabel("shift $u$ of source potential $f$")
    ax.set_ylabel("shift $v$ of target potential $g$")
    save(fig, "fig_landscape")


# ── Fig. 3: balanced benchmark (P1/P2) ───────────────────────────────────────────────────────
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
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.3))
    plt.subplots_adjust(wspace=0.42, hspace=0.62, left=0.08, right=0.99, top=0.84, bottom=0.1)
    # (a, b) convergence curves; a shared y axis keeps the two regimes comparable
    for ax, eps, L in zip(axes[0, :2], (0.05, 0.01), "ab"):
        for name in BAL_ORDER:
            r = next(c for c in cur if c["eps"] == eps and c["solver"] == name)
            lab, col, mk, ls = style_of(name)
            w, e = np.array(r["hist"]["work"], float), np.array(r["hist"]["err"], float)
            keep = e > 0
            w, e = w[keep], e[keep]
            ax.plot(w, e, color=col, ls=ls, lw=1.3, marker=mk, markevery=max(1, len(w) // 5), ms=3, mec="white", mew=0.3)
        ax.axhline(1e-8, color=MUTED, lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(1e-10, 5); ax.set_xlim(1, 2e4)
        ax.set_yticks([1, 1e-3, 1e-6, 1e-9])
        ax.set_xlabel("kernel passes ($O(nm)$ each)")
        panel(ax, L, f"Convergence, ε = {eps}")
    axes[0, 0].set_ylabel("marginal violation")
    axes[0, 1].set_yticklabels([])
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
    fA = (np.nan_to_num(ratio["Anderson-Sinkhorn"].to_numpy(), nan=np.inf) <= 1).mean()
    f2 = (np.nan_to_num(ratio["Anderson-Sinkhorn"].to_numpy(), nan=np.inf) <= 2).mean()
    note(ax, 0.98, 0.36, f"Anderson:\nfastest on {fA:.0%},\n≤ 2× on {f2:.0%}", color=ORANGE, ha="right",
         linespacing=1.05)
    note(ax, 0.97, 0.06, "APDAGD: 0 / 90", color=MAGENTA, ha="right", va="bottom")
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
    ax.text(5000, 450, "∝$n^3$", fontsize=SMALL, color=MUTED, ha="right")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([256, 1024, 4096, 16384], ["256", "1k", "4k", "16k"])
    qs = {nm: e4[(e4.solver == nm) & e4.converged].sort_values("n").iloc[-1]
          for nm in ("Network simplex (EMD)", "Anderson-Sinkhorn")}
    for name, q in qs.items():
        ax.text(q.n * 1.25, q.time, f"{q.time:.1f} s" if q.time < 10 else f"{q.time:.0f} s", fontsize=SMALL,
                color=style_of(name)[1], va="center", fontweight="bold")
    a_, b_ = qs["Network simplex (EMD)"], qs["Anderson-Sinkhorn"]
    ax.annotate("", (a_.n * 1.12, b_.time * 1.5), (a_.n * 1.12, a_.time / 1.5),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6))
    ax.text(a_.n * 1.25, np.sqrt(a_.time * b_.time), f"{a_.time / b_.time:.0f}×", fontsize=SMALL, color=INK,
            va="center", fontweight="bold")
    ax.set_xlim(180, 70000)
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
    ax.text(0.02, 0.028, f"fit  $1-\\hat\\lambda \\propto ε^{{{p_:.1f}}}$", fontsize=SMALL, color=INK2,
            transform=ax.transData)
    note(ax, 0.03, 0.97, "kernel-domain\nSinkhorn\nunderflows", color=RED, va="top")
    vac = sw.eps[(1 - sw.rate_bound) < 1e-6].max()
    note(ax, 0.97, 0.05, f"classical bound:\n$1-\\lambda<10^{{-6}}$ ↓", ha="right", va="bottom")
    ax.set_xlabel("entropic regularisation ε")
    ax.set_ylabel("contraction gap  $1-\\hat\\lambda$")
    panel(ax, "e", "Linear rate & stability")
    # (f) price of entropy
    b = pd.DataFrame(e1["bias"])
    bias = (b.cost - e1["lp_cost"]) / e1["lp_cost"]
    ax = axes[1, 2]
    band = (b.eps >= 0.01) & (b.eps <= 0.05)
    ax.axvspan(b.iters[band].min(), b.iters[band].max(), color=AQUA, alpha=0.12, lw=0)
    ax.text(np.sqrt(b.iters[band].min() * b.iters[band].max()), 4.5e-5, "biology\nsweet\nspot", fontsize=SMALL,
            color=AQUA, ha="center", va="bottom", fontweight="bold", linespacing=1.0)
    ax.plot(b.iters, bias, color=BLUE, marker="o", ms=3, lw=1.3, mec="white", mew=0.3)
    for x, y, e in zip(b.iters, bias, b.eps):
        if e in (1.0, 0.1, 0.01, 0.002):
            ax.annotate(f"ε={e:g}", (x, y), textcoords="offset points", xytext=(3, 2), fontsize=SMALL, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3, 8000); ax.set_ylim(3e-5, 1)
    ax.set_xlabel("Sinkhorn sweeps to $10^{-8}$")
    ax.set_ylabel("rel. bias vs. exact LP")
    panel(ax, "f", "Price of entropy")
    # legend: two rows, one per problem class, aligned on the left edge of the plots
    hs = [handle(*style_of(n)) for n in BAL_ORDER]
    l1 = fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.115, 0.935), ncol=7, handlelength=1.6,
                    columnspacing=0.9, handletextpad=0.35, borderaxespad=0)
    hs2 = [handle(*style_of(n), lw=1.1) for n in LP_ORDER]
    fig.legend(handles=hs2, loc="lower left", bbox_to_anchor=(0.115, 0.895), ncol=3, handlelength=1.6,
               columnspacing=0.9, handletextpad=0.35, borderaxespad=0)
    fig.text(0.11, 0.952, "entropic (P2)", fontsize=6.3, color=INK, ha="right", va="center", fontweight="bold")
    fig.text(0.11, 0.912, "exact LP (P1)", fontsize=6.3, color=INK, ha="right", va="center", fontweight="bold")
    save(fig, "fig_balanced")


# ── Fig. 4: unbalanced OT ───────────────────────────────────────────────────────────────────
def fig_uot():
    sw = pd.DataFrame(load("e6_sweep.json"))
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.95), gridspec_kw={"width_ratios": [1, 1, 1, 1.08]})
    plt.subplots_adjust(wspace=0.5, left=0.07, right=0.99, top=0.8, bottom=0.2)
    # (a) mechanism: where the error of each solver sits
    tr = load("e9_visuals.json")["traces"]
    ax = axes[0]
    S, TI, AA = (np.array(tr[k]) for k in ("Sinkhorn", "TI-Sinkhorn", "AA-TI-Sinkhorn"))
    k = np.arange(1, len(S) + 1)
    ax.plot(k, S[0, 0] * tr["lam"] ** (k - 1), color=MUTED, lw=3, alpha=0.3, solid_capstyle="round")
    ax.plot(k, S[:, 0], color=BLUE, lw=1.3)
    upto = lambda v: v[: int(np.argmax(v < 1e-13)) + 1] if (v < 1e-13).any() else v   # stop at round-off level
    sh, ti = upto(S[:, 1]), upto(TI[:, 0])
    ax.plot(k[:len(sh)], sh, color=BLUE, lw=1.1, ls=(0, (2, 1.2)))
    ax.plot(k[:len(ti)], ti, color=AQUA, lw=1.2)
    ax.plot(np.arange(1, len(AA) + 1), AA.max(1), color=RED, lw=1.8, marker="*", ms=4, markevery=4, mec="white", mew=0.3)
    ax.set_yscale("log"); ax.set_ylim(1e-15, 50); ax.set_xlim(0, 150)
    ax.set_yticks([1, 1e-4, 1e-8, 1e-12])
    ax.text(148, 3.0, "translation $\\propto λ^k$", color=BLUE, fontsize=SMALL, ha="right", va="bottom")
    ax.text(50, 1e-6, "shape", color=BLUE, fontsize=SMALL, ha="left")
    ax.text(60, 1e-11, "TI", color=AQUA, fontsize=SMALL, ha="left", va="center", fontweight="bold")
    ax.text(27, 4e-14, "AA-TI", color=RED, fontsize=SMALL, ha="left", va="center", fontweight="bold")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel("error of $f_k$ (sup-norm)")
    panel(ax, "a", "Where the error sits")
    # (b) sweeps vs tau
    ax, eps = axes[1], 0.01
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
    ax.annotate("", (tau * 1.6, aa), (tau * 1.6, ti), arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.text(tau * 2.0, np.sqrt(ti * aa), f"{ti / aa:.1f}×", color=RED, fontsize=SMALL, va="center", fontweight="bold")
    ax.set_xlim(0.07, 900)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_ylabel("sweeps to $10^{-8}$")
    note(ax, 0.03, 0.97, "∝ τ/ε", color=BLUE, va="top", fontweight="bold")
    panel(ax, "b", f"Sweeps vs. τ (ε = {eps})")
    # (c) Prop. 2
    ax = axes[2]
    d = sw[(sw.solver == "Sinkhorn") & sw.converged]
    for mode, mk, col, lab in (("symmetric", "o", BLUE, "symmetric ($λ^2$)"), ("semi", "^", RED, "VC-UOT ($λ$)")):
        q = d[d["mode"] == mode]
        ax.scatter(q.pred_iters, q.iters, marker=mk, s=7, color=col, alpha=0.75, lw=0.3, edgecolor="white", label=lab)
    lim = [10, 5e4]
    ax.plot(lim, lim, color=MUTED, ls="--", lw=0.8, zorder=0)
    r = np.corrcoef(np.log(d.pred_iters), np.log(d.iters))[0, 1]
    note(ax, 0.97, 0.05, f"$r$ = {r:.3f}", ha="right", va="bottom", size=6.5, color=INK, fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted by Prop. 2")
    ax.set_ylabel("measured sweeps")
    ax.legend(loc="upper left", fontsize=SMALL, handletextpad=0.1, borderaxespad=0.1, markerscale=1.3)
    panel(ax, "c", "Prop. 2 is exact")
    # (d) speed-up of AA-TI over every baseline, all 224 runs
    ax = axes[3]
    p = sw.pivot_table(index=["instance", "eps", "tau", "mode"], columns="solver", values=["iters", "converged"])
    base = [("Sinkhorn", "UOT\nSinkhorn"), ("AA-Sinkhorn", "Anderson,\nno TI"), ("TI-Sinkhorn", "TI-\nSinkhorn")]
    for k, (b_, lab) in enumerate(base):
        r = (p["iters"][b_] / p["iters"]["AA-TI-Sinkhorn"]).to_numpy()
        hit = p["converged"][b_].to_numpy() < 0.5
        y = k + np.random.default_rng(k).uniform(-0.22, 0.22, len(r))
        col = UOT[b_][1]
        ax.scatter(r[~hit], y[~hit], s=4, color=col, alpha=0.5, lw=0)
        ax.scatter(r[hit], y[hit], s=4, facecolor="white", edgecolor=col, lw=0.5, alpha=0.8)
        med = np.median(r)
        ax.plot([med, med], [k - 0.3, k + 0.3], color=INK, lw=1.4)
        ax.text(med, k - 0.32, f"{med:.1f}×" if med < 10 else f"{med:.0f}×", ha="center", va="bottom",
                fontsize=SMALL, color=INK, fontweight="bold")
    r0 = (p["iters"]["Sinkhorn"] / p["iters"]["AA-TI-Sinkhorn"]).max()
    ax.annotate(f"max {r0:,.0f}×", (r0, 0.1), (r0, 0.62), fontsize=SMALL, color=BLUE, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5))
    ax.axvline(1, color=MUTED, lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.6, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
    ax.set_yticks(range(3), [l for _, l in base], fontsize=SMALL)
    ax.set_ylim(2.45, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("speed-up of AA-TI (sweeps)")
    panel(ax, "d", f"Speed-up, all {len(p)} runs")
    hs = [handle(lab, col, mk, ls, ms=6 if "ours" in lab else 4, lw=1.8 if "ours" in lab else 1.3)
          for lab, col, mk, ls in UOT.values()]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.53, 0.905), ncol=4, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.5, borderaxespad=0)
    save(fig, "fig_uot")


# ── Fig. 5: atlas throughput + warm start ───────────────────────────────────────────────────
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


ORGAN_COL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]


def fig_atlas():
    th = load("e7_throughput.json")
    at = pd.read_parquet(RES / "e7_atlas.parquet")
    fig = plt.figure(figsize=(W, 1.95))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1.1, 0.95, 0.95], wspace=0.62, left=0.0, right=0.99,
                          top=0.86, bottom=0.2)
    # (a) the atlas: control cells of all 50 lines on one UMAP, organs labelled in place
    ax = fig.add_subplot(gs[0])
    bare(ax)
    A = load("e9_bio.json")["atlas"]
    xy, organ = np.array(A["xy"]), np.array([A["organ"][ln].replace("CNS/Brain", "Brain") for ln in A["line"]])
    top = pd.Series(organ).value_counts().index[:6]
    cols = dict(zip(top, ORGAN_COL))
    perm = np.random.default_rng(0).permutation(len(xy))
    c = np.array([cols.get(o, "#cfcdc7") for o in organ])
    ax.scatter(xy[perm, 0], xy[perm, 1], c=c[perm], s=0.6, lw=0, alpha=0.85, rasterized=True)
    umap_limits(ax, xy, lo=0.3, hi=99.7, pad=0.03)
    for o in top:   # label each organ at its densest island
        m = organ == o
        lines = pd.Series(np.array(A["line"])[m]).value_counts().index
        q = xy[m][np.array(A["line"])[m] == lines[0]]
        cxy = np.median(q, 0)
        ax.text(cxy[0], cxy[1] + 0.9, o, fontsize=SMALL, color=cols[o], ha="center", va="bottom", fontweight="bold",
                path_effects=[mpl.patheffects.withStroke(linewidth=1.6, foreground="white")])
    n_lines = len(set(A["line"]))
    panel(ax, "a", f"Tahoe-100M: {n_lines} cell lines")
    note(ax, 0.5, -0.02, f"{len(at):,} OT problems · all converged\nin {load('e7_timing.json')['total_time'] / 60:.0f} "
         "GPU-minutes", ha="center", va="top")
    # (b) throughput
    ax = fig.add_subplot(gs[1])
    items = [("POT (CPU)", th["pot_cpu"], MUTED), ("UOT Sinkhorn", th["seq_plain"], BLUE),
             ("TI-Sinkhorn", th["seq_ti"], AQUA), ("AA-TI (ours)", th["seq_aa_ti"], RED),
             ("batched fp64", th["batched_f64"], "#f0a3a2"), ("batched fp32", th["batched_f32"], RED)]
    y = np.arange(len(items))[::-1]
    ms = np.array([v for _, v, _ in items]) * 1e3
    ax.barh(y, ms, color=[c for *_, c in items], height=0.64, lw=0)
    for yi, v in zip(y, ms):
        lab = f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"
        if yi == 0:
            lab += f" ({th['pot_cpu'] / th['batched_f32']:.0f}×)"
        ax.text(v * 1.18, yi, lab, va="center", fontsize=SMALL, color=RED if yi == 0 else INK2,
                fontweight="bold" if yi == 0 else "normal")
    ax.set_yticks(y, [n for n, *_ in items], fontsize=SMALL)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log"); ax.set_xlim(1, 3000)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time per problem (GPU)")
    ax.set_xticks([1, 10, 100, 1000], ["1 ms", "10", "100", "1 s"])
    panel(ax, "b", "Throughput")
    # (c) warm start vs Anderson, as speed-ups over a cold start (same design language as Fig. 4d)
    ax = fig.add_subplot(gs[2])
    rows = [("warm", 0.05, "dpws", BLUE), ("warm", 0.01, "dpws", BLUE),
            ("Anderson", 0.05, "anderson", ORANGE), ("Anderson", 0.01, "anderson", ORANGE)]
    for k, (lab, eps, m, col) in enumerate(rows):
        df = load_e5(eps)
        df = df[df.dose > 0]
        r = (df.cold / df[m]).to_numpy()
        sub = np.random.default_rng(k).choice(len(r), 600, replace=False)
        yy = k + np.random.default_rng(k + 9).uniform(-0.22, 0.22, len(sub))
        ax.scatter(r[sub], yy, s=2.2, color=col, alpha=0.35 if eps == 0.05 else 0.6, lw=0)
        med = np.median(r)
        ax.plot([med, med], [k - 0.3, k + 0.3], color=INK, lw=1.4)
        ax.text(med * (1.0 if med < 2 else 1.0), k - 0.33, f"{med:.2f}×" if med < 2 else f"{med:.1f}×", ha="center",
                va="bottom", fontsize=SMALL, color=INK, fontweight="bold")
    ax.axvline(1, color=MUTED, lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.6, 12)
    ax.set_xticks([1, 3, 10], ["1×", "3×", "10×"])
    ax.set_yticks(range(4), [f"{l}\nε = {e}" for l, e, *_ in rows], fontsize=SMALL, linespacing=1.0)
    ax.set_ylim(3.45, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sweeps saved vs. cold start")
    panel(ax, "c", "Warm start fails")
    # (d) why: oscillation ratio
    ax = fig.add_subplot(gs[3])
    for eps, col, lab in ((0.05, "#9ec5f4", "ε = 0.05"), (0.01, BLUE, "ε = 0.01")):
        df = load_e5(eps)
        df = df[df.dose > 0]
        ratio = df.osc_gap / df.osc_star
        ax.hist(ratio, bins=np.linspace(0.3, 1.7, 36), color=col, alpha=0.85, lw=0, label=lab)
    ax.axvline(1, color=INK, lw=0.7, ls="--")
    ax.set_xlabel(r"$\mathrm{osc}(f^\star_k-f^\star_{k-1})\,/\,\mathrm{osc}(f^\star_k)$")
    ax.set_ylabel("dose steps")
    yl = ax.get_ylim()[1]
    ax.set_ylim(0, yl * 1.42)
    ax.text(1.04, yl * 1.4, "1 = no closer\nthan cold start", fontsize=SMALL, color=INK, va="top", linespacing=1.05)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 0.75), fontsize=SMALL, handlelength=0.9, borderaxespad=0,
              handletextpad=0.4, labelspacing=0.2)
    ax.set_yticks([0, 200, 400])
    panel(ax, "d", "Why: Eq. (4)")
    save(fig, "fig_atlas")


# ── Fig. 6: cases — what the survival scores reveal ──────────────────────────────────────────
MODULES = [("mitosis", ["TOP2A", "MKI67", "CENPF", "ASPM", "TPX2", "SMC4"]),
           ("ribosome\nbiogenesis", ["RPS6", "RPL12", "PTMA", "NOP58", "HSPD1", "WDR43"]),
           ("EGFR /\nadhesion", ["EGFR", "ITGA2", "EFNA5", "PDE4D", "PHLDB2", "IGFBP3"])]
GENE_DRUGS = [("palbociclib", "CDK4/6i"), ("Rapamycin", "mTORi"), ("Trametinib", "MEKi"), ("Aspirin", "NSAID"),
              ("Panobinostat", "HDACi"), ("Homoharringtonine", "transl. i."), ("Dinaciclib", "CDK9i")]
SHORT = {"palbociclib": "Palbo", "Rapamycin": "Rapa", "Trametinib": "Trame", "Aspirin": "Aspirin",
         "Panobinostat": "Panob", "Homoharringtonine": "HHT", "Dinaciclib": "Dinac"}


def drug_table(at):
    t = at[at.dose == at.dose.max()].copy()
    t["eff"] = t.cost / t.groupby("line").cost.transform("median")
    g = t.groupby("drug").agg(rs=("spearman_cycle", "median"), eff=("eff", "median"))
    cls = {d: c for c, ds in CLASSES.items() for d in ds}
    g["cls"] = [cls.get(d) for d in g.index]
    if META.exists():
        g["moa"] = pd.read_parquet(META).set_index("drug")["moa-fine"].reindex(g.index)
    return t, g


def fig_cases():
    e9 = load("e9_visuals.json")
    cx = np.array(e9["control"]["xy"])
    phase = np.array(e9["control"]["phase"])
    at = pd.read_parquet(RES / "e7_atlas.parquet")
    t, g = drug_table(at)
    fig = plt.figure(figsize=(W, 3.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.65], hspace=0.42, left=0.0, right=1.0, top=0.95, bottom=0.1)
    top = outer[0].subgridspec(1, 5, wspace=0.05)
    # (a) cell-cycle phase of the control cells
    ax = fig.add_subplot(top[0])
    bare(ax)
    for ph in ("G1", "S", "G2M"):
        m = phase == ph
        ax.scatter(cx[m, 0], cx[m, 1], color=PHASE[ph], s=4, lw=0, label=ph, zorder={"G1": 1}.get(ph, 2))
    umap_limits(ax, cx, lo=0.5, hi=99.7, pad=0.05)
    ax.legend(loc="upper right", fontsize=SMALL, markerscale=1.6, handletextpad=0.05, borderaxespad=0,
              columnspacing=0.6, borderpad=0, ncol=3)
    panel(ax, "a", "A549 controls")
    note(ax, 0.5, -0.02, "cell-cycle phase\nof 600 DMSO cells", ha="center", va="top", linespacing=1.05)
    cases = [("palbociclib", "CDK4/6 inhibitor"), ("Rapamycin", "mTOR inhibitor"), ("Panobinostat", "HDAC inhibitor"),
             ("Homoharringtonine", "translation inhibitor")]
    norm = mpl.colors.TwoSlopeNorm(vcenter=1.0, vmin=0.7, vmax=1.3)
    for k, (name, cls) in enumerate(cases):
        dd = e9["drugs"][name]
        rel = np.array(dd["vc_out"]) / dd["rho"]
        ax = fig.add_subplot(top[k + 1])
        bare(ax)
        o = np.argsort(np.abs(rel - 1))
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=rel[o], cmap=REL, norm=norm, s=4, lw=0)
        umap_limits(ax, cx, lo=0.5, hi=99.7, pad=0.05)
        panel(ax, "bcde"[k], clean_drug(name))
        rs = dd["spearman_cycle"]
        note(ax, 0.5, -0.02, f"{cls}\n$r_s$(survival, cycle) = {rs:+.2f}", ha="center", va="top",
             color=RED if rs < 0 else BLUE, linespacing=1.05)
    cax = fig.add_axes([0.985, 0.74, 0.007, 0.16])
    cb = fig.colorbar(sc, cax=cax, extend="both")
    thin_cbar(cb, "survival $s_i/ρ$", [0.7, 1, 1.3])
    bot = outer[1].subgridspec(1, 3, width_ratios=[0.8, 1.0, 1.3], wspace=0.5)
    # (f) gene programmes of the cells each drug kills or spares: genes x drugs, one header row per programme
    bio = load("e9_bio.json")["genes"]
    R = pd.DataFrame(bio["r"], index=bio["genes"], columns=bio["drugs"])
    genes = [gn for _, gs_ in MODULES for gn in gs_]
    M = R.loc[genes, [d for d, _ in GENE_DRUGS]].to_numpy()
    ax = fig.add_subplot(bot[0])
    gap = np.repeat(np.arange(len(MODULES)), [len(gs_) for _, gs_ in MODULES])
    ys = np.arange(len(genes)) + (gap + 1) * 1.35
    gnorm = mpl.colors.TwoSlopeNorm(vcenter=0, vmin=-0.5, vmax=0.5)
    for i, yv in enumerate(ys):
        for j in range(M.shape[1]):
            ax.add_patch(mpl.patches.Rectangle((j - 0.47, yv - 0.47), 0.94, 0.94, color=REL(gnorm(M[i, j])), lw=0))
    for (mname, _), y0 in zip(MODULES, [ys[gap == k] for k in range(len(MODULES))]):
        ax.text(-0.5, y0[0] - 0.7, mname.replace("\n", " "), ha="left", va="bottom", fontsize=SMALL, color=INK,
                fontweight="bold")
    ax.set_xlim(-0.5, M.shape[1] - 0.5); ax.set_ylim(ys[-1] + 0.6, ys[0] - 1.9)
    ax.set_yticks(ys, genes, fontsize=5.5, fontstyle="italic")
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(GENE_DRUGS)), [SHORT[d] for d, _ in GENE_DRUGS], rotation=90, fontsize=SMALL)
    ax.tick_params(length=0, pad=1.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.add_patch(mpl.patches.Rectangle((2.5, ys[0] - 0.55), 1, ys[-1] - ys[0] + 1.1, fc="none", ec=INK2,
                                       lw=0.6, ls=(0, (2, 1))))   # the inert control
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y0, pos.width, pos.height - 0.085])   # room for the drug names under the title
    fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.0105, "(f) Genes of killed vs. spared cells", ha="center",
             va="baseline", fontsize=7.2, color=INK)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.035, pos.width, 0.013])
    cb = fig.colorbar(mpl.cm.ScalarMappable(gnorm, REL), cax=cax, orientation="horizontal", extend="both")
    thin_cbar(cb, "Spearman(gene, survival)", [-0.5, 0, 0.5])
    # (g) consistency across 50 cell lines, by drug class
    ax = fig.add_subplot(bot[1])
    base = t[~t.drug.isin(sum(CLASSES.values(), []))].spearman_cycle.median()
    names = list(CLASSES)
    for k, name in enumerate(names):
        v = t[t.drug.isin(CLASSES[name])].spearman_cycle.dropna().to_numpy()
        col = CLASS_COL[name]
        y = k + np.random.default_rng(k).uniform(-0.22, 0.22, len(v))
        ax.scatter(v, y, s=1.4, color=col, alpha=0.4, lw=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [k, k], color=col, lw=3.4, solid_capstyle="butt", alpha=0.95)
        ax.plot(med, k, marker="|", ms=7, mew=1.6, color=INK)
    ax.axvline(base, color=INK2, lw=0.7, ls="--")
    ax.set_yticks(range(len(names)), names, fontsize=SMALL)
    for lab, name in zip(ax.get_yticklabels(), names):
        lab.set_color(CLASS_COL[name] if name != "inert (NSAIDs)" else INK2)
    ax.set_ylim(len(names) - 0.45, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.7, 0.7)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xlabel("$r_s$(survival, cell cycle)\n← cycling cells die    spared →", linespacing=1.15)
    panel(ax, "g", "Every line × drug, by class")
    # (h) drug map: every drug of the atlas, placed by what VC-UOT says about it (colours as in (g))
    ax = fig.add_subplot(bot[2])
    rest = g[g.cls.isna()]
    ax.scatter(rest.rs, rest.eff, s=3, color="#cfcdc7", lw=0, zorder=1)
    for name in names:
        q = g[g.cls == name]
        ax.scatter(q.rs, q.eff, s=12, color=CLASS_COL[name], lw=0.4, edgecolor="white", zorder=3)
    lab = {"Homoharringtonine": ("HHT", -5, 0), "Harringtonine": ("", 0, 0), "Dinaciclib": ("Dinaciclib", 5, 0),
           "Bortezomib": ("Bortezomib", -5, 0), "Panobinostat": ("Panobinostat", 5, -4),
           "Digitoxin": ("Digitoxin", 5, 3), "Sapanisertib": ("Sapanisertib", 0, 7), "Dabrafenib": ("Dabrafenib", -5, 0),
           "Aspirin": ("Aspirin", 4, -7)}
    for d_, (txt, dx, dy) in lab.items():
        if d_ in g.index and txt:
            x_, y_ = g.loc[d_, ["rs", "eff"]]
            ax.annotate(txt, (x_, y_), textcoords="offset points", xytext=(dx, dy), fontsize=5.6, color=INK2,
                        ha="right" if dx < 0 else ("left" if dx > 0 else "center"), va="center")
    ax.axvline(0, color=MUTED, lw=0.6, ls="--", zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([1, 1.25, 1.5, 2], ["1", "1.25", "1.5", "2"])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(-0.5, 0.48); ax.set_ylim(0.93, 2.15)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xlabel("median $r_s$ over 50 lines\n← cycling cells die    spared →", linespacing=1.15)
    ax.set_ylabel("OT effect (× line median)")
    note(ax, 0.03, 0.97, "grey: other\ndrugs", color=MUTED, va="top", linespacing=1.05)
    panel(ax, "h", f"Drug map: all {len(g)} Tahoe drugs")
    save(fig, "fig_cases")


FIGS = {"concept": fig_concept, "landscape": fig_landscape, "balanced": fig_balanced, "uot": fig_uot,
        "atlas": fig_atlas, "cases": fig_cases}

if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401  (used via mpl.patheffects)
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
