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
VSEQ = ["#f5f4fd", "#dcd8fa", "#b8b0f2", "#9285e8", "#6f5fdc", "#5443bf", "#3d2f93", "#271d63"]
SEQ = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "legend.frameon": False, "axes.titleweight": "normal",
    "axes.titlelocation": "center", "axes.titlepad": 3.5, "axes.titlecolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300,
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


def panel(ax, letter, title, **kw):
    """CS-venue panel title: '(a) Title', regular weight, centred."""
    ax.set_title(f"({letter}) {title}", **kw)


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
                           "Rapamycin", "Sapanisertib", "Temsirolimus"], RED),
    "MEK / RAS / RAF": (["Adagrasib", "Binimetinib", "Cobimetinib", "Dabrafenib", "Encorafenib", "RMC-6236",
                         "Temuterkib", "Trametinib", "Vemurafenib"], RED),
    "CDK4/6": (["Abemaciclib", "Ribociclib", "palbociclib"], RED),
    "inert (NSAIDs, …)": (["Allantoin", "Aspirin", "Celecoxib", "Citalopram (hydrobromide)", "Meloxicam", "Naproxen"], MUTED),
    "proteasome": (["Bortezomib", "Ixazomib"], BLUE),
    "HDAC": (["Belinostat", "Panobinostat", "Tucidinostat"], BLUE),
    "translation": (["Harringtonine", "Homoharringtonine"], BLUE),
    "cardiac glycoside": (["Digitoxin", "Ouabain (Octahydrate)"], BLUE),
}


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


SURV = mpl.colors.LinearSegmentedColormap.from_list("surv", ["#ebeae6", "#b9d4f4", "#5b9be6", "#1d5fb4", "#0d366b"])
PHASE = {"G1": "#c9c7c1", "S": AQUA, "G2M": VIOLET}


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
    fig = plt.figure(figsize=(W, 2.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.78, 1, 1, 1, 1.02], wspace=0.08, left=0, right=1, bottom=0.21, top=0.9)
    # (a) the experiment
    ax = fig.add_subplot(gs[0])
    bare(ax)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.3); ax.set_aspect("equal", adjustable="datalim")
    dish(ax, 0.5, 1.0, 0.27, 28, 0, BLUE, 1)
    dish(ax, 0.5, 0.3, 0.27, 3, 25, ORANGE, 2)
    ax.annotate("", (0.5, 0.6), (0.5, 0.71), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=7))
    ax.text(0.57, 0.655, "dinaciclib\n5 µM, 24 h", fontsize=5.4, color=INK, va="center")
    ax.text(0.5, 1.3, "control (DMSO)", fontsize=5.8, color=INK, ha="center", va="bottom")
    ax.text(0.5, -0.0, f"treated: only ρ = {rho:.0%}\nof the cells remain", fontsize=5.8, color=INK, ha="center", va="top")
    panel(ax, "a", "Experiment", pad=10)
    # (b-d) three formulations on the same cells
    lnorm = mpl.colors.LogNorm(vmin=0.03, vmax=1.0)
    pick = np.random.default_rng(5).choice(len(cx), 40, replace=False)
    lo, hi = d["sym_in_range"]
    verdict = {"bal": ("✗", f"no cell dies; treated\ncells inflated {d['bal_in'][0]:.0f}×", INK2),
               "sym": ("✗", f"moves {d['sym_mass']:.2f} ≠ ρ; treated\ncells inflated {lo:.1f}–{hi:.1f}×", INK2),
               "vc": ("✓", f"moves exactly ρ = {rho:.2f};\nreveals which cells died", GREEN)}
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
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=sv[o], cmap=SURV, norm=lnorm, s=3.6, lw=0, zorder=2)
        ax.scatter(ty[:, 0], ty[:, 1], s=3.2 * np.clip(r, 0.3, 9), color=ORANGE, alpha=0.55, lw=0.25,
                   edgecolor="white", zorder=3)
        ax.set_xlim(cx[:, 0].min() - 0.15, max(cx[:, 0].max(), ty[:, 0].max()) + 0.35)
        ax.set_ylim(min(cx[:, 1].min(), ty[:, 1].min()) - 0.2, max(cx[:, 1].max(), ty[:, 1].max()) + 0.25)
        panel(ax, L, title, fontweight="bold" if key == "vc" else "normal", pad=10)
        mk, msg, col = verdict[key]
        ax.text(0.5, 1.0, mk, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=col,
                fontweight="bold")
        note(ax, 0.5, -0.03, msg, ha="center", va="top", size=5.6, color=INK if key == "vc" else INK2,
             fontweight="bold" if key == "vc" else "normal")
    # shared encodings under (b-d)
    cax = fig.add_axes([0.2, 0.035, 0.17, 0.02])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0.03, 0.1, 0.3, 1], labels=["0.03", "0.1", "0.3", "1"])
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cax.set_title("control cell: survival $s_i$", fontsize=5.4, color=INK2, pad=2)
    hs = [Line2D([], [], ls="none", marker="o", ms=np.sqrt(3.2 * m), color=ORANGE, alpha=0.7, mec="white", mew=0.25)
          for m in (1, 3, 9)]
    fig.legend(hs, ["1×", "3×", "9×"], loc="lower left", bbox_to_anchor=(0.43, -0.002), ncol=3, fontsize=5.2,
               handletextpad=0.1, columnspacing=0.8, title="treated cell: mass explained (true: 1×)",
               title_fontsize=5.4, borderaxespad=0)
    # (e) across all conditions
    ax = fig.add_subplot(gs[4])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.05, pos.y0 + 0.04, pos.width * 0.8, pos.height - 0.04])
    ax.set_anchor("N")
    mass = pd.DataFrame(load("e6_mass.json"))
    x = np.linspace(0.1, 1.75, 100)
    ax.plot(x, x, color=INK2, lw=0.7, ls="--", zorder=0)
    ax.plot(x, np.ones_like(x), color=MUTED, lw=1.6, zorder=1)
    for mode, mk, col in (("symmetric", "o", BLUE), ("semi", "^", RED)):
        q = mass[mass["mode"] == mode]
        ax.scatter(q.rho, q.mass, s=4.5, marker=mk, color=col, alpha=0.55, lw=0, zorder=2)
    ax.text(0.15, 1.07, "balanced = 1", fontsize=5.4, color=INK2, ha="left", va="bottom")
    ax.text(1.75, 0.5, "symmetric\n≈ √ρ", fontsize=5.4, color=BLUE, ha="right", va="top")
    ax.text(0.2, 1.62, "VC-UOT = ρ", fontsize=5.6, color=RED, ha="left", va="center", fontweight="bold")
    note(ax, 0.5, -0.34, "539 sci-Plex3 conditions", ha="center", va="top", size=5.4)
    ax.set_xlim(0.1, 1.8); ax.set_ylim(0, 1.8)
    ax.set_xticks([0.5, 1, 1.5]); ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_aspect("equal")
    ax.set_xlabel("measured viability ρ", labelpad=1)
    ax.set_ylabel("transported mass", labelpad=1)
    panel(ax, "e", "Mass vs. viability", pad=10)
    save(fig, "fig_concept")


# ── Fig. 5: cases — what the survival scores reveal ──────────────────────────────────────────
MODULES = [("mitosis", ["TOP2A", "MKI67", "CENPF", "ASPM", "TPX2", "SMC4"]),
           ("ribosome biogenesis", ["RPS6", "RPL12", "PTMA", "NOP58", "HSPD1", "WDR43"]),
           ("EGFR / adhesion", ["EGFR", "ITGA2", "EFNA5", "PDE4D", "PHLDB2", "IGFBP3"])]
GENE_DRUGS = [("palbociclib", "CDK4/6i"), ("Trametinib", "MEKi"), ("Rapamycin", "mTORi"), ("Aspirin", "NSAID"),
              ("Panobinostat", "HDACi"), ("Homoharringtonine", "translation i."), ("Dinaciclib", "CDK1/2/5/9i")]


def fig_cases():
    e9 = load("e9_visuals.json")
    cx = np.array(e9["control"]["xy"])
    phase = np.array(e9["control"]["phase"])
    at = pd.read_parquet(RES / "e7_atlas.parquet")
    fig = plt.figure(figsize=(W, 4.35))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.12, 0.78, 1.25], hspace=0.62, left=0.0, right=1.0, top=0.96, bottom=0.07)
    top = outer[0].subgridspec(1, 5, wspace=0.06)
    # (a) cell-cycle phase of the control cells
    ax = fig.add_subplot(top[0])
    bare(ax)
    for ph in ("G1", "S", "G2M"):
        m = phase == ph
        ax.scatter(cx[m, 0], cx[m, 1], color=PHASE[ph], s=3.6, lw=0, label=ph, zorder={"G1": 1}.get(ph, 2))
    ax.legend(loc="upper right", fontsize=5.2, markerscale=1.6, handletextpad=0.1, borderaxespad=0, labelspacing=0.2)
    panel(ax, "a", "A549 controls")
    note(ax, 0.5, -0.02, "cell-cycle phase\n(600 DMSO cells)", ha="center", va="top", size=5.6)
    cases = [("palbociclib", "CDK4/6 inhibitor"), ("Rapamycin", "mTOR inhibitor"), ("Panobinostat", "HDAC inhibitor"),
             ("Homoharringtonine", "translation inhibitor")]
    norm = mpl.colors.TwoSlopeNorm(vcenter=1.0, vmin=0.7, vmax=1.3)
    for k, (name, cls) in enumerate(cases):
        dd = e9["drugs"][name]
        rel = np.array(dd["vc_out"]) / dd["rho"]
        ax = fig.add_subplot(top[k + 1])
        bare(ax)
        o = np.argsort(np.abs(rel - 1))
        sc = ax.scatter(cx[o, 0], cx[o, 1], c=rel[o], cmap=REL, norm=norm, s=3.6, lw=0)
        panel(ax, "bcde"[k], {"Homoharringtonine": "Homoharringtonine"}.get(name, clean_drug(name)))
        note(ax, 0.5, -0.02, f"{cls}\n$r_s$(survival, cycle) = {dd['spearman_cycle']:+.2f}", ha="center", va="top",
             size=5.4, color=INK2)
    cax = fig.add_axes([0.985, 0.8, 0.007, 0.13])
    cb = fig.colorbar(sc, cax=cax, extend="both")
    cb.set_ticks([0.7, 1, 1.3])
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cb.set_label("survival $s_i/ρ$", fontsize=5.4, color=INK2, labelpad=1)
    # (f) gene programmes of the cells each drug kills or spares
    bio = load("e9_bio.json")["genes"]
    R = pd.DataFrame(bio["r"], index=bio["genes"], columns=bio["drugs"])
    genes = [g for _, gs_ in MODULES for g in gs_]
    M = R.loc[genes, [d for d, _ in GENE_DRUGS]].T.to_numpy()
    ax = fig.add_subplot(outer[1])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.17, pos.y0, pos.width * 0.7, pos.height])
    gap = np.repeat(np.arange(len(MODULES)), [len(g) for _, g in MODULES])
    xs = np.arange(len(genes)) + gap * 0.6
    gnorm = mpl.colors.TwoSlopeNorm(vcenter=0, vmin=-0.5, vmax=0.5)
    for j, x in enumerate(xs):
        for i in range(M.shape[0]):
            ax.add_patch(mpl.patches.Rectangle((x - 0.46, i - 0.46), 0.92, 0.92, color=REL(gnorm(M[i, j])), lw=0))
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6); ax.set_ylim(M.shape[0] - 0.5, -0.5)
    ax.set_xticks(xs, genes, rotation=90, fontsize=5.0, fontstyle="italic")
    ax.set_yticks(range(len(GENE_DRUGS)), [f"{clean_drug(d)}  ({c})" if d != "Homoharringtonine" else f"HHT  ({c})"
                                           for d, c in GENE_DRUGS], fontsize=5.2)
    ax.tick_params(length=0, pad=1.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for (mname, gs_), x0 in zip(MODULES, [xs[gap == k] for k in range(len(MODULES))]):
        ax.plot([x0[0] - 0.4, x0[-1] + 0.4], [-0.85, -0.85], color=INK2, lw=0.7, clip_on=False)
        ax.text(x0.mean(), -1.05, mname, ha="center", va="bottom", fontsize=5.6, color=INK)
    panel(ax, "f", "Gene programmes of the cells each drug kills (red) or spares (blue)", pad=12)
    cax = fig.add_axes([pos.x0 + 0.17 + pos.width * 0.7 + 0.015, pos.y0 + 0.01, 0.007, pos.height * 0.85])
    cb = fig.colorbar(mpl.cm.ScalarMappable(gnorm, REL), cax=cax, extend="both")
    cb.set_ticks([-0.5, 0, 0.5])
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cb.set_label("Spearman(gene, $s_i$)", fontsize=5.2, color=INK2, labelpad=1)
    bot = outer[2].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.72)
    # (f) consistency across 50 cell lines
    ax = fig.add_subplot(bot[0])
    t = at[at.dose == at.dose.max()]
    base = t[~t.drug.isin(sum((v[0] for v in CLASSES.values()), []))].spearman_cycle.median()
    names = list(CLASSES)
    for k, name in enumerate(names):
        drugs, col = CLASSES[name]
        v = t[t.drug.isin(drugs)].spearman_cycle.dropna().to_numpy()
        if col != MUTED:   # colour by the measured direction, not the prior expectation
            col = RED if np.median(v) < base else BLUE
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
    panel(ax, "g", "Cell-cycle link across 50 cell lines")
    # (g) atlas response map
    ax = fig.add_subplot(bot[1])
    top5 = t.copy()
    top5["eff"] = top5.cost / top5.groupby("line").cost.transform("median")
    piv = top5.pivot_table(index="drug", columns="line", values="eff")
    med = piv.median(axis=1).sort_values(ascending=False)
    rows = list(med.index[:12]) + list(med.index[-3:])
    piv = piv.loc[rows, piv.loc[rows[:12]].mean().sort_values(ascending=False).index]
    vals = np.insert(piv.to_numpy().copy(), 12, np.nan, axis=0)
    cm = mpl.colors.LinearSegmentedColormap.from_list("v", VSEQ)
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
    panel(ax, "h", "Strongest responses, 5 µM")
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
    for name, va in (("Network simplex (EMD)", "bottom"), ("Anderson-Sinkhorn", "top")):
        q = e4[(e4.solver == name) & e4.converged].sort_values("n").iloc[-1]
        ax.text(q.n * 1.25, q.time, f"{q.time:.1f} s" if q.time < 10 else f"{q.time:.0f} s", fontsize=5.2,
                color=style_of(name)[1], va="center", fontweight="bold")
    ax.set_xlim(180, 60000)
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
    top_legend(fig, hs, ncol=5, y=0.935)
    save(fig, "fig_balanced")


# ── Fig. 3: unbalanced OT ───────────────────────────────────────────────────────────────────
def fig_uot():
    sw = pd.DataFrame(load("e6_sweep.json"))
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    plt.subplots_adjust(wspace=0.6)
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
        ax.annotate("", (tau * 1.6, aa), (tau * 1.6, ti), arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
        ax.text(tau * 2.0, np.sqrt(ti * aa), f"{ti / aa:.1f}×", color=RED, fontsize=5.8, va="center", fontweight="bold")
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
    # (d) speed-up of AA-TI over every baseline, all 224 runs
    ax = axes[3]
    p = sw.pivot_table(index=["instance", "eps", "tau", "mode"], columns="solver", values=["iters", "converged"])
    base = [("Sinkhorn", "UOT\nSinkhorn"), ("AA-Sinkhorn", "Anderson,\nno TI"), ("TI-Sinkhorn", "TI-\nSinkhorn")]
    for k, (b_, lab) in enumerate(base):
        r = (p["iters"][b_] / p["iters"]["AA-TI-Sinkhorn"]).to_numpy()
        hit = p["converged"][b_].to_numpy() < 0.5
        y = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(r))
        col = UOT[b_][1]
        ax.scatter(r[~hit], y[~hit], s=4, color=col, alpha=0.5, lw=0)
        ax.scatter(r[hit], y[hit], s=4, facecolor="white", edgecolor=col, lw=0.5, alpha=0.8)
        med = np.median(r)
        ax.plot([med, med], [k - 0.33, k + 0.33], color=INK, lw=1.4)
        ax.text(med, k - 0.38, f"{med:.1f}×" if med < 10 else f"{med:.0f}×", ha="center", va="bottom", fontsize=5.6,
                color=INK, fontweight="bold")
    r0 = (p["iters"]["Sinkhorn"] / p["iters"]["AA-TI-Sinkhorn"]).max()
    ax.text(r0 * 1.3, 0.36, f"max\n{r0:,.0f}×", fontsize=5.2, color=BLUE, ha="right", va="top")
    ax.axvline(1, color=MUTED, lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.6, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
    ax.set_yticks(range(3), [l for _, l in base], fontsize=5.6)
    ax.set_ylim(2.55, -0.75)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("speed-up of AA-TI (sweeps)")
    note(ax, 0.98, 0.03, "hollow: baseline\nhit budget", ha="right", va="bottom", size=5.0)
    panel(ax, "d", f"Speed-up, {len(p)} runs")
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
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1.45, 1.2, 0.95, 1]})
    plt.subplots_adjust(wspace=0.72)
    # (a) the atlas: control cells of all 50 lines on one UMAP, coloured by organ
    ax = axes[0]
    bare(ax)
    A = load("e9_bio.json")["atlas"]
    xy, organ = np.array(A["xy"]), np.array([A["organ"][ln] for ln in A["line"]])
    top = pd.Series(organ).value_counts().index[:5]
    cols = dict(zip(top, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)))
    perm = np.random.default_rng(0).permutation(len(xy))
    c = np.array([cols.get(o, "#c9c7c1") for o in organ])
    ax.scatter(xy[perm, 0], xy[perm, 1], c=c[perm], s=0.5, lw=0, alpha=0.8, rasterized=True)
    for o in list(top) + ["other"]:
        ax.scatter([], [], color=cols.get(o, "#c9c7c1"), s=6, label=o.replace("CNS/Brain", "Brain"))
    ax.set_xlim(xy[:, 0].min() - 0.1, xy[:, 0].max() + 2.6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.0), fontsize=5.0, handletextpad=0.05, borderaxespad=0,
              labelspacing=0.25)
    note(ax, 0.5, -0.03, f"{len(set(A['line']))} lines · {len(at):,} OT problems\nall converged in "
         f"{load('e7_timing.json')['total_time'] / 60:.0f} GPU-min", ha="center", va="top", size=5.4)
    panel(ax, "a", "Tahoe-100M atlas")
    # (b) throughput
    ax = axes[1]
    items = [("POT (CPU)", th["pot_cpu"], MUTED), ("Sinkhorn", th["seq_plain"], BLUE),
             ("TI-Sinkhorn", th["seq_ti"], AQUA), ("AA-TI (ours)", th["seq_aa_ti"], RED),
             ("batched fp64", th["batched_f64"], "#f0a3a2"), ("batched fp32", th["batched_f32"], RED)]
    y = np.arange(len(items))[::-1]
    ms = np.array([v for _, v, _ in items]) * 1e3
    ax.barh(y, ms, color=[c for *_, c in items], height=0.62, lw=0)
    for yi, v in zip(y, ms):
        lab = f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"
        if yi == 0:
            lab += f"  ({th['pot_cpu'] / th['batched_f32']:.0f}×)"
        ax.text(v * 1.18, yi, lab, va="center", fontsize=5.4, color=RED if yi == 0 else INK2,
                fontweight="bold" if yi == 0 else "normal")
    ax.set_yticks(y, [n for n, *_ in items], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log"); ax.set_xlim(1, 3000)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time per problem")
    ax.set_xticks([1, 10, 100, 1000], ["1 ms", "10", "100", "1 s"])
    panel(ax, "b", "Throughput")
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
    ax.legend(loc="upper right", bbox_to_anchor=(1.03, 0.8), fontsize=5.2, handlelength=1, borderaxespad=0)
    panel(ax, "d", "Why: Eq. (4)")
    save(fig, "fig_atlas")


FIGS = {"concept": fig_concept, "cases": fig_cases, "balanced": fig_balanced, "uot": fig_uot, "atlas": fig_atlas}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
