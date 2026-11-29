"""Animated README banner: UOT Sinkhorn crawling down the flat valley of the VC-UOT dual (left) and the
error race of UOT Sinkhorn, TI-Sinkhorn and AA-TI on a real sci-Plex3 problem (right, Fig. 3b data).

Usage:  python experiments/make_readme_gif.py   ->  figures/readme_race.gif
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from make_figures import FIG, INK, INK2, RES

BLUE, GREEN, RED = "#1d4f9c", "#0b9e6f", "#e34948"
mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8985", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def landscape(ax):
    tau, eps, rho = 1.0, 0.05, 0.4
    D = lambda u, v: -tau * rho * np.exp(-u / tau) + rho * v - eps * rho * np.exp((u + v) / eps)
    lim = (-0.45, 2.05)
    U, V = np.meshgrid(np.linspace(*lim, 400), np.linspace(-lim[1], -lim[0], 400))
    G = np.log10(np.maximum(D(0.0, 0.0) - D(U, V), 1e-6))
    steep = (U + V)[..., None] > 0
    tt = np.where(steep, np.clip((G[..., None] + 3) / 16, 0, 1) ** 0.75, np.clip((G[..., None] + 3) / 6.5, 0, 1) ** 0.9)
    tone = np.where(steep, np.array(mpl.colors.to_rgb("#f06a4f")), np.array(mpl.colors.to_rgb("#7b6cf0")))
    ax.imshow(1 - tt * 0.78 * (1 - tone), extent=(lim[0], lim[1], -lim[1], -lim[0]), origin="lower", aspect="auto")
    ax.contour(U, V, G, levels=np.linspace(-3, 3, 13), colors="white", linewidths=0.6, alpha=0.85)
    ax.set_xlim(*lim); ax.set_ylim(-lim[1], -lim[0])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("shift of $f$ (control)", fontsize=9); ax.set_ylabel("shift of $g$ (treated)", fontsize=9)
    ax.plot(0, 0, marker="*", ms=16, color="white", mec=INK, mew=0.8, zorder=7)
    lam = tau / (tau + eps)
    u, v, path = 1.75, -0.7, [(1.75, -0.7)]
    for _ in range(80):
        v = -u; path.append((u, v))
        u = -lam * v; path.append((u, v))
    return np.array(path)


def main():
    tr = json.load(open(RES / "e9_visuals.json"))["traces"]
    S = np.array(tr["Sinkhorn"]).max(1)
    TI = np.array(tr["TI-Sinkhorn"]).max(1)
    AA = np.array(tr["AA-TI-Sinkhorn"]).max(1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.28),
                                 dpi=100)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.15)
    path = landscape(a1)
    a1.set_title("The dual of VC-UOT: a flat valley", loc="left", fontsize=10, color=INK)
    halo = [mpl.patheffects.withStroke(linewidth=3.5, foreground="white")]
    (sk,) = a1.plot([], [], color=BLUE, lw=1.4, path_effects=halo, zorder=4)
    (skd,) = a1.plot([], [], ls="none", marker="o", ms=8, color=BLUE, mec="white", mew=1.2, zorder=8)
    (ti,) = a1.plot([], [], color=GREEN, lw=2.6, path_effects=halo, zorder=5)
    a1.text(0.97, 0.95, "", transform=a1.transAxes)
    lab = a1.text(0.97, 0.93, "", transform=a1.transAxes, ha="right", va="top", fontsize=9, color=BLUE, fontweight="bold")
    a2.set_yscale("log"); a2.set_xlim(0, 150); a2.set_ylim(1e-14, 30)
    a2.set_xlabel("sweep", fontsize=9); a2.set_ylabel("error of the dual potential", fontsize=9)
    a2.set_title("Real sci-Plex3 problem (τ = 10, ε = 0.05)", loc="left", fontsize=10, color=INK)
    a2.grid(True, color="#e4e3df", lw=0.6)
    lines = {k: a2.plot([], [], color=c, lw=lw, label=l)[0] for k, c, lw, l in
             (("S", BLUE, 1.8, "UOT Sinkhorn"), ("TI", GREEN, 1.8, "TI-Sinkhorn"), ("AA", RED, 2.6, "AA-TI (ours)"))}
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False, fontsize=9, handlelength=1.6)
    done = a2.text(0.97, 0.06, "", transform=a2.transAxes, ha="right", fontsize=9.5, color=RED, fontweight="bold")
    frames = list(range(1, 151, 2)) + [150] * 15
    t = np.linspace(0, 1, 40)[:, None]                 # TI: one vertical g-step, then one translation jump
    P0, P1, P2 = np.array([1.75, -1.75]), np.array([0.25, -1.75]), np.array([0.0, 0.0])
    TIPATH = np.vstack([[1.75, -0.7], (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2])
    a1.text(0.3, -1.95, "TI-Sinkhorn: 1 step", color=GREEN, fontsize=9, fontweight="bold")

    def upd(k):
        p = path[: 2 * min(k, 30) + 1]
        sk.set_data(p[:, 0], p[:, 1]); skd.set_data([p[-1, 0]], [p[-1, 1]])
        ti.set_data(*(TIPATH.T if k >= 1 else ([], [])))
        lab.set_text(f"Sinkhorn: sweep {min(k, 30)}" + (", still far" if k >= 30 else ""))
        x = np.arange(1, k + 1)
        lines["S"].set_data(x, S[:k])
        n = min(k, int(np.argmax(TI < 1e-13)) + 1 if (TI < 1e-13).any() else k); lines["TI"].set_data(x[:n], TI[:n])
        n = min(k, len(AA)); lines["AA"].set_data(x[:n], AA[:n])
        done.set_text(f"AA-TI: converged in {len(AA)} sweeps" if k >= len(AA) else "")
        return [sk, skd, ti, lab, done, *lines.values()]

    FuncAnimation(fig, upd, frames=frames, blit=False).save(FIG / "readme_race.gif", writer=PillowWriter(fps=12), dpi=100)
    print("wrote", FIG / "readme_race.gif")


if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401
    main()
