<div align="center">

# Who Dies Under a Drug?

**Viability-constrained unbalanced optimal transport and fast Sinkhorn solvers for single-cell perturbation atlases**

<a href="https://anya-rb-chen.github.io/Cell-OT-Solvers/"><img src="https://img.shields.io/badge/%E2%96%B6%20%20OPEN%20THE%20LIVE%20DEMO-runs%20in%20your%20browser-e34948?style=for-the-badge" alt="Open the live demo" height="38"></a>

[![Data](https://img.shields.io/badge/data-release%20v1-2a78d6?style=flat-square)](https://github.com/Anya-RB-Chen/Cell-OT-Solvers/releases/tag/data-v1)
![Python](https://img.shields.io/badge/python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-10%20passed-1baf7a?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-8a8985?style=flat-square)](LICENSE)

<a href="https://anya-rb-chen.github.io/Cell-OT-Solvers/"><img src="figures/readme_race.gif" width="92%" alt="UOT Sinkhorn crawls down a flat valley of the dual; AA-TI converges in 22 sweeps"></a>

<sub>Left: the dual of unbalanced OT has a flat valley that Sinkhorn crawls along. TI-Sinkhorn jumps along it in one step.
Right: on real cells, our <b>AA-TI</b> converges in 22 sweeps, while plain Sinkhorn has barely moved.<br>
▶ <a href="https://anya-rb-chen.github.io/Cell-OT-Solvers/"><b>Play with it yourself in the live demo</b></a></sub>

</div>

---

A single-cell drug screen sequences **control** cells and **treated** cells, never the same cell twice. Asking *where did the drug move each cell, and which cells did it kill?* is an **optimal transport** problem: one per drug × dose × cell line, **56,877** of them for the Tahoe-100M atlas. This repository contains the formulation, the theory, 15 solvers, and a GPU pipeline that solves the whole atlas in **20 seconds**.

<table>
<tr>
<td align="center" width="25%"><h2>exactly&nbsp;ρ</h2>mass moved by VC-UOT<br><sub>symmetric UOT: at most ≈ √ρ</sub></td>
<td align="center" width="25%"><h2>r = 0.999</h2>Prop. 2 predicts the<br>sweeps of UOT Sinkhorn</td>
<td align="center" width="25%"><h2>23× · 1,520×</h2>fewer sweeps than UOT Sinkhorn<br><sub>median · best case</sub></td>
<td align="center" width="25%"><h2>20 s</h2>for all 55,349 Tahoe-100M<br>problems on one GPU</td>
</tr>
</table>

## 🎮 Interactive demo: [anya-rb-chen.github.io/Cell-OT-Solvers](https://anya-rb-chen.github.io/Cell-OT-Solvers/)

<p align="center"><a href="https://anya-rb-chen.github.io/Cell-OT-Solvers/"><img src="figures/demo_preview.png" width="95%" alt="Live demo: who survives the drug, Sinkhorn vs. AA-TI on the dual, survival under each dose"></a></p>

No install, nothing to download: every solver runs live in your browser on real Tahoe-100M cells.

| | Try this |
|---|---|
| ⚖️ **Who survives?** | Switch between balanced OT, symmetric UOT and VC-UOT and watch which cells die and how much mass moves. |
| 🏔️ **The dual valley** | Drag the marginal penalty τ: Sinkhorn's staircase grows to tens of thousands of steps, TI-Sinkhorn still takes one. |
| 🏁 **Solver race** | Sinkhorn, TI-Sinkhorn and AA-TI race on the same problem, against the sweep count Prop. 2 predicts. |
| 🧬 **Drug mechanisms** | Step through doses of six drugs, and explore all 379 Tahoe-100M drugs on one map. |
| ✋ **Sandbox** | Drag two point clouds around and watch the transport plan and survival scores update every sweep. |

## 💡 The idea in one picture

<p align="center"><img src="figures/fig_concept.png" width="95%" alt="Balanced OT, symmetric UOT and VC-UOT on Tahoe-100M A549 cells under dinaciclib"></p>

Under dinaciclib only **ρ = 11 %** of A549 cells survive.
**Balanced OT** keeps every cell alive and inflates each treated cell 9×.
**Symmetric UOT** moves the wrong amount of mass.
**VC-UOT** (ours) moves exactly the measured viability, and its dual potential gives every control cell a **survival score** sᵢ = e^(−fᵢ/τ).

## 🧭 How it works

```mermaid
flowchart LR
    A["🧫 drug screen<br/>control + treated cells"] --> B["📉 PCA-50<br/>per cell line"]
    B --> C["⚖️ VC-UOT<br/>target mass = viability ρ"]
    C --> D["⚡ AA-TI solver<br/>batched on GPU"]
    D --> E["🎯 dual potential f<br/>survival sᵢ = e^(−fᵢ/τ)"]
    E --> F["🧬 who died?<br/>drug mechanism"]
    style C fill:#fde3e2,stroke:#e34948
    style D fill:#fde3e2,stroke:#e34948
```

| | What | See |
|---|---|---|
| **Formulation** | Semi-relaxed UOT whose target mass is the measured viability ρ. Symmetric KL-UOT provably transports ρ^((τ+ε)/(2τ+ε)) ≈ √ρ at best. | Prop. 1, Fig. 1 |
| **Theory** | UOT Sinkhorn shrinks a dual translation by exactly λ_a λ_b per sweep, so it needs Θ(τ/ε) sweeps, twice as many for VC-UOT. | Prop. 2, Fig. 3 |
| **Algorithm** | **AA-TI**: an exact translation step plus safeguarded Anderson acceleration. Its sweep count is bounded in τ, and for VC-UOT it provably converges R-linearly. | Alg. 1, Prop. 3 |
| **Scale** | Batched AA-TI: every problem keeps its own Anderson history and safeguard inside one (B, n, m) tensor. | Sec. 5.3, Fig. 5 |

## 📊 Results

<table>
<tr>
<td width="50%"><img src="figures/fig_uot.png" alt="UOT theory and algorithm"></td>
<td width="50%"><img src="figures/fig_balanced.png" alt="Balanced OT benchmark"></td>
</tr>
<tr>
<td><b>AA-TI removes the τ-dependence.</b> 2.7× fewer sweeps than TI-Sinkhorn, 3.2× fewer than L-BFGS on the dual, and all 224 runs converge.</td>
<td><b>Which optimiser for cell data?</b> Anderson-Sinkhorn is the fastest on 62 % of runs. Greenkhorn and APDAGD trail, and the classical rate bound is vacuous.</td>
</tr>
<tr>
<td><img src="figures/fig_atlas.png" alt="Atlas scale and warm starts"></td>
<td><img src="figures/fig_cases.png" alt="Survival scores reveal drug mechanisms"></td>
</tr>
<tr>
<td><b>Atlas scale.</b> Batched AA-TI needs 1.4 ms per problem. Warm-starting across doses saves almost nothing, and Eq. (3) explains why.</td>
<td><b>No labels, yet mechanisms emerge.</b> Growth-signalling inhibitors deplete cycling cells, while HDAC, translation and cardiac-glycoside inhibitors spare them, consistently across 50 cell lines.</td>
</tr>
</table>

## 🧰 15 solvers, five algorithm families

<p align="center"><img src="figures/fig_methods.png" width="90%" alt="The 15 solvers by problem class and algorithm family"></p>

| problem | pivoting | coordinate | gradient / primal–dual | quasi-Newton | Newton |
|---|---|---|---|---|---|
| **P1** exact LP | network simplex (POT) | | restarted PDHG | | interior point (HiGHS) |
| **P2** entropic OT | | Sinkhorn · Greenkhorn · ε-scaling | APDAGD | Anderson · L-BFGS | Sinkhorn–Newton–Sparse |
| **P3** unbalanced OT | | Sinkhorn · TI-Sinkhorn | | L-BFGS · Anderson · **AA-TI (ours)** | |

All solvers share one interface (`Problem` in, `Result` with potentials, history and timing out) and run on CPU or GPU in float64 PyTorch.

## 🚀 Quick start

```bash
git clone https://github.com/Anya-RB-Chen/Cell-OT-Solvers && cd Cell-OT-Solvers
pip install -r requirements.txt          # torch, POT, scipy, pandas, umap-learn, ...
python -m pytest tests -q                # 10 checks of the solvers and Props. 1-3, < 10 s on a CPU
```

```python
import math, numpy as np, otsolvers as O

# X: control cells, Y: treated cells (n x d, m x d); rho: measured viability of the condition
prob = O.Problem.from_points(X, Y, b=np.full(len(Y), rho / len(Y)))
res = O.aa_uot(prob, eps=0.05, tau=(1.0, math.inf), tol=1e-8)   # VC-UOT with AA-TI

res.extra["mass"]        # == rho (Prop. 1)
res.extra["survival"]    # s_i of every control cell
res.n_iter, res.hist     # sweeps and the convergence history
```

Thousands of problems at once on the GPU:

```python
from otsolvers import batched as BT
X, Y, la, lb = BT.pad_batch([X] * B, Ys, wb=rhos)          # padded (B, n, d), (B, m, d)
f, g, iters, err, _ = BT.aa_sinkhorn_batched(BT.cost(X, Y), la, lb, 0.05, tau=(1.0, math.inf), tol=1e-5)
```

## 🔁 Reproduce every figure

Three commands. No raw data needed: the pre-computed embeddings are in the [data release](https://github.com/Anya-RB-Chen/Cell-OT-Solvers/releases/tag/data-v1).

```bash
bash download_cache.sh                    # 3.7 GB of PCA-50 embeddings -> data/cache  (sciplex3 only: 156 MB)
JOBS=40 bash experiments/run_all.sh       # E1-E10 -> results/   (CPU jobs in parallel, E4/E7 on a GPU)
python experiments/make_figures.py        # every figure -> figures/
```

| figure | script | output |
|---|---|---|
| Fig. 1 (concept), Fig. 3b, Fig. 6a–c | `e9_visuals.py`, `e10_dose.py`, `e6_unbalanced.py --part mass` | `e9_visuals.json`, `e10_dose.json`, `e6_mass.json` |
| Fig. 2 (solver map), Fig. 4 (balanced) | `e1_correctness.py`, `e2_convergence.py`, `e3_stability.py`, `e4_scaling.py` | `e1`–`e4_*.json` |
| Fig. 3 (UOT theory and algorithm) | `e6_unbalanced.py --part sweep` (5 solvers × 224 runs) | `e6_sweep.json` |
| Fig. 5 (atlas, warm starts) | `e7_atlas.py`, `e5_warmstart.py` | `e7_atlas.parquet`, `e7_throughput.json`, `e5_*.json` |
| Fig. 6d–f (genes, mechanisms across the atlas) | `e7_atlas.py`, `e9_visuals.py bio` | `e7_atlas.parquet`, `e9_bio.json` |
| batched TI reference (44 s vs. 20 s) | `e7_atlas.py --solver ti --skip_throughput` | `e7_atlas_ti.parquet`, `e7_timing_ti.json` |

Every script is self-contained, prints its progress, and writes JSON or parquet to `results/`. `OT_DEVICE=cpu|cuda` picks the device and `OT_THREADS` sets the CPU threads. Our outputs are committed in `results/`, so `make_figures.py` runs right after cloning.

<details>
<summary><b>Rebuilding the embeddings from raw data</b></summary>

`download.sh` fetches sci-Plex3 (Zenodo 7041849, ~2 GB) and Tahoe-100M (Hugging Face, ~300 GB). `data/build_embeddings.py` and `data/export_obs.py` turn the processed single-cell store of the VirtCell pipeline (`vcdata`, set `VCDATA`) into the cache. Only the gene-programme panel and the atlas UMAP (Fig. 5a, 6d; `e9_visuals.py bio`) read raw expression and need this store.
</details>

## 🗂️ Layout

```
otsolvers/     core.py · exact.py (P1) · entropic.py (P2) · unbalanced.py (P3, AA-TI) · batched.py (GPU) · warmstart.py
data/          instances.py (OT problems from the cache) · build_embeddings.py · export_obs.py
experiments/   e1 … e10, run_all.sh, make_figures.py, make_readme_gif.py
tests/         solver agreement and Props. 1-3
results/       outputs of every experiment (JSON / parquet)
figures/       all figures (PDF + PNG)
docs/          the interactive demo (GitHub Pages)
```

## 📚 Data

Embeddings are derived from **sci-Plex3** (Srivatsan et al., *Science* 2020) and **Tahoe-100M** (Zhang et al., *bioRxiv* 2025). Please cite the original datasets and follow their licences.
