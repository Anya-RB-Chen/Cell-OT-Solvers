"""Fast checks of the solvers and of the paper's propositions on small synthetic problems (CPU, <1 min).

    python -m pytest tests -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import otsolvers as O                                    # noqa: E402
from otsolvers import batched as BT                      # noqa: E402
from otsolvers.unbalanced import uot_map                 # noqa: E402

CPU = torch.device("cpu")
EPS = 0.05


def problem(n=120, m=80, rho=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(size=(n, 5)), rng.normal(size=(m, 5)) + 0.5
    return O.Problem.from_points(X, Y, b=np.full(m, rho / m), dev=CPU), X, Y


@pytest.mark.parametrize("solver", [O.sinkhorn, O.anderson, O.lbfgs])
def test_entropic_solvers_agree(solver):
    prob, *_ = problem()
    ref = O.sinkhorn(prob, EPS, tol=1e-11)
    r = solver(prob, EPS, tol=1e-9)
    assert r.converged
    P_ref = O.plan(prob.C, ref.f, ref.g, prob.a, prob.b, EPS)
    P = O.plan(prob.C, r.f, r.g, prob.a, prob.b, EPS)
    assert float((P - P_ref).abs().sum()) < 1e-6


def test_lp_solvers_agree():
    prob, *_ = problem(40, 30)
    a = O.emd(prob)
    b = O.highs_ipm(prob)
    assert abs(a.extra["cost"] - b.extra["cost"]) < 1e-8


def test_prop1_vc_uot_transports_rho():
    """Prop. 1(i): the semi-relaxed problem transports exactly |b| = rho; s_i = exp(-f_i / tau_a)."""
    for rho in (0.3, 1.0, 1.7):
        prob, *_ = problem(rho=rho)
        r = O.aa_uot(prob, EPS, (1.0, math.inf), tol=1e-11)
        assert abs(r.extra["mass"] - rho) < 1e-8
        assert torch.allclose(r.extra["survival"], torch.exp(-r.f / 1.0), atol=1e-7)


def test_prop1_symmetric_mass_formula():
    """Prop. 1(ii): with C = 0, symmetric KL-UOT transports rho^((tau+eps)/(2 tau+eps))."""
    tau, rho = 1.0, 0.4
    prob, *_ = problem(rho=rho)
    prob = O.Problem(torch.zeros_like(prob.C), prob.a, prob.b)
    r = O.aa_uot(prob, EPS, tau, tol=1e-12)
    assert abs(r.extra["mass"] - rho ** ((tau + EPS) / (2 * tau + EPS))) < 1e-8


def test_prop2_translation_contracts_by_lambda():
    """Prop. 2: a translated optimum shrinks by exactly lam_a * lam_b per plain Sinkhorn sweep."""
    prob, *_ = problem(rho=0.6)
    for tau in ((2.0, 2.0), (2.0, math.inf)):
        fstar = O.aa_uot(prob, EPS, tau, tol=1e-13).f
        T = uot_map(prob.C, prob.a, prob.b, EPS, tau, translate=False)
        lam = 2.0 / (2.0 + EPS) * (2.0 / (2.0 + EPS) if math.isfinite(tau[1]) else 1.0)
        f = fstar + 0.7
        for k in range(1, 4):
            f, _ = T(f)
            assert torch.allclose(f - fstar, torch.full_like(f, 0.7 * lam ** k), atol=1e-9)


def test_prop3_ti_map_is_constant_invariant_and_osc_contractive():
    """Prop. 3: for VC-UOT the TI map ignores constants and contracts osc(.)."""
    prob, *_ = problem(rho=0.6)
    T = uot_map(prob.C, prob.a, prob.b, EPS, (1.0, math.inf), translate=True)
    g = torch.Generator().manual_seed(0)
    f, h = torch.randn(120, generator=g, dtype=torch.float64), torch.randn(120, generator=g, dtype=torch.float64)
    assert torch.allclose(T(f + 3.0)[0], T(f)[0], atol=1e-10)
    osc = lambda v: float(v.max() - v.min())
    assert osc(T(f)[0] - T(h)[0]) < osc(f - h)


def test_aa_ti_converges_for_large_tau():
    prob, *_ = problem(rho=0.5)
    r = O.aa_uot(prob, 0.01, (100.0, math.inf), tol=1e-8)
    s = O.ti_sinkhorn(prob, 0.01, (100.0, math.inf), tol=1e-8)
    assert r.converged and s.converged and r.n_iter < s.n_iter


def test_batched_aa_ti_matches_sequential():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 5))
    Ys = [rng.normal(size=(m, 5)) + 0.4 for m in (30, 55, 80)]
    rhos = [0.3, 0.8, 1.4]
    Xb, Yb, la, lb = BT.pad_batch([X] * 3, Ys, wb=rhos, dtype=torch.float64, dev=CPU)
    C = BT.cost(Xb, Yb)
    f, g, iters, err, _ = BT.aa_sinkhorn_batched(C, la, lb, EPS, tau=(1.0, math.inf), tol=1e-10)
    for k, (Y, rho) in enumerate(zip(Ys, rhos)):
        p = O.Problem.from_points(X, Y, normalize=None, b=np.full(len(Y), rho / len(Y)), dev=CPU)
        r = O.aa_uot(p, EPS, (1.0, math.inf), tol=1e-11)
        assert torch.allclose(f[k], r.f, atol=1e-7)
    P = BT.plan_batched(C, f, g, la, lb, EPS)
    assert np.allclose(P.sum((1, 2)).numpy(), rhos, atol=1e-8)
