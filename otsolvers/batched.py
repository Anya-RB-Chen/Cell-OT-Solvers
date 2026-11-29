"""Batched log-domain (unbalanced) Sinkhorn for thousands of padded OT problems on one GPU.

Problems of different sizes are padded to (n_max, m_max); padded points get log-weight -inf so
they drop out of every log-sum-exp. Each problem keeps iterating until all have converged, and we
record the first iteration at which each one met the tolerance (its own iteration count).
"""
from __future__ import annotations

import math

import torch


def pad_batch(Xs, Ys, wa=None, wb=None, dtype=torch.float32, dev="cuda"):
    """Stack point clouds into padded tensors. wa/wb: optional per-problem total masses."""
    B = len(Xs)
    n = max(len(x) for x in Xs)
    m = max(len(y) for y in Ys)
    d = Xs[0].shape[1]
    X = torch.zeros(B, n, d, dtype=dtype, device=dev)
    Y = torch.zeros(B, m, d, dtype=dtype, device=dev)
    loga = torch.full((B, n), -math.inf, dtype=dtype, device=dev)
    logb = torch.full((B, m), -math.inf, dtype=dtype, device=dev)
    for k, (x, y) in enumerate(zip(Xs, Ys)):
        X[k, :len(x)] = torch.as_tensor(x, dtype=dtype)
        Y[k, :len(y)] = torch.as_tensor(y, dtype=dtype)
        ma = 1.0 if wa is None else float(wa[k])
        mb = 1.0 if wb is None else float(wb[k])
        loga[k, :len(x)] = math.log(ma / len(x))
        logb[k, :len(y)] = math.log(mb / len(y))
    return X, Y, loga, logb


def cost(X, Y, scale=None):
    C = (X * X).sum(-1)[:, :, None] + (Y * Y).sum(-1)[:, None, :] - 2 * X @ Y.transpose(1, 2)
    C = C.clamp_min_(0)
    return C if scale is None else C / scale[:, None, None]


@torch.no_grad()
def sinkhorn_batched(C, loga, logb, eps, tau=None, tol=1e-6, max_iter=5000, f0=None, translate=True):
    """Batched balanced (tau=None) or unbalanced Sinkhorn; ``tau`` = scalar or (tau_a, tau_b),
    tau_b may be inf (semi-relaxed). With ``translate`` the exact optimal dual translation is applied
    after every half-iteration (TI-Sinkhorn). Returns f, g, per-problem iterations, final errors.

    Balanced error: L1 row-marginal violation; unbalanced: sup-norm change of f."""
    B, n, m = C.shape
    if tau is None:
        ta = tb = math.inf
    else:
        ta, tb = (tau, tau) if not isinstance(tau, (tuple, list)) else tau
    lam_a = 1.0 if math.isinf(ta) else ta / (ta + eps)
    lam_b = 1.0 if math.isinf(tb) else tb / (tb + eps)
    unbalanced = not (math.isinf(ta) and math.isinf(tb))
    translate = translate and unbalanced
    a = loga.exp()
    fin_a, fin_b = torch.isfinite(loga), torch.isfinite(logb)
    zero = lambda x, mask: torch.where(mask, x, torch.zeros_like(x))

    def shift(f, g):
        la = torch.logsumexp(loga - f / ta, 1) if not math.isinf(ta) else torch.logsumexp(loga, 1)
        lb = torch.logsumexp(logb - g / tb, 1) if not math.isinf(tb) else torch.logsumexp(logb, 1)
        t = (la - lb) / ((0.0 if math.isinf(ta) else 1 / ta) + (0.0 if math.isinf(tb) else 1 / tb))
        return zero(f + t[:, None], fin_a), zero(g - t[:, None], fin_b)

    def col(f):
        return zero(-lam_b * eps * torch.logsumexp((f[:, :, None] - C) / eps + loga[:, :, None], dim=1), fin_b)

    def row(g):
        return zero(-lam_a * eps * torch.logsumexp((g[:, None, :] - C) / eps + logb[:, None, :], dim=2), fin_a)

    f = torch.zeros(B, n, dtype=C.dtype, device=C.device) if f0 is None else zero(f0.clone(), fin_a)
    iters = torch.full((B,), max_iter, dtype=torch.long, device=C.device)
    done = torch.zeros(B, dtype=torch.bool, device=C.device)
    err = torch.full((B,), math.inf, dtype=C.dtype, device=C.device)
    for it in range(1, max_iter + 1):
        g = col(f)
        if translate:
            f, g = shift(f, g)
        f_new = row(g)
        if translate:
            f_new, g = shift(f_new, col(f_new))
        if unbalanced:
            err = (f_new - f).abs().amax(1)
        else:
            err = (a * torch.expm1((f - f_new) / eps)).abs().sum(1)
        f = f_new
        newly = (err < tol) & ~done
        iters[newly] = it
        done |= newly
        if bool(done.all()):
            break
    g = col(f)
    if translate:
        f, g = shift(f, g)
    return f, g, iters, err


def plan_batched(C, f, g, loga, logb, eps):
    return torch.exp((f[:, :, None] + g[:, None, :] - C) / eps + loga[:, :, None] + logb[:, None, :])


@torch.no_grad()
def aa_sinkhorn_batched(C, loga, logb, eps, tau, tol=1e-6, max_iter=5000, memory=5, reg=1e-10, decrease=1e-3,
                        f0=None):
    """Batched AA-TI-Sinkhorn (Alg. 1) for unbalanced / semi-relaxed problems.

    Every problem keeps its own Anderson history of the last ``memory``+1 TI images and residuals,
    stored as (B, M+1, n) tensors. The safeguard of Alg. 1 is applied per problem: where the safeguard
    residual (osc for VC-UOT, sup-norm otherwise) does not decrease by the factor (1 - decrease), the
    extrapolation is rejected, that problem's history is cleared and it restarts
    from its last plain TI image. The (M x M) least-squares systems are solved as one batched solve
    in float64. Returns f, g, per-problem iterations, final errors and the number of rejections."""
    B, n, m = C.shape
    ta, tb = (tau, tau) if not isinstance(tau, (tuple, list)) else tau
    assert not (math.isinf(ta) and math.isinf(tb)), "AA-TI is for unbalanced problems"
    lam_a = 1.0 if math.isinf(ta) else ta / (ta + eps)
    lam_b = 1.0 if math.isinf(tb) else tb / (tb + eps)
    fin_a, fin_b = torch.isfinite(loga), torch.isfinite(logb)
    zero = lambda x, mask: torch.where(mask, x, torch.zeros_like(x))
    ia = 0.0 if math.isinf(ta) else 1 / ta
    ib = 0.0 if math.isinf(tb) else 1 / tb

    def shift(f, g):
        la = torch.logsumexp(loga - f * ia, 1)
        lb = torch.logsumexp(logb - g * ib, 1)
        t = (la - lb) / (ia + ib)
        return zero(f + t[:, None], fin_a), zero(g - t[:, None], fin_b)

    def col(f):
        return zero(-lam_b * eps * torch.logsumexp((f[:, :, None] - C) / eps + loga[:, :, None], dim=1), fin_b)

    def row(g):
        return zero(-lam_a * eps * torch.logsumexp((g[:, None, :] - C) / eps + logb[:, None, :], dim=2), fin_a)

    def T(f):                                   # one TI-Sinkhorn sweep
        f, g = shift(f, col(f))
        return shift(row(g), col(row(g)))

    M = memory
    dev, dt = C.device, C.dtype
    f = torch.zeros(B, n, dtype=dt, device=dev) if f0 is None else zero(f0.clone(), fin_a)
    Fh = torch.zeros(B, M + 1, n, dtype=dt, device=dev)
    Rh = torch.zeros_like(Fh)
    cnt = torch.zeros(B, dtype=torch.long, device=dev)
    prev_err = torch.full((B,), math.inf, dtype=dt, device=dev)
    prev_T = torch.zeros_like(f)
    iters = torch.full((B,), max_iter, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    err = torch.full((B,), math.inf, dtype=dt, device=dev)
    n_rej = torch.zeros(B, dtype=torch.long, device=dev)
    k_idx = torch.arange(M, device=dev)
    eye = torch.eye(M, dtype=torch.float64, device=dev)
    for it in range(1, max_iter + 1):
        Tf, _ = T(f)
        r = Tf - f
        e = r.abs().amax(1)
        if math.isinf(tb):                      # VC-UOT: osc over the real (unpadded) entries
            big = torch.finfo(dt).max
            res = torch.where(fin_a, r, -big).amax(1) - torch.where(fin_a, r, big).amin(1)
        else:
            res = e
        err = torch.where(done, err, e)
        newly = (e < tol) & ~done
        iters[newly] = it
        f = torch.where(newly[:, None], Tf, f)
        done |= newly
        if bool(done.all()):
            break
        active = ~done
        rej = active & (res > (1 - decrease) * prev_err)
        acc = active & ~rej
        n_rej += rej.long()
        # accepted problems: push (T f, r) into their history
        Fh = torch.where(acc[:, None, None], torch.cat([Fh[:, 1:], Tf[:, None]], 1), Fh)
        Rh = torch.where(acc[:, None, None], torch.cat([Rh[:, 1:], r[:, None]], 1), Rh)
        cnt = torch.where(acc, (cnt + 1).clamp_max(M + 1), torch.where(rej, torch.zeros_like(cnt), cnt))
        # type-II Anderson step; difference k is valid if both history slots k, k+1 are filled
        valid = (k_idx[None, :] >= (M + 1 - cnt)[:, None])                      # (B, M)
        dR = (Rh[:, 1:] - Rh[:, :-1]).double() * valid[:, :, None]
        dF = (Fh[:, 1:] - Fh[:, :-1]) * valid[:, :, None]
        A = dR @ dR.transpose(1, 2)
        tr = A.diagonal(dim1=1, dim2=2).sum(1)
        A = A + (reg * tr + 1e-300)[:, None, None] * eye + (~valid).double()[:, :, None] * eye
        gam = torch.linalg.solve(A, (dR @ r.double()[:, :, None]))[..., 0] * valid
        f_aa = Tf - (gam.to(dt)[:, :, None] * dF).sum(1)
        f = torch.where(rej[:, None], prev_T, torch.where(acc[:, None], zero(f_aa, fin_a), f))
        prev_T = torch.where(acc[:, None], Tf, prev_T)
        prev_err = torch.where(acc, res, torch.where(rej, torch.full_like(e, math.inf), prev_err))
    f, g = shift(f, col(f))
    return f, g, iters, err, n_rej
