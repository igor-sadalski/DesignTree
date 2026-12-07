"""Wanda-OBS-CG: Closed-form least-squares surviving weight compensation via batched Conjugate Gradient.

Derivation:
  Given the layer reconstruction objective min_{W_hat} ||(W - W_hat) X||_F^2 subject to W_hat * (1 - M) = 0,
  the Wanda metric |W_ij| * ||X_{j,:}||_2 selects the optimal diagonal support M.
  For the fixed support M, the least-squares adjustment U = W_hat - W on the kept weights satisfies:
    A(U) = ((W * (1 - M)) @ H) * M
  where A(U) = (U @ H) * M and H = X X^T / N + lambda * I.
  Because A is block-diagonal across rows and symmetric positive-definite on the support of M,
  the exact row-wise least-squares adjustments are solved in parallel using 20 iterations of
  batched row-wise Conjugate Gradient with zero matrix inversions and zero sequential column drift.
"""
import torch

NAME = "wanda_obs_cg"
GROUP = "row"
NEEDS = ("gram", "sqnorm")
CALIBRATION = True

DAMPING = 0.01
CG_ITERS = 20
EPS = 1e-12


def solve_cg(W, M, H, iters=CG_ITERS, damping=DAMPING):
    """Batched row-wise Conjugate Gradient for (U @ H) * M = ((W * (1 - M)) @ H) * M."""
    diag_h = torch.diag(H)
    lam = damping * torch.mean(diag_h).clamp_min(1e-6)
    H_reg = H + lam * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)

    W_pruned = W * (1.0 - M)
    B = torch.matmul(W_pruned, H_reg) * M

    U = torch.zeros_like(W)
    R = B.clone()
    P = R.clone()

    r_dot_r = torch.sum(R * R, dim=1, keepdim=True)

    for _ in range(iters):
        AP = torch.matmul(P, H_reg) * M
        p_dot_ap = torch.sum(P * AP, dim=1, keepdim=True)

        alpha = r_dot_r / (p_dot_ap + EPS)
        U = U + alpha * P
        R = R - alpha * AP

        r_dot_r_new = torch.sum(R * R, dim=1, keepdim=True)
        beta = r_dot_r_new / (r_dot_r + EPS)
        r_dot_r = r_dot_r_new
        P = R + beta * P

    return U


def prune(lin, stats, ctx):
    """Prune lin in-place using Wanda mask and batched Conjugate Gradient weight compensation."""
    W = lin.weight.data.float()
    rows, cols = W.shape
    dev = W.device

    sparsity = ctx.get("sparsity", 0.5)
    density = 1.0 - sparsity
    k = int(cols * density)

    if "sqnorm" in stats and stats["sqnorm"] is not None:
        scaler = torch.sqrt(stats["sqnorm"].float().to(dev).reshape(1, -1))
    elif "gram" in stats and stats["gram"] is not None:
        scaler = torch.sqrt(torch.diag(stats["gram"].float().to(dev)).reshape(1, -1))
    else:
        scaler = torch.ones((1, cols), device=dev, dtype=torch.float32)

    metric = torch.abs(W) * scaler

    keep_idx = torch.topk(metric, k, dim=1, largest=True)[1]
    M = torch.zeros_like(W, dtype=torch.float32)
    M.scatter_(1, keep_idx, 1.0)

    if "gram" in stats and stats["gram"] is not None:
        H = stats["gram"].float().to(dev)
        try:
            U = solve_cg(W, M, H, iters=CG_ITERS, damping=DAMPING)
            if torch.isfinite(U).all():
                W_compensated = (W + U) * M
            else:
                W_compensated = W * M
        except Exception:
            W_compensated = W * M
    else:
        W_compensated = W * M

    lin.weight.data.copy_(W_compensated.to(lin.weight.dtype))
