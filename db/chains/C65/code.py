"""OBS-CG: Optimal Brain Surgeon with Support-Masked Conjugate Gradient Refinement.

Diverges from ALPS (chain C4) at C1/1.2. Replaces unstable ADMM matrix operator splitting
with an exact row-wise inverse-Hessian saliency mask, causal block-wise Cholesky compensation,
and support-projected conjugate gradient polishing to eliminate asymmetric causal error accumulation.
"""
import torch

NAME = "obscg"
GROUP = "row"
NEEDS = ("gram",)

DAMP = 0.01
BLOCKSIZE = 128
CG_ITERS = 15


@torch.no_grad()
def prune(lin, stats, ctx):
    W = lin.weight.data
    device = W.device
    dtype = W.dtype
    rows, cols = W.shape

    s = ctx.get("sparsity", 0.5)
    pn = ctx.get("prune_n", 0)
    pm = ctx.get("prune_m", 0)

    # Accumulate Gram matrix and regularize
    windows = stats.get("windows", 1)
    H = stats["gram"].to(device=device, dtype=torch.float32) * windows
    damp = DAMP * torch.mean(torch.diag(H))
    diag_idx = torch.arange(cols, device=device)
    H[diag_idx, diag_idx] += damp

    # Invert Hessian via Cholesky decomposition with safe fallback
    try:
        chol = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(chol)
    except torch.linalg.LinAlgError:
        H_inv = torch.linalg.pinv(H)

    inv_diag = torch.diag(H_inv).clamp(min=1e-12)
    W_float = W.to(dtype=torch.float32)

    # Diagonal inverse-Hessian saliency score
    scores = W_float.abs() / torch.sqrt(inv_diag).unsqueeze(0)

    # Determine exact row-wise support mask (True = KEEP)
    mask = torch.zeros((rows, cols), dtype=torch.bool, device=device)
    if pn > 0 and pm > 0:
        scores_grouped = scores.reshape(rows, cols // pm, pm)
        top_idx = torch.topk(scores_grouped, pm - pn, dim=-1, largest=True)[1]
        mask = mask.reshape(rows, cols // pm, pm).scatter_(-1, top_idx, True).reshape(rows, cols)
    else:
        k_keep = int(round((1.0 - s) * cols))
        top_idx = torch.topk(scores, k_keep, dim=1, largest=True)[1]
        mask.scatter_(1, top_idx, True)

    # Block-wise causal Optimal Brain Surgeon compensation using Cholesky factor of H_inv[C, C]
    W_obs = W_float.clone()
    for i1 in range(0, cols, BLOCKSIZE):
        i2 = min(i1 + BLOCKSIZE, cols)
        count = i2 - i1

        W1 = W_obs[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]
        m1 = mask[:, i1:i2]

        try:
            U = torch.linalg.cholesky(Hinv1, upper=True)
        except torch.linalg.LinAlgError:
            diag_c = torch.arange(count, device=device)
            Hinv1_reg = Hinv1.clone()
            Hinv1_reg[diag_c, diag_c] += 1e-9
            U = torch.linalg.cholesky(Hinv1_reg, upper=True)

        for c in range(count):
            w = W1[:, c]
            d = U[c, c].clamp(min=1e-12)
            q = torch.where(m1[:, c], w, torch.zeros_like(w))
            Q1[:, c] = q
            err = (w - q) / d
            Err1[:, c] = err / d
            if c + 1 < count:
                W1[:, c + 1:] -= err.unsqueeze(1) * U[c:c + 1, c + 1:]

        W_obs[:, i1:i2] = Q1
        if i2 < cols:
            W_obs[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    # Support-projected Conjugate Gradient refinement
    # Symmetrically minimizes 0.5 * ||(W_float - X) X_act||_F^2 on the fixed support mask
    B = W_float @ H
    X_cur = W_obs
    R = (B - X_cur @ H) * mask
    P = R.clone()
    rsold = (R * R).sum(dim=1, keepdim=True)

    for _ in range(CG_ITERS):
        if rsold.max() < 1e-10:
            break
        AP = (P @ H) * mask
        denom = (P * AP).sum(dim=1, keepdim=True).clamp(min=1e-12)
        alpha = rsold / denom
        X_cur = X_cur + alpha * P
        R = R - alpha * AP
        rsnew = (R * R).sum(dim=1, keepdim=True)
        beta = rsnew / rsold.clamp(min=1e-12)
        P = R + beta * P
        rsold = rsnew

    # Write back refined sparse weights in place
    W.copy_(X_cur.to(dtype=dtype))
