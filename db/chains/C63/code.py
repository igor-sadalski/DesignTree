"""RO-OBS: Row-Balanced Optimal Brain Surgeon with Block Cholesky Compensation.

Derivation:
- Replaces global ADMM operator splitting with uniform row-wise capacity allocation.
- Regularises the Gram matrix with 0.01 * mean(diag(H)).
- Uses exact diagonal inverse-Hessian saliency |W_ij| / sqrt((H^-1)_jj) globally across each row
  to protect critical feature channels.
- Applies exact second-order weight compensation via the upper-triangular Cholesky factor
  of H^-1 in vectorised column blocks.
"""
import math
import torch

NAME = "ro_obs"
GROUP = "row"
NEEDS = ("gram",)


@torch.no_grad()
def prune(lin, stats, ctx):
    W = lin.weight.data
    device = W.device
    dtype0 = W.dtype
    rows, cols = W.shape
    sparsity = ctx.get("sparsity", 0.5)
    k_keep = int(round(cols * (1.0 - sparsity)))

    # Construct regularised Gram matrix H = X X^T + lambda I
    H = stats["gram"].to(device=device, dtype=torch.float32).clone()
    damp = 0.01 * torch.mean(torch.diag(H)).item()
    if damp <= 0.0 or not math.isfinite(damp):
        damp = 1e-4
    diag_idx = torch.arange(cols, device=device)
    H[diag_idx, diag_idx] += damp

    # Compute inverse Hessian and upper-triangular Cholesky factor U (H^-1 = U^T U)
    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
    except Exception:
        evals, evecs = torch.linalg.eigh(H)
        evals = torch.clamp(evals, min=1e-5)
        H_inv = evecs @ torch.diag(1.0 / evals) @ evecs.T

    try:
        U = torch.linalg.cholesky(H_inv, upper=True)
    except Exception:
        evals, evecs = torch.linalg.eigh(H_inv)
        evals = torch.clamp(evals, min=1e-7)
        A = torch.diag(torch.sqrt(evals)) @ evecs.T
        U = torch.linalg.qr(A)[1]

    # Compute exact diagonal inverse-Hessian saliency score per entry
    diag_H_inv = torch.diag(H_inv).clamp(min=1e-12)
    inv_std = torch.rsqrt(diag_H_inv).unsqueeze(0)
    W_f32 = W.to(dtype=torch.float32)
    scores = W_f32.abs() * inv_std

    # Exact row-wise mask keeping the top-k highest scoring weights per row
    order = torch.argsort(scores, dim=1, descending=True)
    mask = torch.zeros((rows, cols), device=device, dtype=torch.bool)
    mask.scatter_(1, order[:, :k_keep], True)

    # Block Cholesky sequential elimination and compensation
    blocksize = min(128, cols)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W_f32[:, i1:i2].clone()
        U11 = U[i1:i2, i1:i2]
        M1 = mask[:, i1:i2]
        E_tilde = torch.zeros_like(W1)

        for c in range(count):
            w = W1[:, c]
            m = M1[:, c]
            hat_w = torch.where(m, w, torch.zeros_like(w))
            u_diag = U11[c, c]
            d = u_diag if u_diag.abs() > 1e-12 else 1e-12
            err_tilde = (w - hat_w) / d
            E_tilde[:, c] = err_tilde
            W1[:, c] = hat_w

            if c + 1 < count:
                u_row = U11[c, c + 1:]
                W1[:, c + 1:] -= torch.outer(err_tilde, u_row)

        W_f32[:, i1:i2] = W1

        if i2 < cols:
            U12 = U[i1:i2, i2:]
            W_f32[:, i2:] -= E_tilde @ U12

    W_f32[~mask] = 0.0
    W.copy_(W_f32.to(dtype0))
