"""COBS-CG: Conjugate-Refined Optimal Brain Surgeon for post-training unstructured pruning.

Derivation:
  Solves the regularized layer-wise quadratic reconstruction objective:
    min_{W_hat} ||(W - W_hat) X||_F^2 + lambda ||W - W_hat||_F^2  s.t. ||W_hat_i||_0 <= (1 - s) d_in for all rows i.
  1. Regularize H = X X^T + lambda I with lambda = 0.01 * mean(diag(X X^T)).
  2. Compute H_inv = cholesky_inverse(cholesky(H)).
  3. Factor H_inv = U^T U where U is upper triangular (Cholesky of H_inv).
  4. Rows of U are normalized by their diagonal: U_tilde[j, :] = U[j, :] / U[j, j].
  5. The conditional single-weight OBS elimination error for W[i, j] is W[i, j]^2 / U[j, j]^2.
  6. Within each row, the lowest floor(s * d_in) scores are marked for pruning.
  7. Weights are eliminated in blocks of columns (blocksize 128) using exact forward OBS compensation.
  8. Because forward OBS compensation asymmetrically loads compensation onto later columns,
     the kept support S = (W_hat != 0) is refined with support-projected conjugate gradient (CG)
     steps on H, redistributing the compensation optimally across all surviving weights.
"""

import torch

NAME = "cobscg"
GROUP = "row"
NEEDS = ("gram",)
BLOCKSIZE = 128
DAMP_PCT = 0.01
CG_ITERS = 8


@torch.no_grad()
def prune(lin, stats, ctx) -> None:
    W = lin.weight.data
    dev = W.device
    dtype = W.dtype
    rows, cols = W.shape
    sparsity = ctx.get("sparsity", 0.5)
    pn, pm = ctx.get("prune_n", 0), ctx.get("prune_m", 0)

    # 1. Unnormalized Gram matrix XtX = sum_{tokens} x x^T
    XtX = (stats["gram"] * stats["windows"]).to(device=dev, dtype=torch.float32)

    # Handle unactivated/dead channels if any
    dead = torch.diag(XtX) == 0
    if dead.any():
        XtX[dead, dead] = 1.0

    # Damping for numerical stability and strict positive-definiteness: H = XtX + damp * I
    damp = DAMP_PCT * torch.mean(torch.diag(XtX))
    diag_idx = torch.arange(cols, device=dev)
    XtX[diag_idx, diag_idx] += damp

    # 2. Invert H via Cholesky decomposition
    L = torch.linalg.cholesky(XtX)
    Hinv = torch.cholesky_inverse(L)
    del L

    # 3. Upper Cholesky factor of Hinv: Hinv = U^T U
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv

    diag_U = torch.diag(U)
    U_norm = U / diag_U.unsqueeze(1)

    # 4. OBS pruning metric: W_ij^2 / U_jj^2
    W_fp32 = W.float()
    scores = (W_fp32 ** 2) / (diag_U.unsqueeze(0) ** 2)

    # 5. Determine mask (True = prune)
    if pn > 0 and pm > 0:
        # N:M sparsity support
        scores_nm = scores.view(rows, cols // pm, pm)
        idx = torch.topk(scores_nm, pn, dim=-1, largest=False)[1]
        mask = torch.zeros_like(scores_nm, dtype=torch.bool)
        mask.scatter_(-1, idx, True)
        mask = mask.view(rows, cols)
    else:
        # Unstructured row-wise sparsity
        n_prune = int(cols * sparsity)
        idx = torch.topk(scores, n_prune, dim=1, largest=False)[1]
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(1, idx, True)

    del scores

    # 6. Block-wise OBS sequential elimination and forward compensation
    W_hat = W_fp32.clone()
    for i1 in range(0, cols, BLOCKSIZE):
        i2 = min(i1 + BLOCKSIZE, cols)
        count = i2 - i1

        W_blk = W_hat[:, i1:i2].clone()
        mask_blk = mask[:, i1:i2]
        U_blk = U_norm[i1:i2, i1:i2]

        Err_blk = torch.zeros_like(W_blk)
        for j in range(count):
            w_col = W_blk[:, j]
            m_col = mask_blk[:, j]
            err = torch.where(m_col, w_col, torch.zeros_like(w_col))
            Err_blk[:, j] = err
            W_blk[:, j:] -= err.unsqueeze(1) * U_blk[j, j:].unsqueeze(0)

        W_hat[:, i1:i2] = W_blk
        if i2 < cols:
            W_hat[:, i2:] -= Err_blk @ U_norm[i1:i2, i2:]

    del U, U_norm
    W_hat.masked_fill_(mask, 0.0)

    # 7. Support-projected Conjugate Gradient refinement
    # Minimizes tr((X - W) H (X - W)^T) restricted to support S = ~mask
    supp = ~mask
    X_cg = W_hat
    R = (W_fp32 @ XtX - X_cg @ XtX) * supp
    P = R.clone()
    R_sq = (R ** 2).sum(dim=1, keepdim=True)

    for _ in range(CG_ITERS):
        AP = (P @ XtX) * supp
        denom = (P * AP).sum(dim=1, keepdim=True)
        denom = torch.where(denom == 0, torch.ones_like(denom) * 1e-12, denom)
        alpha = R_sq / denom

        X_cg += alpha * P
        R -= alpha * AP
        R_new_sq = (R ** 2).sum(dim=1, keepdim=True)

        beta = torch.where(R_sq == 0, torch.zeros_like(R_sq), R_new_sq / (R_sq + 1e-12))
        P = R + beta * P
        R_sq = R_new_sq

    X_cg.masked_fill_(mask, 0.0)

    # 8. Copy back refined weights in original dtype
    W.copy_(X_cg.to(dtype=dtype))
