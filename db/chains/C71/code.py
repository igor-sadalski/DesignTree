"""Aspect-Ratio Balanced ADMM Pruning (ARIA-ADMM).

Combines the topology-preserving properties of Aspect-Ratio Balanced Relative Importance
(ARIA) with the second-order reconstruction fidelity of ADMM operator splitting.

In standard ADMM-Grad, mask selection during the iterative phase hard-thresholds the
unnormalized magnitudes |W + U| in the column-scaled space. For rectangular linear layers
(d_out != d_in, e.g. LLaMA MLP projections), this causes severe imbalance between row
and column protections, frequently triggering output neuron collapse.

ARIA-ADMM projects the dual-augmented weights back to weight space:
    W_eff = (W + U) * D^-1
and evaluates connection importance symmetrically:
    ARI_ij = |W_eff_ij| / col_mean_j + |W_eff_ij| / row_mean_i
    score_ij = ARI_ij * (||X_j||_2)^0.5
Mask selection via global top-k on score_ij prevents row and column starvation during
the first T_prune iterations. The remaining ADMM iterations then perform convex quadratic
weight optimization over the frozen support to compensate for pruned connections.
"""

import torch

NAME = "aria_admm"
GROUP = "layer"
NEEDS = ("gram",)

PERCDAMP = 0.1
ITERATIVE_PRUNE = 15
ITERS = 20
RHO = 1.0


@torch.no_grad()
def prune(lin, stats, ctx):
    """Execute Aspect-Ratio Balanced ADMM pruning on one nn.Linear."""
    if ctx.get("prune_n", 0):
        raise NotImplementedError("unstructured pruning only")

    torch.backends.cuda.matmul.allow_tf32 = False
    XX = stats["gram"] * stats["windows"]
    sparsity = ctx["sparsity"]
    dev = XX.device

    # Input channel activation root-mean-square norm: D_k
    norm = torch.diag(XX).sqrt() + 1e-8
    inv_norm = 1.0 / norm

    # Scaled Gram matrix with unit diagonal: Sigma_bar = D^-1 Sigma D^-1
    XX = XX * inv_norm.unsqueeze(0) * inv_norm.unsqueeze(1)

    # Diagonal damping of normalized Gram matrix
    diag = torch.arange(XX.shape[0], device=dev)
    XX[diag, diag] += PERCDAMP * torch.diag(XX).mean()

    # Dense weights in scaled space: W_bar = W * D, stored transposed as (cols, rows)
    W_dense = lin.weight.data.float()
    rows, cols = W_dense.shape
    W = (W_dense * norm.unsqueeze(0)).T
    XY = XX.matmul(W)

    # Invert regularized Gram matrix once per layer
    XX[diag, diag] += RHO
    XXinv = torch.inverse(XX)
    del XX

    U = torch.zeros_like(W)
    mask = torch.ones((rows, cols), dtype=torch.bool, device=dev)
    k_zeros = int(rows * cols * sparsity)

    # Root-norm activation scaling: (||X_j||_2)^0.5
    act_scale = torch.pow(norm, 0.5).reshape(1, -1)

    for it in range(ITERS):
        if it < ITERATIVE_PRUNE and k_zeros > 0:
            # Unscale (W + U) back to original weight space: shape (rows, cols)
            W_eff = (W + U).T * inv_norm.unsqueeze(0)
            abs_w = W_eff.abs()

            # Column and row mean absolute weights (expectation of shares is 1)
            col_mean = torch.mean(abs_w, dim=0, keepdim=True).clamp_min(1e-12)
            row_mean = torch.mean(abs_w, dim=1, keepdim=True).clamp_min(1e-12)

            # Aspect-ratio balanced relative importance score
            ari = abs_w / col_mean + abs_w / row_mean
            score = ari * act_scale

            # Re-select mask globally across the layer
            idx = torch.topk(score.flatten(), k=k_zeros, largest=False).indices
            mask = torch.ones(rows * cols, dtype=torch.bool, device=dev)
            mask[idx] = False
            mask = mask.reshape(rows, cols)

        mask_t = mask.T
        Z = (W + U) * mask_t
        U = U + (W - Z)
        W = XXinv.matmul(XY + RHO * (Z - U))

    # Final sparse projection and unscaling back to weight dtype
    Z = (W + U) * mask.T
    W_final = (Z.T * inv_norm.unsqueeze(0)).reshape(rows, cols)
    lin.weight.data.copy_(W_final.to(lin.weight.dtype))
