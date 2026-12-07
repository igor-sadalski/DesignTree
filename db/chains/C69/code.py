"""Mean-Compensated RIA (MC-RIA).

Post-training unstructured pruning combining layer-wide Relative Importance and Activation (RIA)
scoring with rank-one mean compensation on surviving weights to eliminate output DC bias with
minimal added variance.
"""
import torch

NAME = "mc_ria"
GROUP = "layer"
NEEDS = ("sqnorm", "mean", "var")
A = 0.5


def relative_importance(W):
    """RI: sum of column and row L1 shares."""
    W_abs = torch.abs(W)
    col_sum = torch.sum(W_abs, dim=0).clamp_min(1e-12)
    row_sum = torch.sum(W_abs, dim=1, keepdim=True).clamp_min(1e-12)
    return W_abs / col_sum + W_abs / row_sum


def score(W, stats, ctx):
    """Score hook (higher = keep) based on RIA metric."""
    W_f32 = W.float()
    dev = W.device
    if "sqnorm" in stats:
        sq = stats["sqnorm"].to(dev).float().clamp_min(1e-12)
        act = (torch.sqrt(sq).reshape(1, -1)) ** A
    else:
        mu = stats["mean"].to(dev).float()
        var = stats["var"].to(dev).float().clamp_min(1e-8)
        act = (torch.sqrt(var + mu ** 2).reshape(1, -1)) ** A
    return (relative_importance(W_f32) * act).to(W.dtype)


@torch.no_grad()
def prune(lin, stats, ctx):
    """Prune one nn.Linear in place using RIA mask selection and rank-one mean compensation."""
    W = lin.weight.data
    device = W.device
    orig_dtype = W.dtype

    # Extract activation channel statistics in fp32
    mu = stats["mean"].to(device=device, dtype=torch.float32)
    if "var" in stats:
        var = stats["var"].to(device=device, dtype=torch.float32).clamp_min(1e-8)
    elif "sqnorm" in stats:
        tok = max(1, stats.get("tokens", 1))
        s2 = (stats["sqnorm"].to(device=device, dtype=torch.float32) / tok).clamp_min(1e-8)
        var = (s2 - mu ** 2).clamp_min(1e-8)
    else:
        var = torch.ones_like(mu) * 1e-4

    sqnorm = stats.get("sqnorm")
    if sqnorm is not None:
        act_norm = (torch.sqrt(sqnorm.to(device=device, dtype=torch.float32).clamp_min(1e-12)).reshape(1, -1)) ** A
    else:
        tok = max(1, stats.get("tokens", 1))
        s2 = (var + mu ** 2).clamp_min(1e-12)
        act_norm = (torch.sqrt(s2 * tok).reshape(1, -1)) ** A

    W_f32 = W.to(torch.float32)
    rows, cols = W.shape
    sparsity = ctx.get("sparsity", 0.5)

    # RIA importance metric: RI * ||X_j||_2^a
    S = relative_importance(W_f32) * act_norm

    # Selection mask: layer-wide thresholding (or N:M if configured)
    prune_n = ctx.get("prune_n", 0)
    prune_m = ctx.get("prune_m", 0)
    if prune_n and prune_m:
        blocks = S.reshape(rows, cols // prune_m, prune_m)
        idx = torch.topk(blocks, prune_n, dim=-1, largest=False)[1]
        prune_mask = torch.zeros_like(S, dtype=torch.bool).reshape(
            rows, cols // prune_m, prune_m
        ).scatter_(2, idx, True).reshape(rows, cols)
    else:
        k = int(rows * cols * sparsity)
        idx = torch.argsort(S.flatten(), stable=True)[:k]
        prune_mask = torch.zeros_like(S, dtype=torch.bool)
        prune_mask.flatten().scatter_(0, idx, True)

    keep_mask = ~prune_mask

    # B_i = sum_{j in P_i} W_ij * mu_j (pruned mean output vector per row)
    W_pruned = W_f32 * prune_mask.float()
    B = W_pruned @ mu  # shape: (rows,)

    # Rank-one mean compensation on kept weights minimizing added output variance:
    # delta_ij = (B_i / (D_i + eps_reg)) * (mu_j / (var_j + eps)) for j in K_i
    eps = 1e-7
    eps_reg = 1e-4
    alpha = mu / (var + eps)  # shape: (cols,)
    D = keep_mask.float() @ (mu * alpha)  # shape: (rows,)
    scale = (B / (D + eps_reg)).unsqueeze(1)  # shape: (rows, 1)

    delta = (scale * alpha.unsqueeze(0)) * keep_mask.float()
    W_updated = (W_f32 + delta) * keep_mask.float()

    # In-place weight update preserving exact target sparsity
    lin.weight.data.copy_(W_updated.to(orig_dtype))
