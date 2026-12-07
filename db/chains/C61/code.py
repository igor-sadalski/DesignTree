"""Dual-Relative Energy Pruning (DREP): Layer-wise unstructured pruning driven by dual row-output and column-input
energy-normalized reconstruction importance.
"""
import torch

NAME = "drep"
GROUP = "layer"
NEEDS = ("sqnorm",)


def score(W, stats, ctx):
    """Scores weights by their combined row-relative output energy and column-relative weight capacity.

    W: fp32 copy of the weight matrix, shaped (rows, cols)
    stats['sqnorm']: (cols,) float tensor of input activation second moments
    ctx: context dict containing layer metadata
    """
    dev = W.device
    sqnorm = stats["sqnorm"].to(dev, dtype=torch.float32).reshape(1, -1)
    w_sq = W * W

    # Activation-weighted squared weight magnitudes
    A = w_sq * sqnorm

    # Row energy normalizer (sum along input dimension)
    row_energy = torch.clamp(torch.sum(A, dim=1, keepdim=True), min=1e-12)
    s_row = A / row_energy

    # Column energy normalizer (sum along output dimension)
    col_energy = torch.clamp(torch.sum(w_sq, dim=0, keepdim=True), min=1e-12)
    s_col = w_sq / col_energy

    # Dual-relative importance score: higher = keep
    return s_row + s_col
