"""DB-RIA: Dimension-Balanced Relative Importance and Activations.

Derived from chain C9 (RIA) by branching at C2/2.1 to replace Q25 with Q25_new and Q26 with Q26_half.
In rectangular weight matrices (MLP gate, up, down projections where dout != din by a factor of 2.69),
standard RIA's unweighted L1 sum induces an artificial 73% vs 27% imbalance between row and column importance
and neglects channel activation norms in the row denominator.

DB-RIA normalises each weight by the mean absolute weight of its input channel and by the mean tempered
activity of its output neuron (using exponent a = 0.5), yielding dimensionless relative importances with unit
expectation that are properly balanced across both square and rectangular matrices.
"""
import torch

NAME = "db_ria"
GROUP = "layer"
NEEDS = ("sqnorm",)
A = 0.5


def score(W, stats, ctx):
    """Dimension-balanced relative importance and activation score (higher = keep)."""
    W_abs = W.abs()
    act = (torch.sqrt(stats["sqnorm"].reshape(1, -1))) ** A

    # Column relative magnitude share: |w_ij| / mean_p(|w_pj|), expected value 1.0
    col_mean = torch.mean(W_abs, dim=0, keepdim=True)
    r_col = W_abs / (col_mean + 1e-12)

    # Row relative tempered activity share: (|w_ij| * ||x_j||^a) / mean_q(|w_iq| * ||x_q||^a), expected value 1.0
    W_act = W_abs * act
    row_mean = torch.mean(W_act, dim=1, keepdim=True)
    r_row = W_act / (row_mean + 1e-12)

    return ((r_col + r_row) * act).float()
