"""STADE: Standard Deviation as a Pruning Metric, W_ij^2 * Var[X_j], compared within each output row.

Paper : Coello de Portugal Mecke, Alyoussef, Stubbemann, Koloiarov, Hanika, Schmidt-Thieme, "STADE: Standard Deviation as a
        Pruning Metric", arXiv 2503.22451 (arXiv only, 2025). Eq. optimal_wj: argmin_j sigma_j^2 W_j^2, i.e. the criterion
        ||X_{:,j} - mean_j||_2 |W_ij| (Table pruning_methods_definition); Eq. optimal_bias: B* = B + mu_j W_j.
Code  : github.com/Coello-dev/STADE @ 596b0b6b42f3 (papers/STADE/code; file:line below are relative to it).
        main.py --prune_method stade --sparsity_ratio 0.5 --sparsity_type unstructured  (METHODS.md; the README omits --model)
        -> lib/prune.py prune_process (161-374) with lib/prune_zoo/stade.py Stade and lib/prune_zoo/basepruner.py BasePruner.

Exact official rule (Stade, structure="row", the only structure prune_process uses), sequentially over the decoder layers: 128
random 2048-token C4-train windows (lib/data.py get_c4, seed 0; model.seqlen = min(max_position_embeddings, 2048), main.py:38-43)
are captured at decoder layer 0 and pushed layer by layer through the ALREADY PRUNED layers (prune.py:240-363); for every
nn.Linear of the current layer a forward hook feeds Stade.process_batch with its (1, tokens, C_in) input (fp32 copy):
    running mean  mu_j  and running SAMPLE variance  var_j = sum_n (x_nj - mu_j)^2 / (N - 1)  over all N tokens      (stade.py:15-45,
                                                                                                                 paper Alg. mean_and_std)
    W_metric = W^2 * var.reshape(1, -1)                      (stade.py:50-52; W is the fp16 weight, so W^2 is an fp16 square
                                                              promoted to fp32 by the fp32 var)
    unstructured: per output row, the int(C_in * sparsity) lowest W_metric are zeroed
                  (torch.sort(W_metric, dim=-1, stable=True), scatter of the first int(C_in * s) indices; basepruner.py:62-65)
    N:M        : the prune_n lowest W_metric of every prune_m consecutive inputs of a row (topk largest=False; basepruner.py:52-60)
    weight[W_mask] = 0, then update_weights(W_mask)          (basepruner.py:105-106)
    bias  <- bias + (mu @ (W * W_mask)^T).to(W.dtype)        (stade.py:54-64; a new bias Parameter when the layer has none)
NOTE on the bias (the code decides where paper and code disagree): update_weights runs AFTER the weight was zeroed at the masked
positions, so W * W_mask is identically zero and the added bias is an all-zero vector. The official run therefore never
compensates the mean (the paper's B* = B + sum_pruned mu_j W_ij, Eq. optimal_bias); the paper's own bias ablation (Table
importance_of_bias: identical perplexities with and without bias, "sum of the absolute terms of the bias is always smaller than
1e-2") is consistent with that. This port reproduces the official behaviour: metric + row mask, no bias (an all-zero bias
changes no output; we do not add the zero Parameter). PAPER_BIAS = True computes the paper's intended compensation from the
weights BEFORE zeroing instead (not the official run; off by default).
Hyper-parameters: none (percdamp/blocksize are passed to prune() by prune_process but unused by Stade). STADE-W (Wanda for
q/k/v/up/gate, STADE for o/down; stadew.py) is a different method of the same repo and is not this file.

Harness mapping: prune(lin, stats, ctx) reproduces BasePruner.prune + Stade.update_weights on one nn.Linear. The harness Stats
gives mean_j = mean over all tokens and var_j = POPULATION variance over all tokens (fp64 sums; prune_core.Stats.finish); the
official running sample variance equals var_j * N / (N - 1), the same factor for every column, so the per-row ranking of
W_ij^2 var_j is unchanged (only fp rounding of the products can reorder near-ties). 50 % of every decoder linear, as officially.

DEVIATIONS (none changes the algorithm):
  1. Variance estimator: harness fp64 two-pass population variance instead of the official fp32 running sample variance
     (stade.py:25-42; the paper's Alg. mean_and_std). Same ranking up to rounding, see above.
  2. The all-zero bias Parameter that the official code attaches to every pruned linear is not created (no numerical effect;
     it would only add C_out stored zeros per linear).
  3. Calibration plumbing: the harness captures/pushes the same 128 C4-train windows (seed 0) with its own loop; the official
     loop also measures a per-layer MSE/cosine log that is not reproduced.
Self-contained: imports torch only. Loaded with importlib by submission/llm weight prunning/harness/prune_bench.py.
"""
import torch

NAME = "stade"
GROUP = "row"                 # unused: prune() is defined; kept for the row-structure semantics of the official BasePruner
NEEDS = ("var", "mean")
PAPER_BIAS = False            # True = the paper's Eq. optimal_bias compensation (NOT the official run, see docstring)


def stade_mask(W_metric, sparsity, prune_n, prune_m):
    """BasePruner.prune (basepruner.py:48-104), structure "row": True = prune."""
    W_mask = torch.zeros_like(W_metric, dtype=torch.bool)
    if prune_n != 0:
        rows, cols = W_metric.shape
        blocks = W_metric.float().reshape(rows, cols // prune_m, prune_m)
        idx = torch.topk(blocks, prune_n, dim=-1, largest=False)[1]
        return W_mask.reshape(rows, cols // prune_m, prune_m).scatter_(2, idx, True).reshape(rows, cols)
    sort_res = torch.sort(W_metric, dim=-1, stable=True)
    indices = sort_res[1][:, : int(W_metric.shape[1] * sparsity)]
    return W_mask.scatter_(1, indices, True)


@torch.no_grad()
def prune(lin, stats, ctx):
    W = lin.weight.data
    var = stats["var"].to(W.device)
    W_metric = (W ** 2) * var.reshape((1, -1))                 # stade.py:52 (fp16 square x fp32 var -> fp32)
    W_mask = stade_mask(W_metric, ctx["sparsity"], ctx.get("prune_n", 0), ctx.get("prune_m", 0))
    if PAPER_BIAS:                                             # paper Eq. optimal_bias, from the weights before zeroing
        mean = stats["mean"].to(W.device)
        bias_data = (mean @ (W.float() * W_mask.float()).t()).to(W.dtype)
        lin.bias = torch.nn.Parameter(bias_data if lin.bias is None else lin.bias.data + bias_data, requires_grad=False)
    W[W_mask] = 0.0
    # official update_weights (stade.py:54-64) runs here, on the already-zeroed W: mean @ (W * W_mask)^T == 0 -> no-op
