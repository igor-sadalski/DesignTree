"""Magnitude pruning: per weight matrix, keep the largest |W| (the Wanda repo's prune_magnitude baseline).

Paper : the magnitude baseline of Wanda (Sun, Liu, Bair, Kolter, "A Simple and Effective Pruning Approach for Large
        Language Models", ICLR 2024, arXiv 2306.11695, Table 3 "Magnitude" rows) and of SparseGPT (Frantar & Alistarh,
        ICML 2023, arXiv 2301.00774); the rule itself is Han et al. 2015 (arXiv 1506.02626) applied one-shot, per layer.
Code  : github.com/locuslab/wanda @ 8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6, lib/prune.py prune_magnitude
        (vendored at experiments/wanda_sparsegpt_llama7b/repos/wanda/lib/prune.py:105-125), as re-implemented by the
        experiment harness experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py prune_magnitude (post-audit
        version of 2026-10-28, which produced the Table 2 number: LLaMA-7B 50 % sparsity_actual 0.50013, ppl 17.26).

Exact official rule (lib/prune.py:112-125), for every nn.Linear of every decoder layer (find_layers), no calibration
data, no forward passes, weights in fp16:
    W_metric = |W|                                                        (in the weight's own dtype, fp16)
    unstructured: thresh = torch.sort(W_metric.flatten())[0][int(numel * sparsity)];  W[W_metric <= thresh] = 0
                  (so the threshold weight itself and every weight tied with it on fp16 |W| are pruned too: the
                  resulting sparsity is ~0.01-0.03 % above the target on LLaMA-7B, audit 2026-10-28)
    N:M        : for every block of prune_m consecutive input columns of every row, the prune_n lowest |W| (topk on
                 the fp32 copy of the block, largest=False) are zeroed.
Embeddings, norms and lm_head are never pruned. No constants, no hyper-parameters.

Harness mapping: NAME "magnitude", CALIBRATION = False, GROUP "layer", NEEDS = (); the harness routes a
calibration-free non-global method through prune_weights_only, which calls prune(lin, {}, ctx) below for every decoder
nn.Linear. prune() is prune_lib.prune_magnitude's per-linear body, line for line: W = lin.weight.data; W_metric =
torch.abs(W); unstructured -> the fp16 sort / "<= thresh" rule above; N:M -> select_mask(W_metric.float(), sparsity,
"layer", prune_n, prune_m), where select_mask is prune_lib's function copied verbatim (its N:M branch is the official
loop: topk of the prune_n lowest of every prune_m block of the fp32 |W|, same tie order of torch.topk). Verified
bit-exact (torch.equal of every pruned weight) against prune_lib.prune_magnitude at 50 % unstructured and 2:4 on a
CPU LLaMA test. score() = |W| is kept for callers that want magnitude as a plain scorer (GROUP "layer" then means
"the int(numel * sparsity) lowest |W| of the matrix", one weight per matrix fewer than the official "<=" rule); the
harness never calls it because prune() is defined.

Self-contained copy: prune() is the loop body of experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py
prune_magnitude; select_mask is copied verbatim from the same file. This file is loaded with importlib by
`submission/llm weight prunning/harness/prune_bench.py`; it imports only torch.
"""
import torch

NAME = "magnitude"
GROUP = "layer"
NEEDS = ()
CALIBRATION = False


# ---- copied from harness/prune_lib.py: select_mask (prune() uses its N:M branch) ----
def select_mask(score, sparsity, group, prune_n=0, prune_m=0):
    """Boolean mask, True = prune: the lowest scores of each comparison group.

    N:M  : the prune_n lowest of every prune_m consecutive inputs of a row (lib/prune.py topk on each block).
    row  : the int(cols * sparsity) lowest of each output row, stable sort (prune_wanda, unstructured).
    layer: the int(numel * sparsity) lowest of the whole matrix (exact count; NOT the official magnitude rule, which
           prunes |W| <= sorted[int(numel * sparsity)] incl. ties: see prune_magnitude).
    input: the int(rows * sparsity) lowest of each input column.
    ("global", across all layers, is handled by prune_global.)
    """
    rows, cols = score.shape
    mask = torch.zeros_like(score, dtype=torch.bool)
    if prune_n:
        blocks = score.float().reshape(rows, cols // prune_m, prune_m)
        idx = torch.topk(blocks, prune_n, dim=-1, largest=False)[1]
        return mask.reshape(rows, cols // prune_m, prune_m).scatter_(2, idx, True).reshape(rows, cols)
    if group == "row":
        idx = torch.sort(score, dim=-1, stable=True)[1][:, :int(cols * sparsity)]
        return mask.scatter_(1, idx, True)
    if group == "layer":
        k = int(score.numel() * sparsity)
        idx = torch.argsort(score.flatten(), stable=True)[:k]
        return mask.flatten().scatter_(0, idx, True).reshape(rows, cols)
    if group == "input":
        idx = torch.sort(score, dim=0, stable=True)[1][:int(rows * sparsity), :]
        return mask.scatter_(0, idx, True)
    raise ValueError(group)
# ---- end of the copy from harness/prune_lib.py ----


def score(W, stats, ctx):
    """|W| (W is the fp32 copy of the weight); higher = keep. Not used by the harness (prune() is defined)."""
    return W.abs()


def prune(lin, stats, ctx):
    """prune_lib.prune_magnitude on one nn.Linear: official Wanda-repo magnitude rule on the weight's own dtype."""
    sparsity, prune_n, prune_m = ctx["sparsity"], ctx["prune_n"], ctx["prune_m"]
    W = lin.weight.data
    W_metric = torch.abs(W)
    if prune_n:
        mask = select_mask(W_metric.float(), sparsity, "layer", prune_n, prune_m)
    else:
        thresh = torch.sort(W_metric.flatten())[0][int(W.numel() * sparsity)]
        mask = W_metric <= thresh
    W[mask] = 0
