"""Wanda: Pruning by Weights and activations, |W_ij| * ||X_j||_2, compared within each output row.

Paper : Sun, Liu, Bair, Kolter, "A Simple and Effective Pruning Approach for Large Language Models", ICLR 2024,
        arXiv 2306.11695 (Eq. 1 metric, Sec. 3 "comparison group" = per output row).
Code  : github.com/locuslab/wanda @ 8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6, lib/prune.py prune_wanda (lines
        127-200) with lib/layerwrapper.py WrappedGPT (vendored at experiments/wanda_sparsegpt_llama7b/repos/wanda/lib).

Exact official rule (prune_wanda, use_variant = False), sequentially over the decoder layers: 128 random 2048-token
C4 windows (seed 0) are captured at decoder layer 0 and pushed layer by layer through the ALREADY PRUNED layers; for
every nn.Linear of the current layer a forward hook feeds WrappedGPT.add_batch with its (1, tokens, C_in) input:
    scaler_row *= nsamples / (nsamples + 1);  nsamples += 1
    scaler_row += ||X_j||_2^2 / nsamples          (fp32; X = the window's tokens x C_in input, j = input column)
so scaler_row_j = mean over windows of sum over tokens of x_j^2 = the squared ||X_j||_2 of the paper (the mean over
windows only rescales every column by the same constant). Then
    W_metric = |W| * sqrt(scaler_row).reshape(1, -1)
    unstructured: per output row, the int(C_in * sparsity) lowest W_metric are zeroed
                  (torch.sort(W_metric, dim=-1, stable=True), then scatter of the first int(C_in * s) indices);
    N:M        : the prune_n lowest W_metric of every prune_m consecutive inputs of a row (torch.topk largest=False).
The weights are then zeroed in place in fp16 and the windows are re-run through the pruned layer. Embeddings, norms
and lm_head are never pruned. No hyper-parameters (the alpha "variant" of the repo is off).

Harness mapping: NAME "wanda", GROUP "row", NEEDS = ("sqnorm",). The harness's Stats feeds WrappedGPT.add_batch with
exactly the hook input prune_wanda used, so stats["sqnorm"] IS WrappedGPT.scaler_row (fp32, length C_in);
score() below is W_metric with W the fp32 copy of the fp16 weight (fp16 -> fp32 is exact, so the products are the
same fp32 numbers prune_wanda computed: |W| fp16 times the fp32 sqrt gives an fp32 result by type promotion), and
select_mask "row" is prune_wanda's stable row sort / topk per block, verbatim. This file is the scorer that the
experiment harness had built in (experiments/wanda_sparsegpt_llama7b/harness/scores.py WANDA, _wanda_score).

Self-contained copy: score() is experiments/wanda_sparsegpt_llama7b/harness/scores.py _wanda_score, copied verbatim.
This file is loaded with importlib by `submission/llm weight prunning/harness/prune_bench.py`; it imports only torch.
"""
import torch

NAME = "wanda"
GROUP = "row"
NEEDS = ("sqnorm",)


def score(W, stats, ctx):
    """|W_ij| * ||X_j||_2 (sqnorm = WrappedGPT.scaler_row = ||X_j||_2^2 averaged over the calibration windows)."""
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))
