"""OWL w. Wanda: Wanda scores with Outlier Weighed Layerwise sparsity (one sparsity per decoder block).

Paper : Yin et al., "Outlier Weighed Layerwise Sparsity (OWL): A Missing Secret Sauce for Pruning LLMs to High
        Sparsity", ICML 2024, arXiv 2310.05175 (v4) -> papers/owl_2310.05175.pdf
Code  : github.com/luuyin/OWL @ dddb7a4bffe27c73e4c8cf692b3a5e36401532c8 -> repos/owl
        (main.py --prune_method wanda_owl -> lib/prune_all.py prune_wanda_outlier, lines 853-1113)

Exact rule (repos/owl/lib/prune_all.py):
  Pre-pass on the DENSE model (853-976): the same 128 C4 windows x 2048 tokens (seed 0) are run layer by layer through
  the unpruned decoder blocks; for block l, each nn.Linear of the block gets the Wanda metric
      A_ij = |W_ij| * sqrt(scaler_row_j)                                                          (924)
  (scaler_row = WrappedGPT's mean over windows of sum over tokens of x_j^2, fp32; |W| fp16 promoted to fp32).
  The 7 metrics of the block (q,k,v,o,gate,up,down, find_layers order) are flattened and concatenated on the CPU (943)
  and the block's outlier ratio is
      D_l = 100 * #{A > M * mean(A)} / numel(A)            (check_outlier_mean, 139-154; mean over the whole block)
  Allocation (962-966), numpy float64, n = number of blocks, S = target sparsity:
      r = (D - min D) * (1 / (max D - min D) * lambda * 2)          # in [0, 2 lambda]
      r = r - mean(r) + (1 - S)                                     # block density, mean exactly 1 - S
      S_l = 1 - r_l;  if S_l <= 0: S_l = 0.01                       (1054-1058)
  so S_l in [S - lambda, S + lambda] up to the min/max offset; more outliers -> lower sparsity.
  Pruning pass (982-1113): ordinary sequential Wanda (inputs of block l come from the already-pruned blocks < l, fresh
  WrappedGPT statistics), per output row, the int(C_in * S_l) lowest A_ij of each row pruned via a stable sort
  (1068, 1091-1092). Every linear of block l uses the same S_l (per-block, not per-linear; paper App. C).
  N:M (1061-1066): the topk-per-block branch ignores S_l entirely, i.e. official "wanda_owl" at 2:4 / 4:8 is exactly
  plain Wanda N:M. (The paper's mixed N:8 results, Table 12, come from a different function,
  prune_wanda_outlier_structure 682-851, which assigns a per-block N; not implemented here.)
  use_variant (1070-1088, Wanda's cumulative-sum variant) is off by default and not implemented.

Hyper-parameters: M (--Hyper_m) and lambda (--Lamda). main.py defaults are M=3, lambda=0.08 (main.py:255-267) but the
README command for LLaMA-7B and paper Table 17 (App. D) use M=5, lambda=0.08 for LLaMA-7B; Table 17 also gives
LLaMA-13B M=7/0.08, LLaMA-30B 5/0.08, LLaMA-65B 5/0.20. Defaults here follow Table 17, keyed by the number of decoder
blocks (32 -> 7B-class, 40 -> 13B, 60 -> 30B, 80 -> 65B); 32-block models other than LLaMA-1 7B (LLaMA-2-7B,
LLaMA-3-8B) get M=5, lambda=0.08 (the paper gives no per-model values for them). Override with env OWL_M / OWL_LAMBDA
or the module attributes M_OVERRIDE / LAMBDA_OVERRIDE.

Harness mapping: layer_summary() = D_l on the dense pre-pass (prune_lib.allocate_sparsity), allocate() = S_l,
score() = Wanda, GROUP "row" with ctx["sparsity"] = S_l (prune_lib.select_mask "row" == lines 1068/1091).
Deviations: see DEVIATIONS below.

Self-contained copy: this file is published/owl_wanda.py of the experiment folder, unchanged (layer_summary / allocate
are the hooks of the harness's allocate_sparsity pre-pass; nothing from prune_lib was needed). The file is loaded by
`submission/llm weight prunning/harness/prune_bench.py` (importlib from its path; the harness supplies the Stats dict,
select_mask and the layer-by-layer loop of the original experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py).
"""
import os

import numpy as np
import torch

NAME = "owl_wanda"
GROUP = "row"
NEEDS = ("sqnorm",)

# paper Table 17 (App. D), keyed by decoder-block count: (M, lambda)
HPARAMS = {32: (5.0, 0.08), 40: (7.0, 0.08), 60: (5.0, 0.08), 80: (5.0, 0.20)}
DEFAULT = (5.0, 0.08)
M_OVERRIDE = float(os.environ["OWL_M"]) if os.environ.get("OWL_M") else None
LAMBDA_OVERRIDE = float(os.environ["OWL_LAMBDA"]) if os.environ.get("OWL_LAMBDA") else None

DEVIATIONS = """
1. Calibration plumbing: the pre-pass reuses the harness windows/capture (identical C4 windows, seed 0); the official
   code re-draws them with get_loaders(seed) before each pass, which yields the same windows.
2. N:M is refused by prune_lib (allocate + prune_n raises); the official wanda_owl N:M path ignores the allocation and is
   plain Wanda N:M, so owl_wanda 2:4 / 4:8 == wanda 2:4 / 4:8 (checked in the CPU test).
3. Equal max/min outlier ratio: official code divides by zero (NaN sparsities, then crashes in int()); here a
   ValueError is raised.
4. The outlier-ratio mean is taken on the CPU over the concatenated fp32 metric exactly as the official code; only the
   summation order inside torch.mean can differ (thread count), affecting at most boundary elements.
"""


def _hparams(n_layers):
    m, lam = HPARAMS.get(n_layers, DEFAULT)
    if M_OVERRIDE is not None:
        m = M_OVERRIDE
    if LAMBDA_OVERRIDE is not None:
        lam = LAMBDA_OVERRIDE
    return m, lam


def wanda_metric(W, stats):
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


def score(W, stats, ctx):
    return wanda_metric(W, stats)


def outlier_ratio(metrics, M):
    """check_outlier_mean(torch.cat([flatten(x.cpu()) for x in layer_wmetric]), M): percent of A > M * mean(A)."""
    A = torch.cat([torch.flatten(x.cpu()) for x in metrics])
    thr = torch.mean(A) * M
    return float((A > thr).sum().item()) / A.numel() * 100


def layer_summary(i, Ws, stats, ctx):
    M, _ = _hparams(ctx["n_layers"])
    return outlier_ratio([wanda_metric(Ws[n], stats[n]) for n in Ws], M)


def allocate(summaries, sparsity, ctx):
    """lib/prune_all.py 962-966 and 1054-1058: per-block sparsity from the outlier ratios (numpy float64)."""
    _, lam = _hparams(ctx["n_layers"])
    r = np.array(summaries)
    if r.max() == r.min():
        raise ValueError("OWL: all blocks have the same outlier ratio; the official allocation divides by zero")
    r = ((r - r.min()) * (1 / (r.max() - r.min()) * lam * 2))
    r = r - np.mean(r) + (1 - sparsity)
    out = []
    for i in range(len(r)):
        s = 1 - r[i]
        if s <= 0:
            s = 0.01
        out.append(float(s))
    return out
