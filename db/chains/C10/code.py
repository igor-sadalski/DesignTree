"""Z-Pruner (Bhuiyan et al., IEEE AICCSA 2025), arXiv:2508.15828 (papers/zpruner_2508.15828.pdf).

Official code: https://github.com/sazzadadib/Z-Pruner, commit 472aaeac8edbbd5351b3ca9b8b4a468b3e6f0216
(repos/zpruner). The rule below is taken from the code, lib/prune.py z_pruner() lines 179-234, not from the paper.

Score of weight W_ij of one nn.Linear (W: out x in, in the weight's own dtype, fp16 for the real model):
    Wr  = W / ||W_i,:||_2            Wc = W / ||W_:,j||_2                      (lines 183-187, row / column L2)
    Dr  = (Wr - mean(Wr)) / std(Wr)  Dc = (Wc - mean(Wc)) / std(Wc)           (lines 189-196; mean/std over the WHOLE
                                                                               matrix, torch.std = unbiased, n-1)
    Ir  = |Dr|^3 (computed as |Dr**2| * |Dr|)   Ic = |Dc|^3                    (lines 198-199)
    s   = mean over the matrix of [|W| < 0.1 * mean|W|]   (a SCALAR per matrix, line 201; the paper's eta_ij / Alg. 1
          writes it per element, the code does not)
    alpha = 0.7 * (1 - 0.3 * s)                                                (line 202)
    I   = alpha * Ir + (1 - alpha) * Ic                                        (line 203)
    f_j = (sqrt(scaler_row_j)) ** 1.5 = ||X_j||_2^1.5                          (line 216, "activation2"; delta = 1.5)
    S   = I * f                                                                (line 218)
scaler_row is the Wanda statistic (lib/layerwrapper.py lines 43-57, identical to the harness's sqnorm): mean over the
calibration windows of sum over tokens of x_j^2, accumulated in fp32. The activation factor is the LLaMA one for EVERY
model in the code: root_tanh_scaling (the paper's OPT factor phi*tanh(|x|^gamma)*|x|^beta, line 210-215) is computed
and never used. main.py's --a (default 0.5) is never read.

Mask (lines 220-234), default (no --per_outneuron, as the README command and the paper's runs):
    per matrix: thresh = sort(S.flatten())[int(rows * cols * sparsity)]; prune S <= thresh
i.e. the int(numel * sparsity) lowest scores PLUS the one at that index (and any ties): one weight more than an exact
50 % per matrix. With PER_OUTNEURON = True: the int(cols * sparsity) lowest of each row, stable sort (lines 222-226).
No weight update (--reconstruction off by default).

N:M: the official z_pruner ignores prune_n/prune_m (it runs the unstructured per-matrix rule even for
--sparsity_type 2:4). Here, for N:M cells, the same score S goes through select_mask(..., prune_n, prune_m)
(the prune_n lowest of each block of prune_m inputs, the Wanda/RIA convention). This is an extension, not the paper.

Setting (main.py defaults): 128 C4 windows, seqlen 2048 (also for LLaMA-2, whose context is 4096: model.seqlen =
args.seqlen), seed 0, sequential layer-by-layer pruning, every nn.Linear of the decoder layers, uniform sparsity.

Deviations from the official run (see also the test):
  - calibration documents come from the harness's allenai/c4 en shard (Wanda protocol); the official get_c4 samples
    the same way from 'brando/small-c4-dataset' (lib/data.py line 93), so the 128 windows differ;
  - N:M handled as above (official: not handled);
  - the threshold sort runs on the layer's device (official moves the flattened scores to cuda and the threshold back
    to cpu, lines 228-229; same value).
Defaults below are the official LLaMA defaults.

Self-contained copy: `select_mask` is copied verbatim from experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py
(the original file did `import prune_lib`); everything else is the original published/zpruner.py. 
The file is loaded by `submission/llm weight prunning/harness/prune_bench.py` (importlib from its path).
"""
import torch

NAME = "zpruner"
GROUP = "layer"            # per weight matrix (official default; --per_outneuron off)
NEEDS = ("sqnorm",)        # Wanda's scaler_row
DELTA = 1.5                # exponent of sqrt(scaler_row) (line 216; paper Fig. 5 ablation 0.5 / 1.5 / 2.0)
SMALL = 0.1                # |W| < SMALL * mean|W| counts as "sparse" (line 201)
ALPHA0, ALPHA_S = 0.7, 0.3  # alpha = ALPHA0 * (1 - ALPHA_S * s) (line 202)
PER_OUTNEURON = False      # official default False -> per-matrix threshold
SCORE_IN_FP32 = False      # official: importance computed in the weight's dtype (fp16); True = fp32 everywhere


# copied from harness/prune_lib.py: select_mask (verbatim)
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


def importance(W):
    """lib/prune.py compute_importance_scores_tuned (lines 181-205), same op order and dtype."""
    norm_row = torch.norm(W, p=2, dim=1, keepdim=True)
    W_norm_row = W / norm_row
    norm_col = torch.norm(W, p=2, dim=0, keepdim=True)
    W_norm_col = W / norm_col
    mu_row, sigma_row = torch.mean(W_norm_row), torch.std(W_norm_row)
    mu_col, sigma_col = torch.mean(W_norm_col), torch.std(W_norm_col)
    diff_row = (W_norm_row - mu_row) / sigma_row
    diff_col = (W_norm_col - mu_col) / sigma_col
    importance_row = torch.abs(diff_row ** 2) * torch.abs(diff_row)
    importance_col = torch.abs(diff_col ** 2) * torch.abs(diff_col)
    sparsity = (W.abs() < W.abs().mean() * SMALL).float().mean()
    alpha = ALPHA0 * (1 - ALPHA_S * sparsity)
    return alpha * importance_row + (1 - alpha) * importance_col


def metric(W, stats):
    """W_metric of line 218: importance(W) * sqrt(scaler_row)^DELTA (activation2 is fp32, so the result is fp32)."""
    if SCORE_IN_FP32:
        W = W.float()
    activation2 = torch.sqrt(stats["sqnorm"].reshape((1, -1))) ** DELTA
    return importance(W) * activation2


def score(W, stats, ctx):
    """Score API (higher = keep), for callers that use score(); the harness uses prune() below."""
    return metric(W, stats).float()


def official_mask(S, sparsity):
    """Lines 220-229: per-row stable sort (per_outneuron) or per-matrix threshold S <= sorted[int(numel * sparsity)]."""
    W_mask = torch.zeros_like(S, dtype=torch.bool)
    if PER_OUTNEURON:
        idx = torch.sort(S, dim=-1, stable=True)[1][:, :int(S.shape[1] * sparsity)]
        return W_mask.scatter_(1, idx, True)
    thresh = torch.sort(S.flatten())[0][int(S.shape[0] * S.shape[1] * sparsity)]
    return S <= thresh


def prune(lin, stats, ctx):
    W = lin.weight.data
    S = metric(W.clone(), stats)
    if ctx["prune_n"]:
        mask = select_mask(S.float(), ctx["sparsity"], "row", ctx["prune_n"], ctx["prune_m"])
    else:
        mask = official_mask(S, ctx["sparsity"])
    W[mask] = 0
