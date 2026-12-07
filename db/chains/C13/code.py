"""RI, Relative Importance: the calibration-free ablation of RIA (Zhang et al., ICLR 2024, "Plug-and-Play: An Efficient
Post-training Pruning Method for Large Language Models", OpenReview Tr0lPx9woF, papers/ria_openreview-Tr0lPx9woF.pdf,
Eq. 2 and Table 2 "RI").

Official code: https://github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning, commit
7bc55b06924659ea977f7804b773ce3ef0d55c2f (repos/ria). main.py line 93-94: --prune_method ri runs prune_magnitude
(lib/prune.py lines 138-173) with
    W_metric = |W| / sum_p |W_pj| + |W| / sum_q |W_iq|                   (line 156; dim=0 -> column sums c_j,
                                                                          dim=1 -> row sums r_i; in the weight's dtype,
                                                                          fp16 for the real model, no .float())
    unstructured: per weight matrix, thresh = sort(W_metric.flatten())[int(numel * sparsity)], prune W_metric <= thresh
                  (lines 169-171; per_outneuron is hard-coded False at line 144), i.e. int(numel*s) + 1 (+ ties)
    N:M:          prune_n lowest of every prune_m consecutive inputs of a row, topk on W_metric.float() (lines 158-162)
No calibration data, no activations: the mask of a layer depends only on its own dense weights.

Harness: run.py sends every non-"global" method through prune_lib.prune_calibrated, so the 128 C4 windows are still
pushed through the layers (only the cost columns are affected: the masks are identical because pruning layer < i never
changes the weights of layer i). The prune() hook below ignores the statistics. Same deviations as published/ria.py
(vectorised N:M topk tie-break; threshold sort on the layer's device).

Self-contained copy: the original published/ri.py loaded published/ria.py by path (importlib) and called
`_ria.relative_importance` / `_ria.apply`. Everything `apply` references is copied verbatim from
published/ria.py below (A, PER_OUTNEURON, relative_importance, metric, official_mask, nm_mask,
_lexsort, _lsa_blocks, _lsa, channel_permutation, apply; channel_permutation is never reached here
because prune() passes cp=None) and `select_mask` from harness/prune_lib.py. 
The file is loaded by `submission/llm weight prunning/harness/prune_bench.py` (importlib from its path).
"""
import torch

NAME = "ri"
GROUP = "layer"            # per weight matrix (prune_magnitude: per_outneuron = False)
NEEDS = ()                 # calibration-free
CALIBRATION = False        # run.py -> prune_lib.prune_weights_only: no C4 windows / forwards, as prune_magnitude

# copied from published/ria.py: A, PER_OUTNEURON
A = 0.5                    # exponent of sqrt(scaler_row) (main.py --a, default 0.5; paper Fig. 9 / Table 2)
PER_OUTNEURON = False      # official default False -> per-matrix threshold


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


# copied from published/ria.py: relative_importance (verbatim)
def relative_importance(W):
    """RI, lib/prune.py line 156 (ri) == first factor of line 239 (ria); same op order, in W's dtype."""
    return torch.abs(W) / torch.sum(torch.abs(W), dim=0) + torch.abs(W) / torch.sum(torch.abs(W), dim=1).reshape(-1, 1)


# copied from published/ria.py: metric (verbatim)
def metric(W, stats, a=A):
    """W_metric of line 239: RI * sqrt(scaler_row) ** a (scaler_row fp32 -> result fp32)."""
    return relative_importance(W) * (torch.sqrt(stats["sqnorm"].reshape((1, -1)))) ** a


# copied from published/ria.py: official_mask (verbatim)
def official_mask(S, sparsity, per_outneuron=PER_OUTNEURON):
    """Lines 403-410: per-row stable sort (per_outneuron) or per-matrix threshold S <= sorted[int(numel * sparsity)]."""
    W_mask = torch.zeros_like(S, dtype=torch.bool)
    if per_outneuron:
        idx = torch.sort(S, dim=-1, stable=True)[1][:, :int(S.shape[1] * sparsity)]
        return W_mask.scatter_(1, idx, True)
    thresh = torch.sort(S.flatten())[0][int(S.shape[0] * S.shape[1] * sparsity)]
    return S <= thresh


# copied from published/ria.py: nm_mask (verbatim)
def nm_mask(S, prune_n, prune_m):
    """Lines 391-395 ("Directly N:M"): prune_n lowest of every prune_m consecutive inputs of each row."""
    return select_mask(S.float(), 0.5, "row", prune_n, prune_m)


# copied from published/ria.py: _lexsort (verbatim)
def _lexsort(keys, dim=-1):
    """lib/prune.py lines 22-27."""
    idx = keys[0].argsort(dim=dim, stable=True)
    for k in keys[1:]:
        idx = idx.gather(dim, k.gather(dim, idx).argsort(dim=dim, stable=True))
    return idx


# copied from published/ria.py: _lsa_blocks (verbatim)
def _lsa_blocks(name, fast):
    """Lines 305-315: number of independent channel communities for --fast (F.2 of the paper), else 1."""
    if not fast:
        return 1
    if name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        return 4
    if "up_proj" in name or "gate_proj" in name:
        return 8
    return 16


# copied from published/ria.py: _lsa (verbatim)
def _lsa(W_metric, lsa_column, shape, rows, prune_n, prune_m, device):
    """Lines 321-353 verbatim (device = the layer's device instead of the hard-coded "cuda:7")."""
    from scipy.optimize import linear_sum_assignment
    W_metric = W_metric.to(device)
    score_matrix = torch.zeros(shape, shape).to(device)
    num_parallel = 1
    for row in range(shape // num_parallel):
        strip_idx = torch.zeros(num_parallel, shape, prune_m).long().to(device)
        block_columns = torch.arange(prune_m).to(device)
        columns_mask = block_columns != lsa_column
        block_columns = block_columns[columns_mask]
        strip_idx[:, :, 0] = (rows * prune_m).reshape(1, -1) + lsa_column
        strip_idx[:, :, 1:] = block_columns.reshape(1, 1, -1) + \
            torch.arange(row * num_parallel, (row + 1) * num_parallel).reshape(-1, 1, 1).to(device) * prune_m
        tmp = W_metric[:, strip_idx].transpose(1, 0).transpose(2, 1)
        W_mask = torch.zeros_like(tmp).to(device)
        tmp_index = torch.sort(tmp, dim=-1)[1]
        W_mask.scatter_(dim=-1, index=tmp_index[:, :, :, :prune_n], value=1)
        score_matrix[:, row * num_parallel:(row + 1) * num_parallel] = \
            torch.sum(torch.sum((tmp * (W_mask == 0)), dim=-1), dim=-1).transpose(1, 0)
    score_matrix = score_matrix.transpose(1, 0)
    col_indices = torch.LongTensor(linear_sum_assignment(score_matrix.cpu(), maximize=True)[1]).to(device)
    idx = torch.arange(W_metric.shape[1]).long().to(device)
    idx[rows * prune_m + lsa_column] = col_indices * prune_m + lsa_column
    return idx


# copied from published/ria.py: channel_permutation (verbatim)
def channel_permutation(W_metric, prune_n, prune_m, name, sparsity, lsa=True, fast=True, importance_score="sum"):
    """Lines 243-386 (--reallocation [--lsa] [--fast]): returns (mask in the ORIGINAL column order, index) where
    mask[:, index] is N:M in contiguous blocks, i.e. the layer is N:M once its input channels are permuted by index.
    Step 1, heuristic channel allocation (lines 258-286): sort input channels by their column score sum, deal them to
    the cols/m blocks alternately forward / backward. Step 2 (lsa): for each position t in 0..m-1, re-assign the
    channels at position t across blocks by a linear sum assignment maximising the retained score (lines 300-377).
    """
    cols = W_metric.shape[1]
    device = W_metric.device
    if importance_score == "sum":
        sorted_idx = torch.sort(torch.sum(W_metric, dim=0))[1]
    elif importance_score == "retained_degree_unstructured":
        thresh = torch.sort(W_metric.flatten())[0][int(W_metric.numel() * sparsity)]
        W_mask = (W_metric <= thresh)
        sorted_idx = _lexsort([torch.sum(W_mask, dim=0), torch.sum((W_mask == 0) * W_metric, dim=0)])
    elif importance_score == "retained_degree_per_outneuron":
        indices = torch.sort(W_metric, dim=-1, stable=True)[1][:, :int(cols * sparsity)]
        W_mask = (torch.zeros_like(W_metric) == 1).scatter_(1, indices, True)
        sorted_idx = _lexsort([torch.sum(W_mask, dim=0), torch.sum((W_mask == 0) * W_metric, dim=0)])
    else:
        raise ValueError(importance_score)
    index = torch.zeros_like(sorted_idx)
    for ii in range(1, prune_m + 1):
        chunk = sorted_idx[int(cols * (ii - 1) / prune_m):int(cols * ii / prune_m)]
        index[ii - 1::prune_m] = chunk if ii % 2 == 1 else chunk.flip(0)
    if lsa:
        blocks = _lsa_blocks(name, fast)
        if cols % (prune_m * blocks):
            raise ValueError(f"{name}: {cols} input channels not divisible by m * blocks = {prune_m * blocks}")
        shape = cols // prune_m // blocks
        rows = torch.arange(shape).to(device)
        for lsa_column in torch.arange(prune_m).to(device):
            for ii in range(blocks):
                index_tmp = index[ii * len(index) // blocks:(ii + 1) * len(index) // blocks]
                permute_idx = _lsa(W_metric[:, index_tmp], lsa_column, shape, rows, prune_n, prune_m, device)
                index[ii * len(index) // blocks:(ii + 1) * len(index) // blocks] = index_tmp[permute_idx.to(index.device)]
    W_mask_permute = nm_mask(W_metric[:, index], prune_n, prune_m)
    W_mask = torch.zeros_like(W_metric, dtype=torch.bool)
    W_mask[:, index] = W_mask_permute
    return W_mask, index


# copied from published/ria.py: apply (verbatim)
def apply(lin, stats, ctx, use_act=True, a=A, per_outneuron=PER_OUTNEURON, cp=None):
    """Prune one nn.Linear in place like prune_ria (use_act) / prune_magnitude's "ri" branch (not use_act).
    cp = None (direct N:M) or dict(lsa=, fast=, importance_score=) for channel permutation on N:M cells."""
    W = lin.weight.data
    S = metric(W.clone(), stats, a) if use_act else relative_importance(W.clone())
    n, m = ctx["prune_n"], ctx["prune_m"]
    if n and cp is not None:
        mask, index = channel_permutation(S, n, m, ctx["name"], ctx["sparsity"], **cp)
        lin.ria_cp_index = index.cpu()     # the permutation under which the layer is N:M (for checks; not used by eval)
    elif n:
        mask = nm_mask(S, n, m)
    else:
        mask = official_mask(S, ctx["sparsity"], per_outneuron)
    W[mask] = 0


# ---------------------------------------------------------------- ri (published/ri.py)
def score(W, stats, ctx):
    """Score API (higher = keep) for callers that use score(); prune_calibrated uses prune() below."""
    return relative_importance(W).float()


def prune(lin, stats, ctx):
    apply(lin, stats, ctx, use_act=False, per_outneuron=False)
