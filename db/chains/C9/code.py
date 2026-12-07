"""RIA, Relative Importance and Activations (Zhang, Bai, Lin, Zhao, Hou, Cannistraci, ICLR 2024, "Plug-and-Play: An
Efficient Post-training Pruning Method for Large Language Models"; not on arXiv: OpenReview Tr0lPx9woF,
papers/ria_openreview-Tr0lPx9woF.pdf).

Official code: https://github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning, commit
7bc55b06924659ea977f7804b773ce3ef0d55c2f (repos/ria). The rule is taken from the code (lib/prune.py prune_ria):

Score of W_ij of one nn.Linear (W: out x in = r x c, in the weight's own dtype, fp16 for the real model):
    RI_ij  = |W_ij| / sum_p |W_pj|  +  |W_ij| / sum_q |W_iq|          (line 239: torch.sum(|W|, dim=0) = column sums c_j,
                                                                       torch.sum(|W|, dim=1) = row sums r_i; fp16)
    RIA_ij = RI_ij * (sqrt(scaler_row_j)) ** a,  a = 0.5               (line 239, main.py line 45 --a default 0.5)
           = RI_ij * ||X_j||_2^0.5  (scaler_row is fp32, so the product is fp32)
scaler_row is the Wanda statistic (lib/layerwrapper.py lines 43-57, same update as the harness's sqnorm): mean over
the 128 calibration windows of sum over tokens of x_j^2, accumulated in fp32.

Comparison group (lines 403-410), default (main.py --per_outneuron off, as in the README and the paper's runs):
    per weight matrix: thresh = sort(S.flatten())[int(r * c * sparsity)]; prune S <= thresh
i.e. the int(numel * sparsity) lowest scores PLUS the one at that index (and any ties): one weight more than the exact
count per matrix. PER_OUTNEURON = True gives Wanda's per-row stable sort (lines 404-407).
No weight update (--reconstruction off by default; paper App. D says the main text does not use it).

N:M (lines 389-401, default: --reallocation off): "Directly N:M": in every block of prune_m consecutive inputs of a
row, prune the prune_n lowest scores (torch.topk largest=False on S[:, ii:ii+m].float()). Here prune_lib.select_mask
does the same topk on all blocks at once. The paper's Table 4 / Table 10 "2:4" column is this; "2:4+CP" (channel
permutation, --reallocation --lsa) is the separate stem ria_permute (published/ria_permute.py), which reuses
channel_permutation() below.

Setting (main.py defaults): 128 C4 windows of seqlen 2048, seed 0, sequential layer-by-layer pruning (the inputs of
layer i come from the pruned layers < i), every nn.Linear of the decoder layers, uniform sparsity.

Deviations from the official run:
  - N:M blocks are selected with one vectorised topk over (rows, cols/m, m) instead of the per-block loop; same
    selection except possibly the tie-break between exactly equal scores inside a block;
  - the threshold sort runs on the layer's device (official: flatten().cuda(), threshold .cpu(); same value);
  - calibration windows: the official get_c4 reads a local copy of the same allenai/c4 en shard
    c4-train.00000-of-01024 with the same random.seed(seed) sampling as the harness (lib/data.py lines 85-110),
    but tokenises with use_fast=False (main.py line 76); the harness uses the tokenizer common.load_model returns;
  - LLaMA layer kwargs: the official Catcher keeps attention_mask/position_ids only (transformers 4.3x); the harness
    passes the captured position embeddings (transformers 5.x), same computation.

Self-contained copy: `select_mask` is copied verbatim from experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py
(the original file did `import prune_lib`); every other function is the original published/ria.py. 
The file is loaded by `submission/llm weight prunning/harness/prune_bench.py` (importlib from its path).
"""
import torch

NAME = "ria"
GROUP = "layer"            # per weight matrix (official default; --per_outneuron off)
NEEDS = ("sqnorm",)        # Wanda's scaler_row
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


# ---------------------------------------------------------------- score
def relative_importance(W):
    """RI, lib/prune.py line 156 (ri) == first factor of line 239 (ria); same op order, in W's dtype."""
    return torch.abs(W) / torch.sum(torch.abs(W), dim=0) + torch.abs(W) / torch.sum(torch.abs(W), dim=1).reshape(-1, 1)


def metric(W, stats, a=A):
    """W_metric of line 239: RI * sqrt(scaler_row) ** a (scaler_row fp32 -> result fp32)."""
    return relative_importance(W) * (torch.sqrt(stats["sqnorm"].reshape((1, -1)))) ** a


def score(W, stats, ctx):
    """Score API (higher = keep) for callers that use score(); prune_calibrated uses prune() below."""
    return metric(W, stats).float()


# ---------------------------------------------------------------- masks
def official_mask(S, sparsity, per_outneuron=PER_OUTNEURON):
    """Lines 403-410: per-row stable sort (per_outneuron) or per-matrix threshold S <= sorted[int(numel * sparsity)]."""
    W_mask = torch.zeros_like(S, dtype=torch.bool)
    if per_outneuron:
        idx = torch.sort(S, dim=-1, stable=True)[1][:, :int(S.shape[1] * sparsity)]
        return W_mask.scatter_(1, idx, True)
    thresh = torch.sort(S.flatten())[0][int(S.shape[0] * S.shape[1] * sparsity)]
    return S <= thresh


def nm_mask(S, prune_n, prune_m):
    """Lines 391-395 ("Directly N:M"): prune_n lowest of every prune_m consecutive inputs of each row."""
    return select_mask(S.float(), 0.5, "row", prune_n, prune_m)


def _lexsort(keys, dim=-1):
    """lib/prune.py lines 22-27."""
    idx = keys[0].argsort(dim=dim, stable=True)
    for k in keys[1:]:
        idx = idx.gather(dim, k.gather(dim, idx).argsort(dim=dim, stable=True))
    return idx


def _lsa_blocks(name, fast):
    """Lines 305-315: number of independent channel communities for --fast (F.2 of the paper), else 1."""
    if not fast:
        return 1
    if name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        return 4
    if "up_proj" in name or "gate_proj" in name:
        return 8
    return 16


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


# ---------------------------------------------------------------- harness hook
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


def prune(lin, stats, ctx):
    apply(lin, stats, ctx)
