"""DSnoT on top of the Wanda mask (prune_method DSnoT, initial_method wanda), LLaMA path.

Paper : Zhang et al., "Dynamic Sparse No Training: Training-Free Fine-tuning for Sparse LLMs", ICLR 2024,
        arXiv 2310.08915 (papers/dsnot_2310.08915.pdf).
Code  : github.com/zyxxmu/DSnoT @ 26162b71aef5c8fee7775d5a32546d7243c6cb88 (repos/dsnot), lib/prune.py prune_DSnoT,
        lib/layerwrapper.py WrappedGPT.

Exact rule of the official code (line numbers in repos/dsnot):
  statistics, per nn.Linear input column j, accumulated per calibration window (layerwrapper.py:37-60, fp32):
    scaler_row_j     = mean over windows of sum_t x_tj^2            (Wanda's ||X_j||^2; harness stats["sqnorm"])
    sum_metric_row_j = mean over windows of sum_t x_tj              (running average, layerwrapper.py:56,60)
    var_j            = token-weighted mean of the PER-WINDOW population variances (unbiased=False) of x_j
                       (layerwrapper.py:49-51) -- pooled within-window variance, NOT the variance over all tokens
  per linear (prune.py:483-855):
    DSnoT_metric = W * sum_metric_row                    (signed expected contribution of W_ij to output i)
    initial mask = Wanda: |W| * sqrt(scaler_row), per row stable sort, lowest int(cols * s) pruned (667-688)
    if name.split(".")[0] == skip_layer (default "mlp") or name.split(".")[1] == skip_sub_layer: keep Wanda mask
    else, independently for every output row r (vectorized):
      err_r   = sum over pruned j of DSnoT_metric_rj  (reconstruction error E[dense - sparse], 690-699)
      grow order  = stable ascending sort over ALL columns of (DSnoT_metric masked to the pruned set, 0 on kept)
                    / var_j ** pow_of_var_regrowing                                        (690-709)
      prune order = kept weights in ascending Wanda order, then reordered by return_reorder_indice (109-153):
                    first the kept j with DSnoT_metric < 0 (ascending Wanda), then those with DSnoT_metric > 0 in
                    descending Wanda order (so the tail end is the smallest-Wanda positive one)   (711-722)
      two pointers per order (front, back); for at most max_cycle_time = 50 cycles (757-852):
        grow  = front of grow order if err <= 0 else back (Eq. 2: argmax/argmin W E[A]/Var by the sign of err)
        prune = front of prune order if err >= 0 else back (Eq. 3: smallest Wanda among kept weights whose
                contribution has the opposite sign of err); both pointers advance even for finished rows
        update_r = update_r and |err_r| > update_threshold (0.1)            [and sign(err_after) == sign(err_0)
                   only if without_same_sign == "False"; default "True" -> no sign check]   (826-838)
        mask[prune] = update_r ; mask[grow] = not update_r ; err += update_r * (DSnoT[prune] - DSnoT[grow])
      the loop stops when no row updates any more.
  N:M (prune.py:520-665): Wanda N:M mask (torch.sort per block, n lowest), same grow order; the pruned weight is the
    lowest-Wanda still-kept weight in the M-block of the grown weight (keeps N:M), sign check ALWAYS applied,
    initial_metric of pruned/used entries set to max+1 (= inf, since the max is taken after the inf fill, 579-580).
  Defaults (main.py:42-49, README): max_cycle_time 50, update_threshold 0.1, pow_of_var_regrowing 1,
    skip_layer "mlp" (=> DSnoT only refines self_attn q/k/v/o; mlp keeps the plain Wanda mask),
    skip_sub_layer "no_skip", without_same_sign "True". Calibration 128 C4 windows x 2048 tokens, seed 0.
  update_threshold is in units of DSnoT_metric = W * (per-window token sum), so it scales with the window length.

Harness mapping: score() = Wanda, GROUP "row" (select_mask == the official stable sort), refine() = the DSnoT loop
above, EXTRA accumulators replicate WrappedGPT.sum_metric_row and WrappedGPT.var operation by operation.
Hyper-parameters can be overridden with environment variables DSNOT_MAX_CYCLE, DSNOT_THRESHOLD, DSNOT_POW_VAR,
DSNOT_SKIP_LAYER, DSNOT_SKIP_SUB_LAYER, DSNOT_WITHOUT_SAME_SIGN ("True"/"False") (read at import).

N:M: refine() rebuilds the initial mask exactly as the official code does (official_nm_mask: torch.sort per column
slice for refined layers, torch.topk per slice for skipped ones) instead of using the harness select_mask (topk on a
reshape), which breaks exact Wanda ties (zero weights, zero input channels) differently from torch.sort
(verifier fix, Oct 28; see tests/test_dsnot_wanda_verify.py).
Deviations from the official code: none in the math; statistics are fed per window by the harness hooks (same values,
the official accumulation is reproduced in fp32 op for op); layer forwards via the harness capture (transformers 5).

Self-contained copy: nothing to inline: the original published/dsnot_wanda.py imports only os and torch; this is a
verbatim copy. 
The file is loaded by `submission/llm weight prunning/harness/prune_bench.py` (importlib from its path).
"""
import os

import torch

NAME = "dsnot_wanda"
GROUP = "row"
NEEDS = ("sqnorm",)

MAX_CYCLE = int(os.environ.get("DSNOT_MAX_CYCLE", 50))
THRESHOLD = float(os.environ.get("DSNOT_THRESHOLD", 0.1))
POW_VAR = float(os.environ.get("DSNOT_POW_VAR", 1))
SKIP_LAYER = os.environ.get("DSNOT_SKIP_LAYER", "mlp")            # "no_skip" | "mlp" | "self_attn"
SKIP_SUB_LAYER = os.environ.get("DSNOT_SKIP_SUB_LAYER", "no_skip")
WITHOUT_SAME_SIGN = os.environ.get("DSNOT_WITHOUT_SAME_SIGN", "True") == "True"


# ---- statistics: WrappedGPT.add_batch (layerwrapper.py:37-60), one call per calibration window ------------------
def _sum_init(cols, dev):
    return {"n": 0, "s": torch.zeros(cols, device=dev)}


def _sum_update(st, x):
    inp = x.t()                                   # (cols, tokens) fp32, as WrappedGPT
    st["s"] *= st["n"] / (st["n"] + 1)            # tmp = inp.shape[0] = 1 window per forward
    st["n"] += 1
    st["s"] += torch.sum(inp, dim=1) / st["n"]
    return st


def _var_init(cols, dev):
    return {"nt": 0, "v": torch.zeros(cols, device=dev)}


def _var_update(st, x):
    inp = x.t()
    v = torch.var(inp, dim=1, unbiased=False, keepdim=True)
    num = inp.shape[1]
    st["v"] = v if st["nt"] == 0 else (st["v"] * st["nt"] + v * num) / (st["nt"] + num)
    st["nt"] += num
    return st


EXTRA = {
    "dsnot_sum": (_sum_init, _sum_update, lambda st, t, w: st["s"]),
    "dsnot_var": (_var_init, _var_update, lambda st, t, w: st["v"].reshape(-1)),
}


def score(W, stats, ctx):
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


def skipped(name, skip_layer=None, skip_sub_layer=None):
    parts = name.split(".")
    skip_layer = SKIP_LAYER if skip_layer is None else skip_layer
    skip_sub_layer = SKIP_SUB_LAYER if skip_sub_layer is None else skip_sub_layer
    return parts[0] == skip_layer or (len(parts) > 1 and parts[1] == skip_sub_layer)


def reorder_index(x):
    """prune.py:109-153 return_reorder_indice: negatives in order, then positives in reversed order (zeros -> 0)."""
    n = x.shape[1]
    ar = torch.arange(0, n, device=x.device).to(torch.float64).repeat(x.shape[0], 1)
    pos, neg = ar.clone(), ar.clone()
    pos[~(x > 0)] = float("inf")
    neg[~(x < 0)] = float("inf")
    pos = torch.flip(torch.sort(pos, dim=1)[0], dims=[1])
    neg = torch.sort(neg, dim=1)[0]
    pos[pos == float("inf")] = 0
    neg[neg == float("inf")] = 0
    return (pos + neg).to(torch.int64)


def _step(ptr, side):
    """read pointer `side` (0 = front, +1 per use; 1 = back, -1 per use) of every row and advance it."""
    i = ptr.gather(1, side)
    ptr.scatter_(1, side, i + 1 - 2 * side)
    return i


def _pointers(rows, last, dev):
    p = torch.zeros((rows, 2), device=dev, dtype=torch.long)
    p[:, 1] = last
    return p


@torch.no_grad()
def dsnot_refine(mask, dsnot, wanda, var, prune_n=0, prune_m=0, max_cycle=MAX_CYCLE, threshold=THRESHOLD,
                 pow_var=POW_VAR, without_same_sign=WITHOUT_SAME_SIGN):
    """mask: bool (rows x cols), True = pruned (initial Wanda mask). dsnot = W * sum_metric_row, wanda = |W| sqrt(
    scaler_row), var: per column. Returns the refined mask (same number of pruned weights per row)."""
    rows, cols = mask.shape
    dev = mask.device
    mask = mask.clone()
    grow = dsnot.masked_fill(~mask, 0)
    err = torch.sum(grow, dim=1, keepdim=True)
    sign0 = torch.sign(err)
    if pow_var:
        grow /= torch.pow(var.reshape((1, -1)), pow_var)
    grow_order = torch.sort(grow, dim=1, stable=True)[1]
    gptr = _pointers(rows, cols - 1, dev)
    update = torch.ones_like(err, dtype=torch.bool)

    if prune_n:
        im = wanda.masked_fill(mask, float("inf"))
        im_max = torch.max(im, dim=1, keepdim=True)[0] + 1
        offs = torch.arange(0, prune_m, device=dev).reshape(1, -1)
        for _ in range(max_cycle):
            if not update.any():
                break
            g = grow_order.gather(1, _step(gptr, (err > 0).long()))
            g_val = dsnot.gather(1, g)
            start = g - g % prune_m
            p = torch.topk(im.gather(1, start + offs), 1, dim=1, largest=False)[1] + start
            p_val = dsnot.gather(1, p)
            update = update & (sign0 == torch.sign(err + p_val - g_val)) & (abs(err) > threshold)
            im.scatter_(1, p, im_max)
            mask.scatter_(1, p, update)
            mask.scatter_(1, g, ~update)
            err += torch.where(update, p_val, torch.zeros_like(p_val))
            err -= torch.where(update, g_val, torch.zeros_like(g_val))
        return mask

    n_keep = cols - int(mask[0].sum())
    kept = torch.sort(wanda.masked_fill(mask, float("inf")), dim=1, stable=True)[1][:, :n_keep]
    prune_order = kept.gather(1, reorder_index(dsnot.gather(1, kept)))
    pptr = _pointers(rows, n_keep - 1, dev)
    for _ in range(max_cycle):
        if not update.any():
            break
        g = grow_order.gather(1, _step(gptr, (err > 0).long()))
        g_val = dsnot.gather(1, g)
        p = prune_order.gather(1, _step(pptr, (err < 0).long()))
        p_val = dsnot.gather(1, p)
        update = update & (abs(err) > threshold)
        if not without_same_sign:
            update = update & (sign0 == torch.sign(err + p_val - g_val))
        mask.scatter_(1, p, update)
        mask.scatter_(1, g, ~update)
        err += torch.where(update, p_val, torch.zeros_like(p_val))
        err -= torch.where(update, g_val, torch.zeros_like(g_val))
    return mask


def official_nm_mask(wanda, n, m, use_sort):
    """The official N:M initial mask, block by block on column slices (prune.py:524-528 skipped layers: torch.topk;
    prune.py:533-557 refined layers: torch.sort, not stable). harness select_mask uses topk on a reshape, which breaks
    exact ties (e.g. zero weights / zero input channels) differently from torch.sort, so it is rebuilt here."""
    mask = torch.zeros_like(wanda, dtype=torch.bool)
    for ii in range(0, wanda.shape[1], m):
        tmp = wanda[:, ii:(ii + m)].float()
        idx = torch.sort(tmp, dim=1)[1][:, :n] if use_sort else torch.topk(tmp, n, dim=1, largest=False)[1]
        mask.scatter_(1, ii + idx, True)
    return mask


def refine(W, mask, stats, ctx, skip_layer=None):
    n, m = ctx.get("prune_n", 0), ctx.get("prune_m", 0)
    wanda = W.abs() * torch.sqrt(stats["sqnorm"].reshape((1, -1)))
    skip = skipped(ctx["name"], skip_layer=skip_layer)
    if n:
        mask = official_nm_mask(wanda, n, m, use_sort=not skip)
    else:
        counts = mask.sum(1)
        assert bool((counts == int(W.shape[1] * ctx["sparsity"])).all()), "DSnoT expects the per-row Wanda mask"
    if skip:
        return mask
    dsnot = W * stats["dsnot_sum"].reshape((1, -1))
    return dsnot_refine(mask, dsnot, wanda, stats["dsnot_var"], n, m)
