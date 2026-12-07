"""TRIM on Wanda + OWL: per-output-row sparsity ratios found by an iterative cosine-similarity search, Wanda metric,
OWL per-block sparsity (the paper's main configuration "OWL + TRIM").

Paper : Beck, Rudman, Eickhoff, "TRIM: Achieving Extreme Sparsity with Targeted Row-wise Iterative Metric-driven
        Pruning", arXiv 2505.16743 (arXiv only). Algorithm 1 "Iterative Dimension-Wise Sparsity Adjustment"
        (alg:dimwise_sparsity); the learning-rate search is Sec. 3 ("To determine the optimal sparsity distribution
        ... stopping when a larger alpha no longer improves q_best ... we use a negative learning rate"); the 95 %
        per-row cutoff is App. "Implementation Details / Sparsity Cutoff".
Code  : github.com/flobk/TRIM @ effcd518d2ab, lib/trim.py (calculate_row_wise_sparsities 3-43,
        get_sparsities_iterative 45-84, prune_matrix 86-96, calc_qmetric 98-124, calc_qmetric_dimwise 126-137,
        cosine_similarity 154-166), lib/prune.py prune_wanda 161-353 (TRIM branch 228-272), prune_wanda_outlier
        355-470 (OWL), lib/layerwrapper.py WrappedGPT (gather_inputs: 42), main.py 33-72 (defaults).
        README run command: main.py --prune_method wanda_owl --use_trim --sparsity_ratio S --Lamda L --Hyper_m M.

Exact official rule (prune_wanda_outlier -> prune_wanda(trim=True)):
  OWL pre-pass on the DENSE model (prune.py 366-456): the C4-train windows are run layer by layer through the unpruned
  blocks; for block l, the Wanda metrics A = |W| * sqrt(scaler_row) of all its linears are concatenated on the CPU and
      D_l = 100 * #{A > M * mean(A)} / numel(A)                                  (check_outlier_mean, 34-45)
      r = (D - min D) * (1 / (max D - min D) * lambda * 2);  r = r - mean(r) + (1 - S)      (454-455, numpy)
      S_l = 1 - r_l, repeated for every linear of the block (467);  S_l <= 0 -> 0.01       (231-232)
  Pruning pass (prune.py 185-353), sequentially, inputs from the already pruned blocks; per nn.Linear (228-272):
      W = weight.float();  A = |weight| * sqrt(scaler_row);  sorted_idx = argsort(A, dim=-1, stable)   (234-237)
      X = the LAST TOKEN of the layer input of every calibration window, fp32, (cols x nsamples)      (layerwrapper 42)
      S_row, _ = calculate_row_wise_sparsities(S_l, W, X, sorted_idx)                                 (263)
      S_row = clip(S_row, 0, 0.95);  S_row = S_row - mean(S_row) + S_l                                 (265-267)
      mask = ~prune_matrix(ones, sorted_idx, S_row): row i prunes its int(cols * S_row_i) lowest-A weights  (270)
      weight[mask] = 0                                                                                 (271)
  calculate_row_wise_sparsities (trim.py 3-43): Y = W X; baseline q = cosine(Y, Y_hat(uniform S_l)) over the whole
  flattened matrix (qmetric "cosim_flat", float64); for lr in [0.01, 0.02, 0.04, 0.08, 0.12, 0.16]: run
  get_sparsities_iterative (ITERATIONS = 10): x = S_l 1; each iteration c = per-row cosine(Y_i, Y_hat_i)
  ("cosim"), c' = (c - min c) / (max c - min c + 1e-6) * 2 lr, c' -= mean(c'), x += c', x = clip(x, 0, 0.95),
  x = x - mean(x) + S_l; keep the x with the best q. Stop the lr sweep when an lr does not beat the previous lr's best;
  if no positive lr beat the uniform baseline, try [-0.01, -0.02, -0.04] the same way (forbid_neg_lr False). Return
  the best x (uniform S_l if nothing beat the baseline).
  N:M: with --use_trim the official branch never reads prune_n/prune_m (228-272), i.e. 2:4 + TRIM is row-wise
  unstructured; here N:M raises instead (the harness refuses allocate() + N:M anyway).
Hyperparameters: qmetric "cosim_flat", qmetric_dimwise "cosim", iterations 10, forbid_neg_lr False, input_recalc
False (main.py 51-56, README command); OWL (M, lambda) per model from the paper's Table "Hyperparameters for the
layerwise sparsity allocation methods": LLaMA-2-7B (5, 0.20), LLaMA-2-13B (5, 0.15) (tuned at 70 %, one seed, and
used for every sparsity in the paper). main.py's own defaults (Lamda 0.05, Hyper_m 7) are not the paper's.
Calibration: nsamples_calibration = nsamples_layerwise = 256 (main.py 41, 64), seed 0, C4 train shard 00000.

Harness mapping: NEEDS = ("sqnorm",) (= WrappedGPT.scaler_row), EXTRA["last_tok"] collects inp[:, -1] of every window
(layerwrapper.py 42); layer_summary()/allocate() = the OWL pre-pass (prune_core.allocate_sparsity runs the dense
pass and hands ctx["sparsity"] = S_l to prune()); prune(lin, stats, ctx) = lines 228-272 above.

Paper numbers (WikiText-2, the paper says "validation", lib/eval.py evaluates the Wanda test split): LLaMA-2-7B 50 %
OWL 7.24 -> OWL + TRIM 7.15 (Table "Perplexity results ... 50 % and 60 %"); uniform Wanda 6.92 -> Wanda + TRIM 6.88
(App. "TRIM without Layerwise Sparsity Allocation"). No LLaMA-1 7B result.

DEVIATIONS = see the module constant below.
"""
import os

import numpy as np
import torch

NAME = "trim_owl_wanda"
NEEDS = ("sqnorm",)
QMETRIC, QMETRIC_DIMWISE, ITERATIONS = "cosim_flat", "cosim", 10        # main.py 51, 52, 56
POS_LRS, NEG_LRS, FORBID_NEG_LR = (0.01, 0.02, 0.04, 0.08, 0.12, 0.16), (-0.01, -0.02, -0.04), False   # trim.py 17, 30
MAX_ROW_SPARSITY = 0.95                                                 # trim.py 57, prune.py 265
# OWL (M, lambda) from the paper's hyperparameter table, keyed by decoder-block count: 32 -> LLaMA-2-7B, 40 -> 13B
HPARAMS = {32: (5.0, 0.20), 40: (5.0, 0.15)}
DEFAULT = (5.0, 0.20)
M_OVERRIDE = float(os.environ["TRIM_OWL_M"]) if os.environ.get("TRIM_OWL_M") else None
LAMBDA_OVERRIDE = float(os.environ["TRIM_OWL_LAMBDA"]) if os.environ.get("TRIM_OWL_LAMBDA") else None
VRAM = "24G"
TIMEOUT = "6h"
VERBOSE = False
LOG = []

DEVIATIONS = """
1. Calibration windows: the official run uses 256 windows (nsamples_calibration and nsamples_layerwise default 256,
   main.py 41/64; the paper's Table "Runtime overhead" sweeps 32-512); the harness hands 128 (the fixed protocol),
   used for both the OWL pre-pass and the pruning pass. TRIM's X therefore has 128 columns (last tokens).
2. OWL hyperparameters: the benchmark model is LLaMA-1 7B, which the paper does not run; (M, lambda) = (5, 0.20) of
   LLaMA-2-7B (same 32-block architecture) are used, as the paper's table does for every sparsity. Override with
   env TRIM_OWL_M / TRIM_OWL_LAMBDA or the module attributes M_OVERRIDE / LAMBDA_OVERRIDE.
3. input_recalc is off (main.py default, README command); the paper's appendix recommends it "for achieving the best
   results" but reports the main tables without stating it; the code's default decides.
4. Equal max/min outlier ratio (all blocks alike): the official numpy allocation divides by zero; a ValueError is
   raised instead (same as the OWL port).
5. X (last tokens) stays on the layer's device instead of a CPU round trip (layerwrapper.py 42 .cpu(), prune.py 261
   .to(dev)); same fp32 values. The repo's other quality metrics (mse, snr, psnr, ...) are not ported: they are
   never selected by the official run.
6. The per-linear diagnostics (prints, sparsities_cache pickle, save_masks) are dropped; LOG keeps the chosen learning
   rate and metrics per linear.
"""


# ---- OWL pre-pass (prune.py 34-45, 424-467), identical to the OWL port ----
def _hparams(n_layers):
    m, lam = HPARAMS.get(n_layers, DEFAULT)
    if M_OVERRIDE is not None:
        m = M_OVERRIDE
    if LAMBDA_OVERRIDE is not None:
        lam = LAMBDA_OVERRIDE
    return m, lam


def wanda_metric(W, stats):
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


def layer_summary(i, Ws, stats, ctx):
    M, _ = _hparams(ctx["n_layers"])
    A = torch.cat([torch.flatten(wanda_metric(Ws[n], stats[n]).cpu()) for n in Ws])
    return float((A > torch.mean(A) * M).sum().item()) / A.numel() * 100


def allocate(summaries, sparsity, ctx):
    _, lam = _hparams(ctx["n_layers"])
    r = np.array(summaries)
    if r.max() == r.min():
        raise ValueError("OWL: all blocks have the same outlier ratio; the official allocation divides by zero")
    r = ((r - r.min()) * (1 / (r.max() - r.min()) * lam * 2))
    r = r - np.mean(r) + (1 - sparsity)
    return [float(1 - x) for x in r]


# ---- last-token inputs (layerwrapper.py 42: input_vectors.append(inp[:, -1]) with inp = (cols x tokens) fp32) ----
def lasttok_init(cols, device):
    return []


def lasttok_update(state, x2d):
    state.append(x2d[-1].detach().clone())
    return state


def lasttok_finish(state, tokens, windows):
    if len(state) != windows:
        raise RuntimeError(f"last-token collector saw {len(state)} windows, harness counted {windows}")
    return torch.stack(state)                 # (windows x cols); prune() transposes to the official (cols x nsamples)


EXTRA = {"last_tok": (lasttok_init, lasttok_update, lasttok_finish)}


# ---- lib/trim.py ----
def cosine_similarity(a, b):
    a_norm = a / (torch.norm(a) + 1e-8)
    b_norm = b / (torch.norm(b) + 1e-8)
    return torch.clamp(torch.sum(a_norm * b_norm), -1.0, 1.0)


def cosine_similarity_dimwise(a, b):
    a_norm = a / (torch.norm(a, dim=1, keepdim=True) + 1e-8)
    b_norm = b / (torch.norm(b, dim=1, keepdim=True) + 1e-8)
    return torch.clamp(torch.sum(a_norm * b_norm, dim=1), -1.0, 1.0)


def calc_qmetric(a, b, metric_type=QMETRIC):
    a, b = a.to(torch.float64), b.to(torch.float64)
    if metric_type == "cosim_flat":
        return cosine_similarity(a, b).item()
    if metric_type == "cosim_dim":
        return cosine_similarity_dimwise(a, b).mean().item()
    raise ValueError(f"qmetric {metric_type} not ported (official default: cosim_flat)")


def calc_qmetric_dimwise(a, b, metric_type=QMETRIC_DIMWISE):
    a, b = a.to(torch.float64), b.to(torch.float64)
    if metric_type == "cosim":
        return cosine_similarity_dimwise(a, b)
    raise ValueError(f"qmetric_dimwise {metric_type} not ported (official default: cosim)")


def prune_matrix(W, sorted_idx, sparsities, device):
    """trim.py 86-96: row i keeps all but its int(width * sparsities_i) lowest-metric entries (sorted_idx ascending)."""
    batch_size, width = W.shape
    mask = torch.ones_like(W, dtype=torch.bool)
    num_prune = (width * sparsities).long()
    row_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, width)
    prune_indices = torch.arange(width, device=device).unsqueeze(0).expand(batch_size, -1)
    prune_mask = prune_indices < num_prune.unsqueeze(1)
    mask[row_indices, sorted_idx] = ~prune_mask
    return W * mask


def get_sparsities_iterative(target_sparsity, W, inputs, sorted_idx, device, learning_rate=0.01):
    """trim.py 45-84 (Algorithm 1 of the paper)."""
    unpruned_outputs = W @ inputs
    x = torch.ones(W.shape[0], device=device) * target_sparsity
    pruned_outputs = prune_matrix(W, sorted_idx, x, device) @ inputs
    best_metric = calc_qmetric(unpruned_outputs, pruned_outputs)
    best_x, best_iter = x.clone(), 0
    for i in range(ITERATIONS):
        qm = calc_qmetric_dimwise(unpruned_outputs, pruned_outputs)
        x_d = (qm - qm.min()) / (qm.max() - qm.min() + 1e-6)
        x_d *= learning_rate * 2
        x_d = x_d - x_d.mean()
        x += x_d
        x[x > MAX_ROW_SPARSITY] = MAX_ROW_SPARSITY
        x[x < 0] = 0
        x = x - x.mean() + target_sparsity
        pruned_outputs = prune_matrix(W, sorted_idx, x, device) @ inputs
        metric_score = calc_qmetric(unpruned_outputs, pruned_outputs)
        if metric_score > best_metric:
            best_metric, best_x, best_iter = metric_score, x.clone(), i
    return best_x, best_metric, best_iter


def calculate_row_wise_sparsities(target_sparsity, W, inputs, sorted_idx, device):
    """trim.py 3-43: learning-rate sweep (positive, then negative if nothing beat the uniform baseline)."""
    best_sparsities = torch.ones(W.shape[0], device=device) * target_sparsity
    unpruned_output = W @ inputs
    pruned_output = prune_matrix(W, sorted_idx, best_sparsities, device) @ inputs
    baseline_metric = calc_qmetric(unpruned_output, pruned_output)
    best_metric, best_learning_rate, best_iter = baseline_metric, None, 0
    best_this_method = float("-inf")
    for learning_rate in POS_LRS:
        sparsities, metric_score, it = get_sparsities_iterative(target_sparsity, W, inputs, sorted_idx, device, learning_rate)
        if metric_score > best_metric:
            best_metric, best_sparsities, best_learning_rate, best_iter = metric_score, sparsities, learning_rate, it
        if metric_score > best_this_method:
            best_this_method = metric_score
        else:
            break
    if best_learning_rate is None and not FORBID_NEG_LR:
        best_this_method = float("-inf")
        for learning_rate in NEG_LRS:
            sparsities, metric_score, it = get_sparsities_iterative(target_sparsity, W, inputs, sorted_idx, device, learning_rate)
            if metric_score > best_metric:
                best_metric, best_sparsities, best_learning_rate, best_iter = metric_score, sparsities, learning_rate, it
            if metric_score > best_this_method:
                best_this_method = metric_score
            else:
                break
    return best_sparsities, {"baseline_metric": baseline_metric, "best_metric": best_metric,
                             "learning_rate": best_learning_rate, "best_iter": best_iter}


# ---- lib/prune.py 228-272 (prune_wanda, TRIM branch) ----
@torch.no_grad()
def prune(lin, stats, ctx):
    if ctx.get("prune_n", 0):
        raise ValueError("TRIM assigns a sparsity per output row; the official --use_trim branch ignores N:M")
    dev = lin.weight.device
    layer_sparsity_ratio = ctx["sparsity"]
    if layer_sparsity_ratio <= 0:
        layer_sparsity_ratio = 0.01
    W = lin.weight.data.float().clone()
    W_metric = torch.abs(lin.weight.data) * torch.sqrt(stats["sqnorm"].reshape((1, -1)))
    sorted_idx = torch.sort(W_metric, dim=-1, stable=True)[1]
    inputs = stats["last_tok"].to(dev).T.float()                       # (cols x nsamples)
    sparsity_list, info = calculate_row_wise_sparsities(layer_sparsity_ratio, W, inputs, sorted_idx, dev)
    sparsity_list[sparsity_list > MAX_ROW_SPARSITY] = MAX_ROW_SPARSITY
    sparsity_list[sparsity_list < 0] = 0
    sparsity_list = sparsity_list - sparsity_list.mean() + layer_sparsity_ratio
    W_mask = ~prune_matrix(torch.ones_like(W_metric), sorted_idx, sparsity_list, dev).bool()
    lin.weight.data[W_mask] = 0
    info.update(layer=ctx.get("layer"), name=ctx.get("name"), target=layer_sparsity_ratio,
                sparsity=(lin.weight.data == 0).float().mean().item())
    LOG.append(info)
    if VERBOSE:
        print(f"trim layer {info['layer']} {info['name']}: lr {info['learning_rate']}, q {info['baseline_metric']:.5f} -> "
              f"{info['best_metric']:.5f}, target {layer_sparsity_ratio:.3f}, sparsity {info['sparsity']:.4f}", flush=True)
    del W, inputs, W_metric, sorted_idx
    stats["last_tok"] = None
