"""Thanos: block-wise OBS pruning with a dynamic global Wanda mask and a joint multi-weight update per row.

Paper : Ilin, Richtarik, "Thanos: A Block-wise Pruning Algorithm for Efficient Large Language Model Compression",
        arXiv 2504.05346 (arXiv only). Algorithm 1 "Thanos pruning algorithm (Unstructured)", Sec. 3; the update rule is
        the closed form  dW_k = -u R_hat^{-1} R  (eq. several_weights_partial_1_delta_w_2, Sec. 3.1) with
        R = rows q_1..q_s of H^{-1}, R_hat = R[:, q_1..q_s], u = the s weights of row k to remove; the mask is psi_X
        (eq. psi_def): the r smallest |W_ij| ||X_j||_2 over the still unpruned columns ("global residual mask").
Code  : github.com/vectozavr/thanos @ ee4910891ecf, lib/thanos.py class Thanos (add_batch 88-116, snap 440-531,
        __unstructured 226-323, __structured_n_m 326-358, structured_n_m_sparsity_mask 46-64), lib/prune.py
        prune_thanos 487-635 (snap call 602-610), main.py 146-148 (the call that sets the hyperparameters).

Exact official rule (prune_thanos / snap / __unstructured), sequentially over the decoder layers: 128 random 2048-token
C4-train windows (seed 0, lib/data.py get_c4) are captured at decoder layer 0 and pushed layer by layer through the
ALREADY PRUNED layers; every nn.Linear of a layer gets a forward hook -> Thanos.add_batch (one window per call):
    H *= n / (n + 1);  scaler_row *= n / (n + 1);  n += 1                                   (thanos.py 104-109)
    scaler_row += ||X_j||_2^2 / n;   H += (sqrt(2 / n) X^T)(sqrt(2 / n) X^T)^T               (111, 115-116; fp32)
  i.e. H = 2/N sum_windows X^T X (SparseGPT's Hessian) and scaler_row = Wanda's WrappedGPT.scaler_row.
Then snap(sparsity, prune_n, prune_m, percdamp=0.01, blocksize=512, v_blocksize=256, adaptive_blocksize=False,
structured=False, perc_outliers=0.0) on the fp32 copy W (rows x cols):
    dead = diag(H) == 0;  H[dead, dead] = 1;  W[:, dead] = 0;  H += 0.01 mean(diag H) I;  Hinv = inv(H)   (469-479)
    zeros = 0
    for every block of columns [i1, i2), i2 = min(i1 + 512, cols):                                   (509-516)
      __unstructured(W, Hinv, i1, i2, zeros, sparsity, v_blocksize):                                 (226-323)
        A = |W[:, i1:]| * sqrt(scaler_row[i1:])                                 Wanda metric of the REMAINING columns
        r = int(sparsity * rows * cols - zeros)                                 weights still to remove in this matrix
        glob_mask = the r smallest A (torch.topk largest=False on the flattened metric; one global threshold over
                    all remaining columns and all rows); mask = glob_mask[:, :i2 - i1]; zeros += mask.sum()
        per row k: q = column indices of mask[k] (padded with -1 to the max count s_max over rows), u = W1[k, q]
        in row blocks of v_blocksize = 256 rows:  R = Hinv[q]^T (cols_rem x s_max per row), R_hat = R[q] (s_max x
          s_max, padded rows/cols set to identity), lambda = solve(R_hat, u),  W[rows, i1:] -= R lambda   (297-318)
        W[:, i1:i2][mask] = 0                                                                        (321)
      Hinv = inv(H[i2:, i2:])          (the inverse of the damped Hessian restricted to the remaining columns, 516)
    weight <- W cast back to fp16                                                                     (527)
  N:M (prune_n != 0, 514-515, __structured_n_m 326-358): per block, mask = the prune_n lowest Wanda metric of every
  prune_m consecutive columns of a row (structured_n_m_sparsity_mask), then the same R / R_hat solve with exactly
  blocksize * prune_n / prune_m indices per row (no padding), then zero the mask. The row permutation by
  sum(W^2 X_sq) and the outlier-row exclusion (481-492, 521-522) only matter for perc_outliers > 0: main.py passes
  perc_outliers=0.0 for every non-"structured" run, so no row is treated as an outlier.
Hyperparameters (all from main.py:146-148 and the snap call prune.py:602-610): blocksize 512, v_blocksize 256,
percdamp 0.01, adaptive_blocksize False, perc_outliers 0.0; use_constant_mask False and use_global_mask True are
hard-coded flags (thanos.py 497, 231). The paper (Sec. 4, "In Thanos, we used a block size of B = 128 for
unstructured sparsity") disagrees with the code's 512; the code decides here: BLOCKSIZE = 512.

Harness mapping: NAME "thanos", NEEDS = ("sqnorm",) (= scaler_row, bit-identical accumulation in prune_core.Stats),
EXTRA = {"hessian": ...} re-implements add_batch's H (one window per call, fp32, same running mean and sqrt(2/n)
scaling as the SparseGPT port, whose accumulator was verified bit-exact against the vendored add_batch);
prune(lin, stats, ctx) runs snap's unstructured / N:M path above and writes lin.weight in place. The harness's
layer loop (capture at layer 0, hooks on every linear, prune all linears of the layer, rerun the pruned layer) is
prune_thanos's loop.

Paper numbers: the paper reports LLaMA-2 7B, not LLaMA-1 7B: unstructured 50 % WikiText-2 perplexity 6.96 (Table
"WikiText perplexity of pruned LLaMA-2 and LLaMA-3 models"; SparseGPT 7.02, Wanda 6.92), 2:4 10.81, 4:8 8.41 (alpha=0).

DEVIATIONS = see the module constant below.
"""
import math

import torch

NAME = "thanos"
NEEDS = ("sqnorm",)
BLOCKSIZE = 512          # main.py:148 blocksize=512 (paper Sec. 4 says B = 128 for unstructured; the code decides)
V_BLOCKSIZE = 256        # main.py:148 v_blocksize=256 (rows solved at once)
PERCDAMP = 0.01          # prune.py:605
VRAM = "30G"             # 13.5 GB weights + Hinv/H of down_proj (0.5 GB each) + R (256 x 11008 x s_max fp32, <= 5.8 GB)
TIMEOUT = "6h"
VERBOSE = False

DEVIATIONS = """
1. Hessian accumulation: stats["hessian"] re-implements Thanos.add_batch (thanos.py 104-116) on the harness's
   (tokens x cols) fp32 hook input, one window per call; same running mean, same sqrt(2 / n) scaling, same fp32
   zeros start (fp16 -> fp32 is exact, so transposing before or after the cast gives the same numbers). X_squared_sum
   (113) is not accumulated: it is only read by the structured (whole-column) path, which is not run.
2. torch.cuda.synchronize() (527, timing only) is guarded by torch.cuda.is_available() for the CPU test; the two
   "Layer pruning time" prints are dropped.
3. The last block: the official code recomputes Hinv = inv(H[i2:, i2:]) also after the final block (an inverse of an
   empty matrix); here it is skipped. The row-block loop `range(rows // v_blocksize + 1)` with the `r1 > rows` guard
   is written as range(0, rows, v_blocksize): the official extra iteration at r1 == rows is an empty no-op.
   A block whose mask is empty (s_max = 0) is skipped (the official code would build 0-sized systems).
4. N:M: at perc_outliers = 0.0 the official snap still permutes the rows by sum(W^2 X_sq) and prunes
   non_outlier_W = W[:-(0 + 1)], i.e. it leaves the LAST row (in permuted order) dense (thanos.py 492, 515). The rows
   are independent given Hinv, so the permutation changes nothing; the one dense row is an off-by-one of the official
   code and is NOT reproduced: every row is pruned. The unstructured path (the run of this benchmark) is unaffected.
5. Hyperparameters are the official main.py call (blocksize 512, v_blocksize 256); the paper text says B = 128 for
   unstructured. Override via the module constants BLOCKSIZE / V_BLOCKSIZE.
6. Evaluation: the official eval_ppl uses the WikiText-2 test split of the Wanda loader (lib/eval.py), as the
   harness does; the paper calls it the validation set. C4 perplexity is not reported by the paper.
7. TF32: lib/sparsegpt.py:9-10 (imported by lib/prune.py) sets torch.backends.cuda.matmul.allow_tf32 = False at
   import, so the official inv / solve / bmm ran in IEEE fp32; PyTorch's default is already False and prune() only
   asserts it (no import-time side effect, as the contract requires).
"""


# ---- "hessian" accumulator: Thanos.add_batch lines 104, 109, 115-116 (one window = one call, tmp = 1) ----
def hessian_init(cols, device):
    return (torch.zeros((cols, cols), device=device), 0)


def hessian_update(state, x2d):
    H, nsamples = state
    tmp = 1
    H *= nsamples / (nsamples + tmp)
    nsamples += tmp
    inp = math.sqrt(2 / nsamples) * x2d.reshape((-1, x2d.shape[-1])).t().float()
    H += inp.matmul(inp.t())
    return (H, nsamples)


def hessian_finish(state, tokens, windows):
    H, nsamples = state
    if nsamples != windows:
        raise RuntimeError(f"hessian accumulator saw {nsamples} windows, harness counted {windows}")
    return H


EXTRA = {"hessian": (hessian_init, hessian_update, hessian_finish)}


def structured_n_m_sparsity_mask(tmp, prune_n, prune_m):
    """thanos.py 46-64: the prune_n smallest of every prune_m consecutive entries of a row."""
    rows, cols = tmp.shape
    num_chunks = cols // prune_m
    reshaped = tmp.reshape(rows, num_chunks, prune_m)
    _, indices = torch.topk(reshaped, prune_n, dim=2, largest=False)
    chunk_mask = torch.zeros_like(reshaped, dtype=torch.bool)
    chunk_mask.scatter_(2, indices, True)
    return chunk_mask.reshape(rows, num_chunks * prune_m)


def _solve_rows(W, Hinv, i1, idx, b, n_valid, v_blocksize):
    """thanos.py 279-318: for row blocks, R = Hinv[idx]^T, R_hat = R[idx] (padded part -> identity), lambda =
    solve(R_hat, b), W[rows, i1:] -= R lambda.  idx: (rows x s_max) column indices (relative to i1, -1 = padding),
    b: (rows x s_max) the weights to remove, n_valid: (rows,) count of valid indices per row (None = no padding)."""
    rows, s_max = idx.shape
    dev = W.device
    v_blocksize = min(rows, v_blocksize)
    for r1 in range(0, rows, v_blocksize):
        r2 = min(r1 + v_blocksize, rows)
        vb = r2 - r1
        R = Hinv[idx[r1:r2]].transpose(1, 2)                                     # (vb, cols_rem, s_max)
        batch_indices = torch.arange(vb, device=dev).view(-1, 1).expand(-1, s_max)
        R_hat = R[batch_indices, idx[r1:r2]]                                     # (vb, s_max, s_max)
        if n_valid is not None:
            nl = n_valid[r1:r2].unsqueeze(1).unsqueeze(2)
            row_indices = torch.arange(s_max, device=dev).unsqueeze(1).unsqueeze(0).expand(vb, s_max, s_max)
            col_indices = torch.arange(s_max, device=dev).unsqueeze(0).unsqueeze(1).expand(vb, s_max, s_max)
            identity_mask = (row_indices >= nl) & (row_indices == col_indices)
            zero_mask = (row_indices >= nl) | (col_indices >= nl)
            R_hat[zero_mask] = 0
            R_hat[identity_mask] = 1
        lambdas = torch.linalg.solve(R_hat, b[r1:r2]).unsqueeze(2)
        W[r1:r2, i1:] -= torch.bmm(R, lambdas).squeeze(2)


def _unstructured(W, Hinv, i1, i2, zeros, sparsity, scaler_row, v_blocksize):
    """Thanos.__unstructured (thanos.py 226-323) with use_global_mask = True, const_mask = None."""
    rows, cols = W.shape
    dev = W.device
    W1 = W[:, i1:i2]
    blocksize = i2 - i1
    local_W = W[:, i1:]
    glob_tmp = torch.abs(local_W) * torch.sqrt(scaler_row[i1:]).reshape((1, -1))
    estimate_zeros = int(sparsity * rows * cols - zeros)
    _, indices = torch.topk(glob_tmp.flatten(), estimate_zeros, largest=False)
    glob_mask = torch.zeros_like(local_W, dtype=torch.bool)
    glob_mask.view(-1)[indices] = True
    mask = glob_mask[:, :blocksize]
    new_zeros = int(mask.sum().item())
    num_lambdas = mask.sum(dim=1)
    max_non_zeros = int(num_lambdas.max().item())
    if max_non_zeros == 0:
        return new_zeros
    cols_indices = torch.nonzero(mask, as_tuple=False)[:, 1]
    padded = torch.full((rows, max_non_zeros), -1, dtype=torch.int64, device=dev)
    range_tensor = torch.arange(max_non_zeros, device=dev).expand(rows, max_non_zeros)
    valid_entries = range_tensor < num_lambdas.unsqueeze(1)
    padded.masked_scatter_(valid_entries, cols_indices)
    valid = padded >= 0
    b = torch.zeros((rows, max_non_zeros), dtype=W1.dtype, device=dev)
    b[valid] = W1[torch.arange(rows, device=dev).unsqueeze(1), padded][valid]
    _solve_rows(W, Hinv, i1, padded, b, num_lambdas, v_blocksize)
    W1[mask] = 0
    return new_zeros


def _structured_n_m(W, Hinv, i1, i2, prune_n, prune_m, scaler_row, v_blocksize):
    """Thanos.__structured_n_m (thanos.py 326-358), every row pruned (see DEVIATIONS 4)."""
    rows = W.shape[0]
    W1 = W[:, i1:i2]
    blocksize = i2 - i1
    tmp = torch.abs(W1) * torch.sqrt(scaler_row[i1:i2].reshape((1, -1)))
    mask = structured_n_m_sparsity_mask(tmp, prune_n, prune_m)
    indices = torch.arange(0, blocksize, device=W.device).unsqueeze(0).repeat(rows, 1)
    indices_to_remove = indices[mask].reshape(rows, -1)
    b = W1[mask].reshape(rows, -1)
    _solve_rows(W, Hinv, i1, indices_to_remove, b, None, v_blocksize)
    W1[mask] = 0


@torch.no_grad()
def thanos_snap(W, H, scaler_row, sparsity, prune_n=0, prune_m=0, blocksize=BLOCKSIZE, v_blocksize=V_BLOCKSIZE,
                percdamp=PERCDAMP):
    """Thanos.snap (thanos.py 440-531) for an fp32 W (rows x cols), H (cols x cols, modified in place), scaler_row."""
    rows, cols = W.shape
    dev = W.device
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=dev)
    H[diag, diag] += damp
    Hinv = torch.linalg.inv(H)
    zeros = 0
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        if prune_n == 0:
            zeros += _unstructured(W, Hinv, i1, i2, zeros, sparsity, scaler_row, v_blocksize)
        else:
            if (i2 - i1) % prune_m:
                raise ValueError(f"block of {i2 - i1} columns is not a multiple of prune_m = {prune_m}")
            _structured_n_m(W, Hinv, i1, i2, prune_n, prune_m, scaler_row, v_blocksize)
        if i2 < cols:
            Hinv = torch.linalg.inv(H[i2:, i2:])
    return W


@torch.no_grad()
def prune(lin, stats, ctx):
    W = lin.weight.data
    if W.is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32, "Thanos ran fp32 matmuls without TF32 (lib/sparsegpt.py:9)"
    Wf = W.clone().float()
    H = stats["hessian"]
    thanos_snap(Wf, H, stats["sqnorm"], ctx["sparsity"], prune_n=ctx.get("prune_n", 0), prune_m=ctx.get("prune_m", 0),
                blocksize=BLOCKSIZE, v_blocksize=V_BLOCKSIZE, percdamp=PERCDAMP)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    W.copy_(Wf.reshape(W.shape).to(W.dtype))
    stats["hessian"] = None
    del H, Wf
    if VERBOSE:
        print(f"thanos layer {ctx.get('layer')} {ctx.get('name')}: sparsity {(W == 0).float().mean().item():.4f}", flush=True)
