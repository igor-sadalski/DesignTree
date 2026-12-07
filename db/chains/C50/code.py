"""ROSE: SparseGPT with the columns (and 128-column blocks) of "columnar" layers reordered by estimated pruning loss, largest first.

Paper : Su & Wang, "ROSE: Reordered SparseGPT for More Accurate One-Shot Large Language Models Pruning", CPAL 2026 (oral), arXiv 2603.05878
        (Algorithm 1; relative range eq. (rr), column / block reorder eqs.).
Code  : github.com/mingluo-su/ROSE @ 88d922b3f458, lib/prune_zoo/rose.py class ROSE (line numbers below), driver lib/prune.py:103-300
        (statistics of all linears from one forward of the dense layer, prune each, rerun the layer; percdamp 0.01, blocksize 128, prune.py:270-276).

Exact rule:
  Statistics (add_batch 30-52), window n = 1..128 (one call each):  x <- sqrt(2/n) * x;  H <- H (n-1)/n + x x'   (= SparseGPT's Hessian);
      scaler <- scaler (n-1)/n + ||x_j||^2 / n, with the ALREADY rescaled x, i.e. += 2 ||x_j||^2 / n^2: early windows weigh more than in Wanda.
  Pre-pruning: score = |W| sqrt(scaler_j); per block of 128 columns the prune loss = scores <= the block's int(numel * sparsity)-th smallest value;
      column loss = sum over rows of the prune loss, block loss = sum over the block (54-84, fasterprune).
  Columnar test: (max - min of block loss) / max > 0.5 -> order = blocks by descending block loss, columns inside a block by descending column loss;
      otherwise the identity order. H and W are permuted, SparseGPT (blocksize 128, percdamp 0.01, per-block adaptive mask) runs, W is permuted back.
Defaults: blocksize 128, percdamp 0.01 (prune.py:270-276), threshold 0.5 (rose.py, "if relative_range > 0.5" in fasterprune; paper App. "Hyperparameter for Identifying ..."),
nsamples 128 (main.py), seqlen 2048 (prune.py:119).
"""
import math

import torch

DEVIATIONS = """
1. Columnar test: the code divides the range of the block losses by their MAX, the paper (eq. rr) by their MEAN; the code decides.
2. Only the unstructured path (in the N:M path of fasterprune reorder_column is undefined, so a columnar layer would crash).
3. When the column count is not a multiple of 128 the official reorder would index past the last column; such indices are dropped (never happens for
   LLaMA-7B: 4096 and 11008 columns).
4. Calibration windows: the harness's 128 C4-train windows. The official get_c4 (data.py:24-43) uses the same C4 shard, draw sequence and document
   rule, but the slow tokenizer (main.py:30: use_fast=False, unk_token="<unk>") and torch 2.3.1 / transformers 4.51.0 (requirements.txt); the harness
   uses the default fast tokenizer and its own versions (harness-wide), so some windows may differ.
5. cuda.synchronize / printing dropped; numerics otherwise identical fp32 operations.
6. Pre-pruning norm: the code adds ||x_j||^2 / n of the input already rescaled by sqrt(2/n) (rose.py:49-51); the paper (eq. weight score, Algorithm 1)
   has the plain ||X_j||_2. The code decides.
7. Setting: LLaMA-7B at 50 %, not the script defaults, LLaMA2-7B (main.py:37) at 70 % (main.py:41; README example too). The threshold 0.5 was set from
   LLaMA3-8B statistics at 70 % (paper App. "Hyperparameter for Identifying Columnar Layer"); it is hard-coded in rose.py:210 and kept.
"""
NAME, NEEDS, VRAM, TIMEOUT = "rose", (), "24G", "3h"
BLOCKSIZE, PERCDAMP, THRESHOLD = 128, 0.01, 0.5


def _init(cols, device):
    torch.backends.cuda.matmul.allow_tf32 = False
    return [torch.zeros((cols, cols), device=device), torch.zeros(cols, device=device), 0]


def _update(st, x2d):                                    # add_batch, one window per call
    H, sc, n = st
    sc *= n / (n + 1)
    H *= n / (n + 1)
    n += 1
    inp = math.sqrt(2 / n) * x2d.t().float()
    sc += torch.norm(inp, p=2, dim=1) ** 2 / n
    H += inp.matmul(inp.t())
    return [H, sc, n]


EXTRA = {"rose": (_init, _update, lambda st, tokens, windows: (st[0], st[1]))}


def sparsegpt(W, H, sparsity, blocksize, percdamp):
    """hessian_compensation (SparseGPT.fasterprune), unstructured."""
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    diag = torch.arange(cols, device=W.device)
    H[diag, diag] += percdamp * torch.mean(torch.diag(H))
    H = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1, Hinv1 = W[:, i1:i2].clone(), H[i1:i2, i1:i2]
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
        mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        for i in range(i2 - i1):
            w, d = W1[:, i], Hinv1[i, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(H[i1:i2, i2:])
    return W


def column_order(W, scaler, sparsity, blocksize, threshold):
    """Returns (order, relative range of the block losses)."""
    cols, dev = W.shape[1], W.device
    score = W.abs() * torch.sqrt(scaler.reshape((1, -1)))
    order, loss = [], []
    for i1 in range(0, cols, blocksize):
        tmp = score[:, i1:i1 + blocksize]
        thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        p = tmp * (tmp <= thresh)
        order.append(i1 + torch.argsort(p.sum(0), descending=True))
        loss.append(p.sum().item())
    loss, order = torch.tensor(loss, device=dev), torch.cat(order)
    rel = ((loss.max() - loss.min()) / loss.max()).item()
    if not rel > threshold:
        return torch.arange(cols, device=dev), rel
    blocks = torch.argsort(loss, descending=True)
    idx = (blocks.reshape(-1, 1) * blocksize + torch.arange(blocksize, device=dev)).flatten()
    return order[idx[idx < cols]], rel


@torch.no_grad()
def prune(lin, stats, ctx):
    if ctx["prune_n"]:
        raise NotImplementedError("unstructured only (DEVIATIONS 2)")
    H, scaler = stats.pop("rose")
    W = lin.weight.data.clone().float()
    order, _ = column_order(W, scaler, ctx["sparsity"], BLOCKSIZE, THRESHOLD)
    W = sparsegpt(W[:, order], H[:, order][order, :], ctx["sparsity"], BLOCKSIZE, PERCDAMP)
    lin.weight.data = W[:, torch.sort(order)[1]].to(lin.weight.dtype)
