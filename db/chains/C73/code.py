"""LSA w. Wanda: per-decoder-layer sparsity from the minimal linear reconstruction error of a greedy 50 % pruning.

Paper : Yang, Deng, Chen, Zhou, Cheng, "LSA: Layer-wise Sparsity Allocation for Large Language Model Pruning Based on
        Minimal Linear Reconstruction Error", ICLR 2026 (openreview xq3lza5IjN; no arXiv) -> removed/LSA/LSA.pdf
Code  : github.com/BeiYazi0/LSA @ c2a06ef82c74 -> removed/LSA/code
        main.py -p wanda --layer lsa --block 128 -> layersp/blk.py (BLK.get_layer_sp 391-401, blk_score 171-265,
        BlockWanda.add_batch / blk_s 95-157) + pruner/wanda.py prune_wanda (121-234).

Configuration ported: layer-wise LSA ("--layer lsa"), the "Ours" rows of the paper's headline LLaMA-1/2 tables (Table 4,
70 %; Table 15, LLaMA-1-7B with Wanda at 10..80 %). The block-wise ("lsab", "Ours (B)") and projection-wise ("lsac")
variants appear only for LLaMA-3 / Qwen (Table 2, Table 10) and are not ported. Table 4 reports both a Wanda and a SparseGPT
base; this file is the Wanda base. A SparseGPT-base variant exists in the official code (-p sgpt, pruner/sparsegpt.py, the
same allocation feeding SparseGPT with per-layer sparsity) and is not written here.

Exact rule.
  Pre-pass on the DENSE model (blk.py 189-243; inputs of block l come from the dense blocks < l, nothing is pruned): for every
  linear of block l, with H = 2/N sum_n X_n^T X_n (BlockWanda.add_batch 95-107, N = number of windows, fp32) and W fp32:
    e = W (.) W * diag(H)                                    initial error of every weight         (Alg. 1 line 2; blk.py:124)
    for each group of B = 128 input columns, c_s = int(B * p) = 64 times:                          (blk.py:129-151)
      v_k = argmin_j e[k, j] (per output row k, inside the group);  E += sum_k e[k, v_k]
      e[k, group] += 2 W[k, group] * W[k, v_k] * H[v_k, group];  e[k, v_k] = inf;  Z[k, v_k] = W[k, v_k]
    e[:, later groups] += 2 W[:, later] (.) (Z H[group, later])                                     (Eq. 4; blk.py:153-154)
  i.e. greedy row-wise selection of the weights whose joint removal (without compensation) adds the least to
  ||(W - W_pruned) X^T||^2, at p = 50 % whatever the target (paper Sec. 4.2 + App. I; main.py:175 --resp 0.5).
  Layer error E_l = | mean over the block's 7 linears of E | (blk.py:239-241: the 7 scalars, not normalised by size).
  Allocation (blk.py:245-252, fp32 torch, n blocks, target S):
    I_l = 1 - E_l / sum_i E_i;   d = (I - min I) / (max I - min I) * 2 beta;   S_l = S + mean(d) - d_l
  (no clipping), so more error -> less important -> sparser. Every linear of block l is then pruned by sequential Wanda
  (pruner/wanda.py 184-224): A = |W| sqrt(scaler_row), the int(C_in * S_l) lowest A of every row removed.

Hyperparameters (each from the official code):
  beta : BLK.alpha = [Lamda, .06, .02, .04, .02, .04, .1, .15, .12] indexed by int(S * 10) (blk.py:389, 393-395), the same
         numbers as paper Table 20 (App. G: "beta ... magnitudes vary with the sparsity ratio"). beta DOES depend on the target
         sparsity: 50 % -> 0.04 (70 % -> 0.15). Index 0 is --Lamda (main.py:128-131, default 0.08; used for N:M).
  p    : 0.5 (main.py:175 --resp default; paper Sec. 4.2 "we fix p = 50 % in all experiments").
  B    : 128 (README commands --block 128; main.py:121 default 0 would mean one group per row).
  calibration: 128 C4-train windows of 2048 tokens (README --num_examples 128; paper Sec. 5.2).
Paper value, LLaMA-1-7B 50 % Wanda (Table 15, "WikiText validation" in its caption, mean of >= 5 seeds): LSA 7.20, uniform
Wanda 7.26, OWL 7.22, DLP 7.19. At 70 % (Table 4): 20.66 (Wanda), 17.57 (SparseGPT).
"""
import torch

NAME = "lsa_wanda"
GROUP = "row"
NEEDS = ("sqnorm", "gram")
LAMDA = 0.08                                                     # main.py:128-131 (--Lamda default), BLK.alpha[0]
BETAS = [LAMDA, 0.06, 0.02, 0.04, 0.02, 0.04, 0.1, 0.15, 0.12]   # blk.py:389 == paper Table 20, index int(S * 10)
P_ERR = 0.5                                                      # main.py:175 --resp
BLOCK = 128                                                      # README --block 128
VRAM = "24G"
TIMEOUT = "6h"

DEVIATIONS = """
1. Calibration windows: one set of 128 C4-train windows (harness, seed 0) for both the allocation pre-pass and the Wanda
   pass. The official code draws the windows twice from one Python random stream (get_examples in blk_score and again in
   prune_wanda, datas/example_samples.py:139-155), so its two passes see different windows.
2. H is the harness's gram (sum of x x^T over all tokens / windows) times 2, i.e. 2/N sum X^T X as BlockWanda builds it with
   a running average; only fp32 rounding differs. A constant factor of H would not change any argmin nor the allocation.
3. Group narrower than c_s columns (C_in not a multiple of B): c_s is clamped to the group width. Officially it stays
   int(B * p) and the greedy then re-picks an inf entry (inf error). Never reached on LLaMA-7B (4096 and 11008 are multiples
   of 128); it only matters on the tiny CPU test model.
4. Wanda selection uses the harness's stable sort per row; official prune_wanda uses torch.topk(largest=False). They can
   differ only on ties of A.
5. The paper's App. B listing has prune_num = int(ci * p) per group; the released blk.py:129 uses int(block_size * s), which
   is what the paper's Alg. 1 line 3 says too; the released code is followed.
6. Equal layer errors (max I == min I) divide by zero officially (NaN sparsities); here a ValueError is raised. N:M is refused
   by the harness when allocate() exists (official N:M LSA assigns a per-layer N, App. C.2 / Table 13; not ported).
7. The paper averages >= 5 seeds (Sec. 5.2); the benchmark runs seed 0. Harness-wide: fast tokenizer, WikiText-2 test split.
"""


def score(W, stats, ctx):
    """pruner/wanda.py:184-186."""
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


@torch.no_grad()
def min_reconstruction_error(weight, H, block_size=BLOCK, s=P_ERR):
    """BlockWanda.blk_s (blk.py:109-157), verbatim apart from the clamp of DEVIATIONS 3."""
    weight = weight.to(dtype=torch.float32)
    co, ci = weight.shape
    sx = H.to(dtype=torch.float32)
    if block_size == 0:
        block_size = ci
    score_ = (weight ** 2) * torch.diag(sx)
    re_construct = torch.zeros((), device=weight.device)
    prune_num = int(block_size * s)
    for i1 in range(0, ci, block_size):
        i2 = min(i1 + block_size, ci)
        w1, w2 = weight[:, i1:i2], weight[:, i2:]
        score1, score2 = score_[:, i1:i2], score_[:, i2:]
        sx1, sx2 = sx[i1:i2, i1:i2], sx[i1:i2, i2:]
        err = torch.zeros_like(w1)
        for _ in range(min(prune_num, i2 - i1)):
            idx = torch.argmin(score1, dim=1).unsqueeze(1)
            re_construct += torch.sum(score1.gather(1, idx))
            w = w1.gather(1, idx)
            change = w1 * w * sx1[idx.squeeze(1)]
            score1 += 2 * change
            score1.scatter_(dim=1, index=idx, value=torch.inf)
            err.scatter_(dim=1, index=idx, src=w)
        if i2 < ci:
            score2 += 2 * (w2 * (err @ sx2))
    return re_construct


def layer_summary(i, Ws, stats, ctx):
    """blk.py:226-241: |mean of the 7 per-linear minimal errors| of decoder block i (dense pre-pass)."""
    errs = []
    for n in Ws:
        H = 2.0 * stats[n]["gram"]                       # BlockWanda.H = 2/N sum X^T X
        errs.append(min_reconstruction_error(Ws[n], H).reshape(1).cpu())
        del H
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(torch.mean(torch.cat(errs).float()).abs())


def allocate(summaries, sparsity, ctx):
    """blk.py:245-252 (fp32 torch), beta = BLK.alpha[int(S * 10)] (blk.py:395)."""
    k = int(sparsity * 10)
    if not 0 <= k < len(BETAS):
        raise ValueError(f"LSA: no beta for sparsity {sparsity} (official BLK.alpha has {len(BETAS)} entries)")
    beta = BETAS[k]
    E = torch.tensor(summaries, dtype=torch.float32)
    imp = 1 - E / torch.sum(E)
    if imp.max() == imp.min():
        raise ValueError("LSA: all layers have the same reconstruction error; the official allocation divides by zero")
    imp = (imp - imp.min()) / (imp.max() - imp.min()) * beta * 2
    return (sparsity + torch.mean(imp) - imp).tolist()
