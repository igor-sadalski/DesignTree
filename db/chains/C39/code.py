"""ADMM-Grad: ADMM weight update with a mask re-selected during the first 15 iterations, per nn.Linear.

Paper : Boza, "Fast and Effective Weight Update for Pruned Large Language Models", TMLR 2024, arXiv 2401.02938 (Algorithm 1; W-update
        eq. (wupd) (X'X + rho I)^-1 (X'XW + rho (Z - U)), Z-update eq. (zupd) (W + U) * M).
Code  : github.com/fmfi-compbio/admm-pruning @ 80392084a939, lib/admm.py class AdmmPruner, driver lib/prune.py:403-489 prune_admm (the
        SparseGPT loop: statistics of all 7 linears from one forward of the dense layer, prune each, rerun the layer).

Exact rule (line numbers of lib/admm.py):
  XX = sum over all calibration tokens of x x', fp32 (21-23);  norm = sqrt(diag XX) + 1e-8;  XX <- XX / norm / norm'  (29-32)
  W <- (W * norm)'  (C_in x C_out, so |W| is the Wanda score);  XX += 0.1 * mean(diag XX) * I  (33-37)
  XY = XX W;  XXinv = inverse(XX + rho I), rho = 1;  U = 0  (73-83)
  20 iterations (85-121): in the first 15 the mask keeps everything but the int(numel * sparsity) smallest |W + U| of the WHOLE matrix (110-115);
      Z = (W + U) * mask;  U += W - Z;  W = XXinv (XY + rho (Z - U))
  final Z = (W + U) * mask, weight <- Z' / norm cast to the layer dtype (123-127).
Defaults: percdamp 0.1 (prune.py:476 and admm.py:26), iterative_prune 15, iters 20 (admm.py:26), rho 1 (admm.py:73), 128 C4 windows (main.py:32).
"""
import torch

DEVIATIONS = """
1. Sparsity schedule: the paper (Sec. "Gradual pruning") raises the sparsity with a cubic schedule over the 15 steps; the released unstructured branch
   computes cur_sparsity (admm.py:104) but passes the FINAL sparsity to topk (admm.py:110), so the mask is re-selected 15 times at the full 50 %. The code
   decides (PORTING.md), so CUBIC = False reproduces the code; CUBIC = True gives the code's own cubic formula (admm.py:104), which also differs from the
   paper's s_f (t/k_s)^3.
2. XX = harness gram * windows (gram is the same fp32 sum of x x' divided by 128 = 2^7, so the product is exact up to rounding of the division).
3. Only the unstructured, not-per-output branch is ported (prune_n = 0, per_out = False: what main.py runs for --sparsity_type unstructured).
4. Device: XX and the inverse stay on the GPU as in the official code; prints and empty_cache are dropped. The fp16 inps/outs live in pinned host
   memory (--act_device cpu) instead of on the GPU (prune.py:416-418), and each window is moved to the GPU to run; the arithmetic is unchanged.
5. Calibration windows: the harness's 128 C4-train windows (same Wanda loader, seed 0), tokenized with the fast tokenizer (official use_fast=False,
   main.py:60).
6. Model: huggyllama/llama-7b loaded with transformers 5 and sdpa attention; the official README runs baffo32/decapoda-research-llama-7B-hf without an attention
   setting (main.py:17-23). Harness-wide choices; fp16 rounding of the layer outputs can differ. That checkpoint's tokenizer config was not checked.
"""
NAME, NEEDS, VRAM, TIMEOUT = "admm_grad", ("gram",), "24G", "3h"
PERCDAMP, ITERATIVE_PRUNE, ITERS, RHO, CUBIC = 0.1, 15, 20, 1.0, False


@torch.no_grad()
def prune(lin, stats, ctx):
    if ctx["prune_n"]:
        raise NotImplementedError("unstructured only (DEVIATIONS 3)")
    torch.backends.cuda.matmul.allow_tf32 = False
    XX, sparsity = stats["gram"] * stats["windows"], ctx["sparsity"]
    norm = torch.diag(XX).sqrt() + 1e-8
    XX = XX / norm
    XX = (XX.T / norm).T
    W = (lin.weight.float() * norm).T
    diag = torch.arange(XX.shape[0], device=XX.device)
    XX[diag, diag] += PERCDAMP * torch.diag(XX).mean()
    XY = XX.matmul(W)
    XX[diag, diag] += RHO
    XXinv = torch.inverse(XX)
    del XX
    U = torch.zeros_like(W)
    for it in range(ITERS):
        if it < ITERATIVE_PRUNE:
            s = sparsity - sparsity * (1 - (it + 1) / ITERATIVE_PRUNE) ** 3 if CUBIC else sparsity
            idx = torch.topk((W + U).abs().flatten(), k=int(W.numel() * s), largest=False).indices
            mask = torch.ones(W.numel(), dtype=torch.bool, device=W.device)
            mask[idx] = 0
            mask = mask.reshape(W.shape)
            del idx
        Z = (W + U) * mask
        U = U + (W - Z)
        W = XXinv.matmul(XY + RHO * (Z - U))
    Z = (W + U) * mask
    lin.weight.data = (Z.T / norm).reshape(lin.weight.shape).to(lin.weight.dtype)
