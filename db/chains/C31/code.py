"""OATS: outlier-aware pruning through sparse + low-rank decomposition (alternating thresholding on the scaled weight).

Paper : Zhang & Papyan, "OATS: Outlier-Aware Pruning Through Sparse and Low Rank Decomposition", ICLR 2025, arXiv 2409.13652
Code  : github.com/stephenqz/OATS @ 776d36aba616, OATS/prune_oats.py (driver 12-168, altern_ls 170-206), OATS/oats_wrapper.py

Exact rule, per decoder linear, sequentially over the layers (all 7 statistics from one forward of the not yet compressed layer):
  D       scaler_row = mean over windows of sum over tokens of x_j^2 (oats_wrapper.py add_batch = Wanda's scaler_row)
  split   rho = 0.5, kappa = rank ratio: dense_alloc = 1 - rho; r = int(kappa * dense_alloc * do*di/(do+di));
          row sparsity of the sparse term = 1 - (1 - kappa) * dense_alloc  (prune_oats.py:112-121; paper Sec. 2.4 "OATS Parameters")
  loop    W_s = W * sqrt(D); S = 0; num_iters times: L = rank-r truncated SVD of (W_s - S); S = W_s - L; in every row set the
          int(di * sparsity) smallest |S| to 0 (stable sort)  (prune_oats.py:175-202)
  write   W = (L + S) / sqrt(D)  (prune_oats.py:204, the compress=False path writes exactly this dense sum)
Hyperparameters: num_iters 80 (OATS_configs.py:4; paper Table oats_hyper); rank ratio 0.30, the paper's Llama value (Table oats_hyper,
arxiv_text.tex:109: Phi-3 25 %, Llama-3 30 %; the repo runs both, {0.25, 0.3}, on every model, OATS_configs.py:3). Unstructured,
128 C4-train windows.
Stored parameters: nnz(S) + r (do + di) per matrix = 50 % (cost["param_ratio"]).
"""
import torch

DEVIATIONS = """
1. The truncated SVD is computed as U_r U_r^T M with U_r = top-r eigenvectors of the fp64 Gram matrix of the smaller side (same matrix as
   torch.linalg.svd + zeroing S[r:] up to rounding and ties at the cut), to save time on the GPU (the speed-up
   was not measured).
2. Model fp16 instead of bf16 (OATS_configs.py:48); harness C4 windows (official: 128 C4 sequences, seed 42, batches of 32, own loader).
3. A column whose D is 0 (dead input) keeps its dense weight scale (D set to 1) instead of producing 1/0.
4. LLaMA-7B is not in the paper's benchmarks, so kappa is the paper's value for the Llama family (Llama-3: 30 %); nothing was selected on an
   evaluation set.
5. The dense sum is written (the repo's compress=False path, prune_oats.py:204). OATS_configs.py:12 sets compress=True, which stores S, U Sigma
   and V separately in bf16 (prune_oats_compress.py) and applies the two terms separately; README.md:21 allows the dense sum for evaluation
   only. Same altern_ls loop, so the difference is rounding."""
NAME = "oats"
KIND = "sparse+lowrank"
VRAM = "30G"
TIMEOUT = "10h"
RANK_RATIO, NUM_ITERS = 0.3, 80


def svt(M, r):
    """Best rank-r approximation of M (rows x cols, fp32)."""
    if M.shape[0] > M.shape[1]:
        return svt(M.t(), r).t()
    G = M.double()
    U = torch.linalg.eigh(G @ G.t())[1][:, -r:].to(M.dtype)
    return U @ (U.t() @ M)


def row_mask(S, sp):
    idx = torch.sort(S.abs(), dim=-1, stable=True)[1][:, :int(S.shape[1] * sp)]
    return torch.zeros_like(S, dtype=torch.bool).scatter_(1, idx, True)


def altern_ls(W, diag, r, sp, iters):
    d = torch.sqrt(torch.where(diag == 0, torch.ones_like(diag), diag)).reshape(1, -1)
    Ws = W * d
    S = torch.zeros_like(Ws)
    for _ in range(iters):
        L = svt(Ws - S, r) if r else torch.zeros_like(Ws)
        S = Ws - L
        S[row_mask(S, sp)] = 0
    return (L + S) / d, int((S != 0).sum())


@torch.no_grad()
def prune_model(model, windows, T):
    alloc = 1 - T["sparsity"]
    stored = total = 0

    def layer_fn(i, layer, L):
        nonlocal stored, total
        for name, lin in L["linears"].items():
            do, di = lin.weight.shape
            r = int(RANK_RATIO * alloc * (do * di) / (do + di))
            W, nnz = altern_ls(lin.weight.data.float(), L["stats"][name]["sqnorm"], r, 1 - (1 - RANK_RATIO) * alloc, NUM_ITERS)
            lin.weight.data.copy_(W.to(lin.weight.dtype))
            stored, total = stored + nnz + r * (do + di), total + do * di

    T["seq_loop"](model, windows, layer_fn)
    return {"param_ratio": stored / total}
