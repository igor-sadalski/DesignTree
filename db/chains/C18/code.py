"""AlphaPruning w. Wanda: one sparsity per decoder block from the heavy-tail (Hill) exponent of its weight spectra.

Paper : Lu et al., "AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large
        Language Models", NeurIPS 2024, arXiv 2410.10912 (Sec. 4.2: per-block average Hill alpha, linear map to [s1, s2]).
Code  : github.com/haiquanlu/AlphaPruning @ 5f0e9845549e, main.py --prune_method wanda_ww --ww_metric alpha_peak
        -> lib/prune.py prune_wanda_ww (415-421), ww_sparsity (152-188), prune_wanda (217-323); lib/esd_utils.py 69-183.

Exact rule:
  1. every decoder nn.Linear: eigs = ascending squared singular values of the fp32 weight (esd_utils.py 103-113);
     power-law fit: "xmin_peak": 100-bin histogram of log10(eigs), xmin2 = 10^(left edge of the fullest bin);
     xmin candidates = eigs with eig >= log10(0.95 xmin2) (sic: a log compared with an eigenvalue, kept) and eig <= 1.5 xmin2;
     for candidate i (n = N - i): alpha_i = 1 + n / (sum_{j>=i} log eig_j - n log eig_i) (Hill estimator),
     D_i = max |1 - (eig_{i:} / xmin)^(1 - alpha_i) - seq / n| (KS distance); alpha = alpha_i at the smallest D (138-170).
  2. block score m_l = mean of the block's 7 alphas (prune.py 168-170, mapping_type block_wise = default). scripts/llama_7b.sh loads
     the 224 alphas shipped in data/llama-7b-hf/alpha_peak.npy and main.py:54 recomputes only if that file is absent: LLaMA-7B uses
     the block means of the shipped file (LLAMA_7B_M), every other model the recomputed ones (DEVIATIONS 2).
  3. r_l = (m_l - min m) / (max m - min m) * (s2 - s1) + s1 with s1 = 1 - eps, s2 = 1 + eps (178-182);
     S_l = r_l * S * sum(numel) / sum(numel * r) (182-183; blocks have equal size, so S_l = S r_l / mean(r)).
     Heavier tail (small alpha) = better trained = pruned less.
  4. ordinary sequential Wanda with the int(C_in * S_l) lowest |W| * ||X||_2 of every row removed (307).

Defaults: ww_metric alpha_peak, block_wise (main.py:40, 43); eps = 0.2 for LLaMA-7B + Wanda (scripts/llama_7b.sh:32 and paper
Table "Hyperparameter setting", tau = 0.2 for LLaMA-7B / Wanda: the best of a sweep over [0.2, 0.3, 0.4, 0.5] for the main results,
whose tables and script are at 70 %; the paper does not say which tau it used at 50 %). main.py's generic default is 0.3 (main.py:42).
Paper vs code: the paper's Fix-finger sets lambda_min at the ESD peak; the code picks, over eigs up to 1.5 x the peak, the one with the smallest
KS distance (rule 1). The code is followed.
Paper, LLaMA-7B 50 %, Wanda: 7.18 (uniform 7.26) on WikiText-2.
"""
import torch

NAME = "alphapruning_wanda"
GROUP = "row"
NEEDS = ("sqnorm",)
EPSILON, BINS = 0.2, 100
VRAM = "24G"
TIMEOUT = "6h"

DEVIATIONS = """
1. eigs: eigvalsh of W W^T (or W^T W, the smaller one) in fp64 on the weight's device instead of fp32 svdvals on the CPU; same
   quantity, then cast to fp32 and fitted with the official loop. Eigenvalues are floored at 1e-30 (fp64 can return tiny
   negatives; the log needs > 0). Only the smallest eigenvalues (histogram range) can differ noticeably, but they move the
   bins and so alpha: layer 0 k_proj 1.325 (here), 1.291 (fp32 svdvals), 1.308 (cache); layer 1 q_proj 1.426, 1.408, 1.427.
2. LLaMA-7B: the official run loads cached alphas; no file may be read here, so their 32 block means are embedded (LLAMA_7B_M, same
   allocation). The harness does not name the model, so the table is used when the recomputed block means (kept in
   cost["allocation_summaries"]) are within CACHE_TOL of it on average (CPU check on our weights: 0.066; the LLaMA-2-7B alphas of the
   official repo differ by 0.19). Other models: recomputed alphas, as in main.py when there is no file.
   The fit does not reproduce the cache on our LLaMA-7B weights (torch 2, not the authors' 1.10.1; an fp32 svdvals version agrees with
   the port, so it is not the Gram matrix). Likely cause: histogram bins (nearly) tie for the peak, so xmin2 and alpha jump (layer 1
   gate_proj: counts 120/120/119 give alpha 2.720/2.596/2.529, cached 2.530). 64/224 alphas
   differ by > 0.01, 46/224 by > 0.1 (max 1.24). The recomputed allocation at 50 % would differ per block by 0.0098 on average and
   0.044 at most, with block 29 instead of 25 the most pruned.
3. The harness runs its dense calibration pass before layer_summary although the alphas only need the weights (wasted forward).
4. Equal alphas in all blocks (division by zero in the official map) raise a ValueError. N:M is not supported (official neither).
5. eps = 0.2 is the authors' 70 % value carried over to 50 % (the paper gives no tau for its 50 % result); they chose it in a sweep
   whose results are reported on WikiText. Nothing is tuned here.
"""

# mean over the 7 linears of each block of data/llama-7b-hf/alpha_peak.npy (@ 5f0e9845549e)
LLAMA_7B_M = [
    2.622160996710, 2.889890040670, 2.968962090356, 2.964461020061, 3.089984076364, 3.063815082823, 2.960608209882, 2.745568922588,
    2.775206599917, 2.608614632062, 2.716711521149, 2.729705674308, 2.784302404949, 2.851669924600, 2.896569796971, 3.176652124950,
    3.123033932277, 3.446091651917, 3.871533836637, 3.606034789767, 3.894474983215, 4.065988642829, 3.755077975137, 3.714630297252,
    3.994079113007, 4.220435380936, 4.102446862629, 4.160385506494, 3.850810970579, 4.093432698931, 4.160115752901, 3.537445647376,
]
CACHE_TOL = 0.12


def score(W, stats, ctx):
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


def hill_alpha_peak(W):
    """net_esd_estimator(fix_fingers='xmin_peak', filter_zeros=False) for one weight."""
    M = W.double()
    G = M @ M.T if M.shape[0] <= M.shape[1] else M.T @ M
    eigs = torch.linalg.eigvalsh(G).clamp_min(1e-30).float().cpu()      # ascending
    N = len(eigs)
    log_e = torch.log(eigs)
    alphas, Ds = torch.zeros(N - 1), torch.ones(N - 1)
    h = torch.log10(eigs)
    lo, hi = h.min(), h.max()
    counts = torch.histc(h, BINS, min=lo.item(), max=hi.item())
    edges = torch.linspace(lo.item(), hi.item(), BINS + 1)
    xmin2 = 10 ** edges[torch.argmax(counts)]
    xmin_min, xmin_max = torch.log10(0.95 * xmin2), 1.5 * xmin2         # sic (esd_utils.py 149-150)
    for i, xmin in enumerate(eigs[:-1]):
        if xmin < xmin_min:
            continue
        if xmin > xmin_max:
            break
        n = float(N - i)
        seq = torch.arange(n)
        alpha = 1 + n / (torch.sum(log_e[i:]) - n * log_e[i])
        alphas[i] = alpha
        if alpha > 1:
            Ds[i] = torch.max(torch.abs(1 - (eigs[i:] / xmin) ** (-alpha + 1) - seq / n))
    return alphas[torch.argmin(Ds)].item()


def layer_summary(i, Ws, stats, ctx):
    a = [hill_alpha_peak(W) for W in Ws.values()]
    return sum(a) / len(a)


def allocate(summaries, sparsity, ctx):
    m = torch.tensor(summaries, dtype=torch.float64)
    cached = torch.tensor(LLAMA_7B_M, dtype=torch.float64)
    if len(m) == len(cached) and (m - cached).abs().mean() < CACHE_TOL:     # LLaMA-7B
        m = cached
    if m.max() == m.min():
        raise ValueError("AlphaPruning: all blocks have the same alpha")
    s1, s2 = 1 - EPSILON, 1 + EPSILON
    r = (m - m.min()) / (m.max() - m.min()) * (s2 - s1) + s1
    return (r * (len(r) * sparsity / r.sum())).tolist()
