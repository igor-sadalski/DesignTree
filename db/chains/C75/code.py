"""HWSP: Haar Wavelet Subband Pruning. 2-D Haar transform of every decoder weight matrix, the same keep ratio in each of the four
subbands, magnitude truncation inside each subband, inverse transform back to a DENSE weight. No calibration data, no weight updates.

Paper : Jiang Li, Pengfei Cao, Chenxi Zhou, Tian Lan, Xiangdong Su, Kang Liu, Jun Zhao, Guanglai Gao, "Lightweight Haar Wavelet Subband
        Pruning for LLMs", Findings of ACL 2026, pages 16242-16259 (no arXiv version). Eqs. (1)-(3), Sec. 2.1-2.3, Table 1 (20 / 40 %),
        Table 5 (80 %). There is no 50 % row in the paper.
Code  : github.com/dellixx/HWSP @ c53a07793e4a (code_manifest.csv), haar_purning.py (threshold_mask_per_subband 12-33,
        haar_2d_compress_gpu 36-117, wavelet_whitening_compress 119-141, main 158-209), run_haar_purning.sh.

Exact rule (haar_purning.py), for every nn.Linear of every decoder block (find_layers, wavelet_whitening_compress 133-138):
  W fp32 copy (rows x cols), viewed as a 1 x 1 x rows x cols image (60-62)
  ptwt.wavedec2(W, "haar", level=1, mode="reflect") (67): one level of the orthonormal 2-D Haar transform; for even rows and cols the Haar
      filters need no padding, so every 2 x 2 block [a b; c d] gives LL = (a+b+c+d)/2 and three details (a-b+c-d)/2, (a+b-c-d)/2,
      (a-b-c+d)/2 (Eq. 1, each subband rows/2 x cols/2)
  method "per_subband" (default, 162; the launcher passes no --method): for each of LL, LH, HL, HH separately (86-93)
      k = max(int(numel_s * keep_ratio), 1); thresh = topk(|s|, k).values[-1]; s *= (|s| >= thresh)     (23-33; ties at thresh are kept)
  W~ = ptwt.waverec2(...) (111, Eq. 3), written back as linear.weight.data = W~.to(fp16) (138)
  keep_ratio = 1 - ratio (169); ratio = --ratio (161), run at 0.2 / 0.4 (run_haar_purning.sh:28) and 0.8 (Table 5); here 0.5.

What is stored: the paper says so explicitly (Sec. 2.2): "sparsity is imposed in the Haar wavelet coefficient domain rather than directly in
the original weight domain. For deployment, the sparse subband coefficients are stored and the dense weight matrix is reconstructed once by
inverse Haar transform before inference." The reconstructed W~ is DENSE (almost no exact zeros): a 2 x 2 block becomes zero only if all four
of its coefficients are pruned. So KIND = "wavelet-sparse" (PORTING.md rule 4): lin.weight holds the effective dense weight W~, and
cost["param_ratio"] = kept wavelet coefficients / weights (0.5 plus the ties at the thresholds), the method's own "50 %" setting.

No hyperparameters besides the sparsity: wavelet "haar", level 1, mode "reflect" are function defaults (38-42) that wavelet_whitening_compress
never overrides (137).
"""
import torch

DEVIATIONS = """
1. KIND "wavelet-sparse": 50 % of the Haar coefficients are zero, not 50 % of the weights; lin.weight holds the dense inverse transform (the
   paper's own deployment, Sec. 2.2). The harness zero count (~0 %) does not measure the compression; cost["param_ratio"] does. Not
   comparable with a plain 50 % masked matrix (no index savings in the weight domain, no sparse kernels).
2. Sparsity 0.5 (benchmark); the paper and the launcher run 0.2 / 0.4 (run_haar_purning.sh:28) and 0.8 (Table 5) only.
3. The 2-D Haar step is written out on the 2 x 2 blocks (reshape, sums and differences, factor 1/2) instead of ptwt.wavedec2 / waverec2
   (stride-2 convolutions with the filters 1/sqrt(2) [1, +-1]). Same transform: for even sizes ptwt adds no padding; the subband names and signs
   differ (LH <-> HL, sign of the details), which does not change |coefficient| per subband; rounding differs at the fp32 level
   (ptwt multiplies by 0.70710677^2 = 0.49999997, here by 0.5).
4. Odd rows / cols (never in LLaMA): ptwt pads one row / column with mode "reflect" and waverec2 returns the padded size, so the official
   code would silently change the weight's shape; here the same reflect padding is used and the reconstruction is cropped.
5. Harness-wide: the 128 C4 calibration windows are loaded by the harness (prune_model hook) but never read (CALIBRATION = False documents
   that; the prune_model path does not consult it). Official: LLaMA-7B "jeffwan/llama-7b-hf" in fp16 on the CPU, one block at a time on the
   GPU (get_model_from_huggingface; 134-139); here the whole fp16 model is on the GPU, same arithmetic (fp32 copy per matrix)."""
NAME = "hwsp"
KIND = "wavelet-sparse"
CALIBRATION = False
VRAM = "20G"
TIMEOUT = "1h"
METHOD = "per_subband"          # haar_purning.py:162 default; "global" = one threshold over the four subbands (72-84), not the paper's method


def haar2(W):
    """One level of the orthonormal 2-D Haar transform: [LL, D1, D2, D3], each rows/2 x cols/2 (reflect-padded to even sizes)."""
    if W.shape[0] % 2:
        W = torch.cat([W, W[-2:-1]], 0)
    if W.shape[1] % 2:
        W = torch.cat([W, W[:, -2:-1]], 1)
    a, b, c, d = W[0::2, 0::2], W[0::2, 1::2], W[1::2, 0::2], W[1::2, 1::2]
    return [(a + b + c + d) * 0.5, (a - b + c - d) * 0.5, (a + b - c - d) * 0.5, (a - b - c + d) * 0.5]


def ihaar2(S, rows, cols):
    ll, d1, d2, d3 = S
    W = torch.empty(2 * ll.shape[0], 2 * ll.shape[1], dtype=ll.dtype, device=ll.device)
    W[0::2, 0::2] = (ll + d1 + d2 + d3) * 0.5
    W[0::2, 1::2] = (ll - d1 + d2 - d3) * 0.5
    W[1::2, 0::2] = (ll + d1 - d2 - d3) * 0.5
    W[1::2, 1::2] = (ll - d1 - d2 + d3) * 0.5
    return W[:rows, :cols]


def keep_top(s, keep, thresh=None):
    """threshold_mask_per_subband (haar_purning.py:12-33): keep the k largest |s| (and every tie with the k-th), zero the rest."""
    if thresh is None:
        k = max(int(s.numel() * keep), 1)
        thresh = torch.topk(s.abs().reshape(-1), k).values[-1]
    return s * (s.abs() >= thresh).to(s.dtype)


@torch.no_grad()
def hwsp(W, keep):
    """haar_2d_compress_gpu(W, keep, METHOD): returns (dense reconstruction W~ fp32, number of nonzero kept coefficients)."""
    S = haar2(W.float())
    if METHOD == "per_subband":
        S = [keep_top(s, keep) for s in S]
    else:
        flat = torch.cat([s.reshape(-1) for s in S]).abs()
        thresh = torch.topk(flat, max(int(flat.numel() * keep), 1)).values[-1]
        S = [keep_top(s, keep, thresh) for s in S]
    return ihaar2(S, *W.shape), sum(int((s != 0).sum()) for s in S)


@torch.no_grad()
def prune_model(model, windows, T):
    """wavelet_whitening_compress: every decoder linear replaced by its subband-truncated Haar reconstruction; windows are not used."""
    keep, kept, total = 1.0 - T["sparsity"], 0, 0
    layers = model.model.layers
    for i, layer in enumerate(layers):
        for name, lin in T["core"].find_linears(layer).items():
            W_rec, nz = hwsp(lin.weight.data, keep)
            lin.weight.data.copy_(W_rec.to(lin.weight.dtype))
            kept, total = kept + nz, total + lin.weight.numel()
        if T.get("progress"):
            T["progress"](i + 1, len(layers))
    return {"param_ratio": kept / total, "wavelet_coeff_sparsity": 1 - kept / total}
