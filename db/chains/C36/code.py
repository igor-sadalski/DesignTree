"""SLiM-LoRA, sparsity-only setting: Wanda mask + saliency-weighted low-rank correction of the pruning error (no quantization).

Paper : Mozaffari, Yazdanbakhsh, Mehri Dehnavi, "SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight
        Compression", ICML 2025, arXiv 2410.09615 (Sec. on saliency-based low-rank; App. "Additional Sparse-only Results")
Code  : github.com/Mohammad-Mozaffari/slim @ d5ae86762db4, slim/prune.py prune_wanda (145-398), slim/lora.py add_lora (105-231)

Sparsity-only is an official setting: prune_and_quantize(quantize_weight=False) => quantizer = None (prune.py:212-222), reported in the paper's
tables tab:sparse / tab:sparse_perplexity (Tables 7, 13). Exact rule (paper Eqs. 8-11, Algorithm 2), per decoder linear, sequentially over the layers:
  s       scaler_row (Wanda: mean over windows of sum over tokens of x_j^2), then shift_zeros: s += smallest positive s (prune.py:263, utils.py:73-81)
  mask    in every row prune the int(di * 0.5) lowest |W| sqrt(s) (stable sort)  (prune.py:267-284)
  LoRA    (Eqs. 10-11, with E_Q = 0) E = (W sqrt(s)) restricted to the pruned entries (lora.py:142-147); rank r = int(lora_rank * min(do, di)) (lora.py:183);
          L = rank-r truncated SVD of E, divided by sqrt(s) column-wise (lora.py:181-217)
  store   sparse part = (W - L) on the kept entries, 0 elsewhere (lora.py:218-221); the layer outputs sparse x + L x (prune.py:310-343).
          Effective dense weight = W on the kept entries, L on the pruned entries.
Hyperparameters: sparsity 0.5 (prune_and_quantize default, scripts/run.sh SPARSITY_RATIO=0.5); unstructured = the paper's "50% Unstructured" rows of
tab:sparse / tab:sparse_perplexity (the function default and every released script use sparsity_type 2:4);
lora_rank 0.1 (README.md Quick Start, scripts/run.sh comment; the function default 0.0 turns it off); slim_lora, separate_lora True;
no fine-tuning ("+ FT" rows), no adapter pruning / quantization / padding. Stored parameters: 50 % + r (do + di) per matrix,
i.e. about 66 % (0.658) on LLaMA-7B.
"""
import torch

DEVIATIONS = """
1. Sparsity-only variant (official setting, see above); the paper's headline SLiM also quantizes to 4 bits (SLiM-Quant), not run here.
2. The method's own "50 %" setting counts only the sparse term: with rank 0.1 the stored-parameter fraction is 0.658 on LLaMA-7B
   (cost["param_ratio"]; not the harness zeros count, which sees the dense effective weight), so this row is NOT a 50 % parameter budget.
3. Truncated SVD via the fp64 Gram eigenvectors of the smaller side instead of torch.svd (same result up to rounding).
4. Model, calibration forward, mask scores and SVD input use fp16 weights (benchmark rule; cast to fp32 for the SVD), the factors are fp32 and the sum is
   written as fp16. Official: main.py:294 casts the whole model to bf16 before calibration; sparse weight and factors are bf16 (lora.py:192-227).
5. Rank 409 = int(0.1 * 4096), not padded: the paper sets the rank to 10 % of the hidden dimension (App. Settings and Hyperparameters; r = 0.1 in
   Eq. 12). The released launchers that fix these flags round it up to a multiple of the adapter tile, 409 -> 512 (param_ratio 0.698 on LLaMA-7B):
   README Quick Start (quantize_lora truthy, default tile 256), scripts/run.sh and submit_jobs.sh (pad_lora, tile 128; lora_rank 0 as released).
6. Paper and code disagree on the saliency; the code is followed. Paper: x = mean |input| (Sec. SLiM-LoRA), shifted as mean(X) + min|mean(X)|
   (Algorithm 2). Code: x = sqrt(scaler_row) with the shift added to scaler_row before the square root (prune.py:263, lora.py:143).
7. shift_zeros adds the smallest positive s; the official one replaces zeros by 1 before the min (utils.py:73-81). They differ only if s has exact
   zeros and no positive s is <= 1, or for an all-zero input (the port then divides by 0); not expected on LLaMA-7B."""
NAME = "slim-lora-sparse-only"
KIND = "sparse+lowrank"
VRAM = "30G"
TIMEOUT = "4h"
LORA_RANK = 0.1


def svt(M, r):
    if M.shape[0] > M.shape[1]:
        return svt(M.t(), r).t()
    G = M.double()
    U = torch.linalg.eigh(G @ G.t())[1][:, -r:].to(M.dtype)
    return U @ (U.t() @ M)


@torch.no_grad()
def prune_model(model, windows, T):
    stored = total = 0

    def layer_fn(i, layer, L):
        nonlocal stored, total
        for name, lin in L["linears"].items():
            W, s = lin.weight.data.float(), L["stats"][name]["sqnorm"].float()
            if (s > 0).any():
                s = s + s[s > 0].min()                                   # shift_zeros
            root = torch.sqrt(s).reshape(1, -1)
            do, di = W.shape
            idx = torch.sort(W.abs() * root, dim=-1, stable=True)[1][:, :int(di * T["sparsity"])]
            mask = torch.zeros_like(W, dtype=torch.bool).scatter_(1, idx, True)
            r = int(LORA_RANK * min(do, di))
            low = svt((W * root) * mask, r) / root
            lin.weight.data.copy_(torch.where(mask, low, W).to(lin.weight.dtype))
            stored, total = stored + int((~mask).sum()) + r * (do + di), total + do * di

    T["seq_loop"](model, windows, layer_fn)
    return {"param_ratio": stored / total}
