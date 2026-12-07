"""DaSS: dependency-aware pruning of GLU MLPs; gate/up weights are scored with the norm of the intermediate activation they feed.

Paper : Guo, Kamigaito, Watanabe, "Dependency-Aware Semi-Structured Sparsity of GLU Variants in Large Language Models", TMLR,
        arXiv 2405.01943 (Eqs. 4-5, Sec. 3).
Code  : github.com/guozhiyu/glu_dass @ 2d03ebc7806f, main.py --prune_method wandinter -> lib/prune.py prune_wandinter (273-393).

Exact rule, sequentially over the decoder blocks (statistics from the dense weights of the current block):
  y = input of down_proj (= act(gate x) * (up x)); ||y_i||^2 = its WrappedGPT.scaler_row
  down_proj      : I_ij = |W_ij| * ||y_j||_2, the int(C_in * s) lowest of each ROW removed (plain Wanda)              (323, 344-346, 370)
  gate/up_proj   : I_ij = |W_ij| * ||y_i||_2^alpha, alpha = 0.5 (code: scaler_row ** 0.25), i = output row;
                   the int(C_out * s) lowest of each COLUMN removed (input-balanced)                                 (324-326, 344, 373)
  attention      : the official function skips it (`if name not in pres_module: continue`, 320-321). The paper prunes only the MLP for
                   its perplexity table and, when the whole model must be pruned, uses Wanda for the attention at the same
                   uniform sparsity (Sec. 4.1 "Sparsity"). This benchmark prunes every decoder linear, so attention = Wanda here.
Default: alpha = 0.5 (paper Sec. 3; hard-coded 0.25 exponent on the squared norm, prune.py:325). No other hyperparameter.
Paper: LLaMA-2-7B, MLP only at 50 %, 6.44 (Wanda 6.50); no LLaMA-1-7B number and no all-linear perplexity.
"""
import torch

NAME = "dass"
NEEDS = ("sqnorm",)
VRAM = "24G"
TIMEOUT = "6h"

DEVIATIONS = """
1. Attention linears are pruned with Wanda at 50 % (official prune_wandinter leaves them dense; the paper does exactly this
   in its whole-model experiments). The perplexity is therefore not comparable with the paper's MLP-only table.
2. Unstructured 50 %. N:M follows the official pattern when asked for (prune_m > 0): gate/up get their zeros in every m consecutive
   OUTPUTS of a column, which the harness's row-wise N:M check does not recognise.
3. Calibration windows: the harness's C4-train windows are tokenized with its default AutoTokenizer (prune_core.load_model); the official script
   uses use_fast=False, padding_side="left" (main.py:59). Harness-wide, not specific to DaSS.
"""


def _lowest(metric, dim, s, n=0, m=0):
    """Mask (True = prune) of the lowest scores along dim: int(size * s), or n of every m consecutive entries."""
    if m:
        M = metric if dim == 1 else metric.T
        b = M.float().reshape(M.shape[0], -1, m)
        mask = torch.zeros_like(b, dtype=torch.bool).scatter_(2, torch.topk(b, n, dim=2, largest=False)[1], True).reshape(M.shape)
        return mask if dim == 1 else mask.T
    k = int(metric.shape[dim] * s)
    idx = torch.sort(metric, dim=dim, stable=True)[1].narrow(dim, 0, k)
    return torch.zeros_like(metric, dtype=torch.bool).scatter_(dim, idx, True)


def prune_model(model, windows, T):
    s, n, m = T["sparsity"], T["prune_n"], T["prune_m"]

    def layer_fn(i, layer, L):
        y2 = L["stats"]["mlp.down_proj"]["sqnorm"]
        for name, lin in L["linears"].items():
            W = lin.weight.data
            if name in ("mlp.gate_proj", "mlp.up_proj"):
                mask = _lowest(W.abs().float() * torch.pow(y2.reshape(-1, 1), 0.25), 0, s, n, m)
            else:                                  # down_proj (DaSS = Wanda) and the attention linears (Wanda)
                mask = _lowest(W.abs().float() * torch.sqrt(L["stats"][name]["sqnorm"].reshape(1, -1)), 1, s, n, m)
            W[mask] = 0

    T["seq_loop"](model, windows, layer_fn, needs=NEEDS)
    return {}
