"""DLP w. Wanda: block sparsity from the block's median Wanda score (higher median = more redundant = sparser).

Paper : Chen et al., "DLP: Dynamic Layerwise Pruning in Large Language Models", ICML 2025, arXiv 2505.23807 (Algorithm 1).
Code  : github.com/ironartisan/DLP @ 31d480fd38fc, run.py --prune_method wanda_dlp -> lib/prune.py get_dlp_ratios (12-99)
        + prune_wanda_dlp (256-362).

Exact rule: a pass through the DENSE model gives every linear A = |W| * sqrt(scaler_row) (the Wanda metric, 66);
  block unimportance  u_l = |statistic of the block's 7 flattened A matrices|          (80-82; the statistic is the median, see below)
  importance          I_l = 1 - u_l / sum_k u_k                                        (85-86)
  density             d_l = (I_l - min I) * 2 alpha / (max I - min I);  d_l += (1 - S) - mean(d)     (89-93, fp32 torch)
  sparsity            S_l = 1 - d_l, 0.01 if <= 0                                      (311-314)
then sequential Wanda with the int(C_in * S_l) lowest scores of every row removed (347-348).

Mean or median: the released get_dlp_ratios has torch.mean (81) and ignores --strategy (run.py:63, default "median", used only by the
structured variant, 180-193), but run.py:155-162 calls it only when ratios/<model>_sparsity_<S>_alpha_<a>.json does not exist. The
shipped ratios/llama-7b-hf_sparsity_0.7_alpha_0.15.json, which the official 70 % LLaMA-7B run loads, is the MEDIAN allocation: recomputed
from the LLaMA-7B weights and the harness's C4 input norms it matches to 1e-5 with the median and misses by 1.3e-2 with the mean. The
paper also uses the median (Sec. 3.2, Table 1), so STATISTIC = "median"; "mean" gives the released function.
Defaults: alpha = 0.04 at 50 % (paper Table "Hyperparameter settings for different sparsity levels": 10..80 % ->
0.06 0.02 0.04 0.02 0.04 0.1 0.15 0.12). run.py's default 0.15 (run.py:61) is the 70 % value of that table.
Paper, LLaMA-7B 50 %, Wanda: 7.17 (uniform 7.26) on WikiText-2.
"""
import torch

NAME = "dlp_wanda"
GROUP = "row"
NEEDS = ("sqnorm",)
STATISTIC = "median"                # shipped ratio file + paper; "mean" = the released get_dlp_ratios
ALPHAS = {10: 0.06, 20: 0.02, 30: 0.04, 40: 0.02, 50: 0.04, 60: 0.1, 70: 0.15, 80: 0.12}   # paper hyperparameter table
VRAM = "24G"
TIMEOUT = "6h"

DEVIATIONS = """
1. The alpha table of the paper was found by a perplexity sweep on WikiText by the authors; the value is reused, not re-tuned.
2. Sparsities outside the table use run.py's default 0.15.
3. Equal block statistics (division by zero) raise a ValueError. N:M is refused by the harness when allocate() exists (the official
   N:M branch ignores the allocation, i.e. it is plain Wanda N:M).
4. Median instead of the torch.mean of the released get_dlp_ratios (reason in the module docstring). No 50 % ratio file ships, so the
   released code run at 50 % would use the mean; the block sparsities then differ by up to 0.0034 (mean 0.0017).
   The statistic is taken on the CPU over the concatenated fp32 metric as in the official code.
5. Ratios are always computed (official: the shipped JSON is reused at 70 %, alpha 0.15, if it exists).
6. Harness-wide: fast tokenizer (official run.py: AutoTokenizer use_fast=False).
"""


def score(W, stats, ctx):
    return W.abs() * torch.sqrt(stats["sqnorm"].reshape(1, -1))


def layer_summary(i, Ws, stats, ctx):
    A = torch.cat([torch.flatten(score(Ws[n], stats[n], ctx).cpu()) for n in Ws]).float()
    return float(torch.abs(torch.median(A) if STATISTIC == "median" else torch.mean(A)))


def allocate(summaries, sparsity, ctx):
    alpha = ALPHAS.get(round(sparsity * 100), 0.15)
    u = torch.tensor(summaries, dtype=torch.float32)
    total = sum(u)
    imp = torch.stack([1 - x / total for x in u])
    if imp.max() == imp.min():
        raise ValueError("DLP: all blocks have the same statistic")
    d = (imp - imp.min()) * (1 / (imp.max() - imp.min()) * alpha * 2)
    d = (d - torch.mean(d) + (1 - sparsity)).tolist()
    return [0.01 if 1 - x <= 0 else 1 - x for x in d]
