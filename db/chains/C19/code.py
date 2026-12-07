"""AutoPrune: LLM-discovered pruning score |W| sqrt(E|x| + sqrt(E x^2)) / ||W_i||_1, one shot on dense-model activations.

Paper : Kang, Lin, Yang, Dai, Wang, "Automatic Pruning Discovery for Large Language Models", arXiv 2511.15390, ICML 2026
        (venue as stated in the repository README).
Code  : github.com/yohbii/AutoPrune @ 3263f68cca60 (code_manifest.csv) -> papers/AutoPrune/code (prune/prune.py,
        scripts/prune_auto.sh; "AutoPrune without Skew").
Variant: without SDSA, uniform 50 %. The paper's main Table (tab:ppl_results, LLaMA-1-7B 50 % = 7.12) is "AutoPrune without SDSA";
    the skew allocation (prune_skew_*.py) is for high sparsity. The LLM search itself (main.py, GCoT) is not run: the released,
    already discovered rule is used (the paper discovers it once on LLaMA-2-7B at 50 % and transfers it).

Rule (prune/prune.py:35-95): all statistics from ONE pass of the dense model over the 128 windows,
    a1_j = mean_w mean_tokens |x_j|,  a2_j = mean_w mean_tokens x_j^2           (hook, 49-55; model dtype, see fp16 note)
    am = clamp(a1, 1e-8),  ar = clamp(sqrt(a2), 1e-8)                                                            (75-76)
    score_ij = |W_ij| sqrt(am_j + ar_j) / (sum_j |W_ij| + 1e-8)                                                  (78-81)
    prune, per output row, the int(cols * s) lowest scores (stable sort); N:M: prune_n lowest of every prune_m   (84-92)
    The row-L1 normaliser cannot change a per-row ranking (up to rounding); it is kept for exactness.
fp16 note: the hook computes |x|, |x|^2 and their token means in the model's fp16 as released, so |x| >= 256 overflows to inf
    and that input column is always kept; reproduced on purpose (the code runs on the same fp16 activations).
Paper vs code (the code is followed): the paper's method table prints sqrt(||X_j||_1 + ||X_j||_2^2), i.e. a squared L2 norm, where the
    code uses mean |x| + sqrt(mean x^2) (prune.py:72-79); its appendix (Pruning Settings) says "sequential weight update", where the code
    makes one dense pass and only then prunes (prune.py:60-94).
"""
import torch

NAME = "autoprune"
NEEDS = ()
VRAM = "20G"
TIMEOUT = "2h"

DEVIATIONS = """
1. Calibration: 128 C4-train windows, as the benchmark requires for every method (PORTING rule 3). The released scripts use
   --dataset wikitext2 (train split) although the dataset flag supports c4, so the paper's 7.12 is not strictly comparable.
2. Statistics are summed on the GPU per window and moved to the CPU as in the hook; no other numerical change.
3. lm_head is outside model.model in both codes and is not pruned.
4. Tokenizer: the harness loads AutoTokenizer's default; official use_fast=False (prune.py:117). Harness-wide; only the windows and the
   evaluation text depend on it.
5. Software: official torch 2.7.0 / transformers 4.53.2 (requirements.txt); harness env torch 2.14.1+cu126 / transformers 5.2.0 (sdpa).
   Harness-wide; same algorithm, fp16 rounding may differ.
"""


@torch.no_grad()
def prune_model(model, windows, T):
    linears = [m for m in model.model.modules() if isinstance(m, torch.nn.Linear)]
    act = {m: [torch.zeros(m.in_features), torch.zeros(m.in_features)] for m in linears}

    def hook(layer, inp, out):
        x = inp[0].detach()
        act[layer][0] += x.abs().mean(dim=1).sum(dim=0).to("cpu")
        act[layer][1] += (x.abs() ** 2).mean(dim=1).sum(dim=0).to("cpu")

    hs = [m.register_forward_hook(hook) for m in linears]
    for w in windows:
        model.model(w.to(T["device"]), use_cache=False)
    for h in hs:
        h.remove()
    n_layers = len(model.model.layers)
    for k, lin in enumerate(linears):
        dev = lin.weight.device
        am = (act[lin][0] / len(windows)).to(dev).clamp_min(1e-8)
        ar = torch.sqrt(act[lin][1] / len(windows)).to(dev).clamp_min(1e-8)
        W = lin.weight.data.to(torch.float32)
        score = (W.abs() * torch.sqrt(am + ar).unsqueeze(0)) / (torch.norm(W, p=1, dim=1, keepdim=True) + 1e-8)
        mask = torch.zeros_like(score, dtype=torch.bool)
        n, m = T["prune_n"], T["prune_m"]
        if n:
            for j in range(0, score.shape[1], m):
                mask.scatter_(1, j + torch.topk(score[:, j:j + m], n, dim=1, largest=False)[1], True)
        else:
            idx = torch.sort(score, dim=-1, stable=True)[1][:, :int(score.shape[1] * T["sparsity"])]
            mask.scatter_(1, idx, True)
        lin.weight.data[mask] = 0
        if T["progress"] and (k + 1) % 7 == 0:
            T["progress"]((k + 1) // 7, n_layers)
    return {"overflow_cols": int(sum(torch.isinf(a[1]).sum().item() for a in act.values()))}
