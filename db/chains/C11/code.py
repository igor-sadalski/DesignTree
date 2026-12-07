"""GBLM-Pruner (Das, Ranjan, Sun, Ma, Shen, "Beyond Size: How Gradients Shape Pruning Decisions in Large Language
Models", arXiv 2311.04902, papers/gblm_2311.04902.pdf).

Official code: https://github.com/VILA-Lab/GBLM-Pruner, commit b59221570017d2e1dac45cb1c16f1c54ba4d8ea1 (repos/gblm-pruner).
The rule is taken from the code (main.py --prune_method gblm -> lib/prune.py prune_gblm, lines 216-312):

Score of W_ij of one nn.Linear (W: out x in, fp16 for the real model), lines 259-263 (defaults --gradient_inv off):
    W_metric = |W_ij| * sqrt(scaler_row_j)                          fp16 |W| x fp32 -> fp32           (line 259)
    W_metric_grad = |W_ij| * |G_ij|                                 fp16 x fp16 -> fp16 (!)            (line 262)
    S_ij = W_metric + W_metric_grad.to(fp32)                                                            (line 263)
G = the gradient file given by --gradient_path, a dict of fp16 tensors from gradient_computation.py
(harness/grads.py reproduces it): over the 128 C4 calibration windows, the l1 norm of the per-window gradients of the
dense fp16 model times scale = 100: G = sum_k |100 g_k| (accumulated in fp16), or l2: G = fp16(sqrt(sum_k (100 g_k)^2)).
The paper's alpha = 100 (Eq. 15) is this scale; the paper's main results (Table 3, "GBLM-Pruner l1") use the l1 file,
so GRAD = "grad_l1" here; the l2 variant (Table 14, and Pruner-Zero's Table 13 "GBLM-Pruner2") is GRAD = "grad_l2".
scaler_row is Wanda's statistic (lib/layerwrapper.py add_batch = harness sqnorm): mean over windows of sum over tokens
of x_j^2 in fp32, collected sequentially (inputs of layer i come from the already pruned layers < i).

Comparison group (lines 269-301): unstructured = per output row, stable sort, the int(cols * sparsity) lowest
(Wanda's rule, the paper's "(output,1)" group, Table 2); N:M = topk(largest=False) of n in every block of m consecutive
inputs of a row (lines 271-275). No weight update. --use_variant off (default).

Setting (main.py defaults / run_gblm_prune.sh): 128 C4 windows x 2048 tokens, seed 0, every decoder nn.Linear, uniform
sparsity. Gradient pre-computation (one GPU job, ~10 min for 7B on an H100):
    CUDA_VISIBLE_DEVICES=0 python harness/grads.py --model llama-7b --out cache/grads/llama-7b
then run.py --method gblm --grads cache/grads/llama-7b.

Deviations from the official run:
  - fp16 overflow guard: if |W| * |G| overflows fp16 to +inf, or is NaN (|W| = 0 times an inf in the fp16 l1 file)
    (official: kept as inf / NaN; torch.sort and topk rank finite < inf < NaN, so those weights are kept), NaN becomes
    the largest fp32 value and +inf the next float below it, which ranks the same; the harness rejects non-finite
    scores;
  - N:M blocks: one vectorised topk over (rows, cols/m, m) (prune_lib.select_mask) instead of the per-block loop;
  - calibration windows / gradients: same C4 shard and random.seed sampling, but the tokenizer of common.load_model
    (official: LlamaTokenizer use_fast=False); gradients from harness/grads.py (single GPU, sdpa; see its docstring);
  - LLaMA layer kwargs: the official Catcher keeps attention_mask/position_ids (transformers 4.3x); the harness passes
    the captured position embeddings (transformers 5.x), same computation.

Self-contained copy: this file is published/gblm.py of the experiment folder, unchanged (the module only reads the
harness-provided stats["sqnorm"] and stats["grad_l1"]; the gradient file comes from the harness `--grads` directory,
harness/grads.py output, <dir>/grad_l1/<layer>.<name>.pt). The file is loaded by
`submission/llm weight prunning/harness/prune_bench.py` (importlib from its path; the harness supplies the Stats dict,
select_mask and the layer-by-layer loop of the original experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py).
"""
import torch

NAME = "gblm"
GROUP = "row"                    # (output,1): per output row, Wanda's sort (lib/prune.py lines 277-301)
GRAD = "grad_l1"                 # paper's main results use the l1-aggregated gradient (Table 3, "GBLM-Pruner l1")
NEEDS = ("sqnorm", GRAD)


def official_metric(W16, scaler_row, G16):
    """lib/prune.py lines 259-263 verbatim on (fp16 W, fp32 scaler_row, fp16 G)."""
    W_metric = torch.abs(W16) * torch.sqrt(scaler_row.reshape((1, -1)))
    W_metric_grad = torch.abs(W16) * torch.abs(G16)
    return W_metric.to(dtype=torch.float32) + W_metric_grad.to(dtype=torch.float32)


_FMAX = torch.finfo(torch.float32).max
_BELOW_FMAX = torch.nextafter(torch.tensor(_FMAX), torch.tensor(0.0)).item()


def score(W, stats, ctx):
    # W arrives as fp32 copy of the fp16 weight (exact), the gradient file as fp32 of the official fp16 values (exact)
    s = official_metric(W.to(torch.float16), stats["sqnorm"].float(), stats[GRAD].to(torch.float16))
    # Non-finite scores (fp16 overflow of |W|*|G|, or an inf in the fp16 l1 file): the official torch.sort / topk rank
    # finite < +inf < NaN, so these weights are KEPT. NaN arises from |W| = 0 times G = inf. Map NaN -> fp32 max and
    # +inf -> the next float below it, which keeps exactly that order (the harness rejects non-finite scores).
    # (Before the verifier's fix NaN went to 0, i.e. pruned first: opposite of the official ranking.)
    return torch.nan_to_num(s, nan=_FMAX, posinf=_BELOW_FMAX)
