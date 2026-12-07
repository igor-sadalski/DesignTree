"""Pruner-Zero (Dong, Li, Tang, Liu, Pan, Wang, Chu, ICML 2024, "Pruner-Zero: Evolving Symbolic Pruning Metric from
Scratch for Large Language Models", arXiv 2406.02924, papers/prunerzero_2406.02924.pdf).

Official code: https://github.com/pprp/Pruner-Zero, commit db70134ed7d4c521a57060fd698f353d04268429 (repos/pruner-zero).
The rule is taken from the code (main.py --prune_method pruner-zero, --json_tree data/best_tree.json (default, line 48)
-> lib/prune.py prune_pruner_zero, lines 423-520, evaluating the tree with lib/gptree.py GPTree.forward):

best_tree.json = mul(abs(mul(W, W)), mms(G))   (paper Eq. 2: |(|W| x |W|)| x sigma(|G|))
    W = |W| (lib/prune.py line 467, fp16) .to(fp32) (line 472)
    G = gradients[f"{name}_layer_{i}"].to(fp32) (lines 469, 473), no abs (the stored l2 norm is >= 0 anyway)
    mul = elementwise product (gptree.py lines 27-32), abs = torch.abs (59-63),
    mms(x) = (x - x.min()) / (x.max() - x.min()) over the WHOLE weight matrix (gptree.py lines 98-103)
    S_ij = |W_ij|^2 * (G_ij - min G) / (max G - min G)          all fp32; X (activations) is not in the tree
G = the l2 gradient file (scripts/llama_7b.sh: gradient_path = gradients_aggregrate_norm_l2_model_<model>.pth) of
lib/gradient_computation.py (copied from GBLM-Pruner): fp16(sqrt(sum_k (100 g_k)^2)) over the per-window gradients of
the dense fp16 model, on 128 WikiText-2 TRAIN windows x 2048 tokens, seed 0 (scripts/grad_computation.sh,
get_loaders('wikitext2') at lines 236-241; the paper, Sec. 4.1: "we use WikiText2 to estimate ... Gradients (G)").
Hence GRADS_DATASET = "wikitext2": run with the grads of
    CUDA_VISIBLE_DEVICES=0 python harness/grads.py --model llama-7b --out cache/grads/llama-7b-wikitext2 \
        --dataset wikitext2 --kinds grad_l2
(the GBLM C4 grads in cache/grads/llama-7b also work, but are not the official setting).

Comparison group (lines 478-510): unstructured = per output row, stable sort, the int(cols * sparsity) lowest; N:M =
topk(largest=False) of n in every block of m consecutive inputs of a row (lines 479-484). No weight update.
--use_variant off (default). The pruning loop is Wanda's (128 C4 windows, sequential layers), but since the tree has no
X the mask depends only on the dense weights and the gradient file.

Deviations from the official run:
  - N:M blocks: one vectorised topk over (rows, cols/m, m) (prune_lib.select_mask) instead of the per-block loop;
  - gradients from harness/grads.py (single GPU, sdpa, tokenizer of common.load_model instead of use_fast=False);
  - if max G == min G in a matrix, mms is 0/0 = NaN in the official code too; the harness then stops (never seen).
Model note: main.py sets model.seqlen = config.max_position_embeddings (line 29): 2048 for LLaMA-1, 4096 for LLaMA-2
(that is why their LLaMA-2-7B dense ppl is 5.12); gradients always use 2048 (gradient_computation.py line 240).

Self-contained copy: this file is published/prunerzero.py of the experiment folder, unchanged (the module only reads
the harness-provided stats["grad_l2"]; the gradient file comes from the harness `--grads` directory, harness/grads.py
output, <dir>/grad_l2/<layer>.<name>.pt, GRADS_DATASET = "wikitext2"). The file is loaded by
`submission/llm weight prunning/harness/prune_bench.py` (importlib from its path; the harness supplies the Stats dict,
select_mask and the layer-by-layer loop of the original experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py).
"""
import torch

NAME = "prunerzero"
GROUP = "row"                    # per output row (lib/prune.py lines 486-510)
GRAD = "grad_l2"                 # scripts/llama_7b.sh uses the l2 gradient file
NEEDS = (GRAD,)
GRADS_DATASET = "wikitext2"      # official gradient calibration set (see docstring); grads dir <model>-wikitext2


def mms(x):
    """gptree.py lines 98-103: min-max scale to [0, 1] over the whole tensor."""
    return (x - x.min()) / (x.max() - x.min())


def official_metric(W16, G):
    """GPTree.forward of best_tree.json: mul(abs(mul(W, W)), mms(G)) with W = |W|.to(fp32), G.to(fp32)."""
    W = torch.abs(W16).to(dtype=torch.float32)
    G = G.to(dtype=torch.float32)
    return torch.abs(W * W) * mms(G)


def score(W, stats, ctx):
    return official_metric(W.to(torch.float16), stats[GRAD])
