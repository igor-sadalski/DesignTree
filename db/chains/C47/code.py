"""LLM-Barber on Wanda: rebuild the Wanda mask block-aware, with |weight| * |gradient of the attention / MLP reconstruction error|.

Paper : Su et al., "LLM-Barber: Block-Aware Rebuilder for Sparsity Mask in One-Shot for Large Language Models", ICCAD 2025,
        arXiv 2408.10631 (Sec. III, Eqs. for S = |W| |dE/dW| and N = #{S_grow - S_prune > 0} * alpha).
Code  : github.com/YupengSu/LLM-Barber @ 6f5ca4e356de, main.py --prune_method wanda --prune_barber -> lib/llama.py prune_wanda (130-197),
        mask_rebuild (378-495), prune_barber (497-640); lib/blockgpt.py LlamaAttentionGPT (5-92), LlamaMLPGPT (94-172).

Exact rule:
  1. plain Wanda on the whole model (row-wise, int(C_in * s) lowest).
  2. second sequential pass on the SPARSE model's stream, per decoder block, first self_attn then mlp:
     for every window: x = input of the module and y = output of the module in the sparse block; the DENSE module (fp32 copy) is run
     on x, E = MSE(y, dense(x)); G = mean over windows of (dE/dW_dense)^2 (blockgpt.py 61-79, 143-159).
     Score S = |W_dense| * sqrt(G) (prune_metric WD, llama.py 389-390). Per row ("output1"): grow = S of pruned weights sorted
     descending, prune = S of kept weights ascending, r = #{grow_k - prune_k > 0}, k = int(r * threshold);
     weights with S > grow[k] become kept, weights with S < prune[k] become pruned (397-417, 459-468, 478-487); kept weights take
     their dense value. The mlp is rebuilt on the block with the already rebuilt attention; the next block's input is the
     output of the rebuilt block.
Paper vs code (the code decides): the paper has S = |W| |dE/dW| with a squared norm E and motivates it by a Taylor expansion at the SPARSE
network; the code uses the root of the window mean of the squared gradients, differentiates at the DENSE weights (on the sparse stream's
inputs, target = sparse output) and uses MSELoss, i.e. the mean of the squares (same ranking as the sum).

Defaults: prune_granularity output1, threshold 0.01, metric WD, 128 C4 windows: README and script/unstructure_spasity/llama-7b.sh:63-67
("llama-7b wanda unstructured 50% barber"); no weight reconstruction (retain_reconstruction off).
Paper, LLaMA-7B 50 %, on Wanda: 7.118 (Wanda 7.254) on WikiText-2.
"""
import copy

import torch
import torch.nn as nn

NAME = "llm_barber_wanda"
NEEDS = ("sqnorm",)
THRESHOLD = 0.01
VRAM = "30G"
TIMEOUT = "6h"

DEVIATIONS = """
1. The dense model is kept as per-block fp16 weight copies on the CPU instead of a second model on the GPU (same numbers).
2. The per-row Python loop of mask_rebuild is vectorised (inf-padded sorts); same thresholds and strict inequalities.
3. The second (post-loss, logging only) passes are skipped: the extra attention pass has no effect, the MLP post-pass is the
   pass that yields the next block's inputs and is kept.
4. The dense module uses the SDPA attention of the installed transformers; the official run pins transformers==4.44.0
   (requirements.txt) and main.py get_llm passes no attn_implementation, so it also runs SDPA (the 4.44 LLaMA default).
5. N:M is not ported (the official branch has its own per-group rule); the 50 % unstructured script is.
6. The harness tokenizes the C4 windows with AutoTokenizer's default (fast) tokenizer; the official main.py:73 uses use_fast=False. Harness-wide,
   not specific to LLM-Barber; seed and window draws are the get_c4 ones.
"""


@torch.no_grad()
def mask_rebuild(W_dense, pruned, G):
    """New mask (True = pruned) for one linear, granularity output1."""
    S = W_dense.float().abs() * torch.sqrt(G)
    inf = float("inf")
    grow = torch.sort(torch.where(pruned, S, -inf), dim=1, descending=True)[0]
    prn = torch.sort(torch.where(pruned, inf, S), dim=1)[0]
    r = ((grow - prn) > 0).sum(1, keepdim=True)          # padded entries give -inf or nan-free False
    n_g, n_p = pruned.sum(1, keepdim=True), (~pruned).sum(1, keepdim=True)
    k = (r * THRESHOLD).to(torch.long)
    tg = grow.gather(1, torch.minimum(k, (n_g - 1).clamp_min(0)))
    tp = prn.gather(1, torch.minimum(k, (n_p - 1).clamp_min(0)))
    empty = (n_g == 0) | (n_p == 0)
    tg, tp = torch.where(empty, inf, tg), torch.where(empty, -inf, tp)
    new = pruned.clone()
    new[S > tg] = False
    new[S < tp] = True
    return new


def _rebuild(core, layer, prefix, dense_w, inps, kw, rope):
    """Score and rebuild the masks of one module (self_attn or mlp) of the sparse block."""
    module = getattr(layer, prefix)
    lins = {n: m for n, m in core.find_linears(layer).items() if n.startswith(prefix + ".")}
    dense = copy.deepcopy(module).float()
    for n, m in core.find_linears(dense).items():
        m.weight = nn.Parameter(dense_w[f"{prefix}.{n}"].to(m.weight.device).float(), requires_grad=True)
    dm = {f"{prefix}.{n}": m for n, m in core.find_linears(dense).items()}
    G = {n: torch.zeros_like(m.weight) for n, m in dm.items()}
    seen = {}
    to32 = lambda v: v.detach().float() if torch.is_tensor(v) and v.is_floating_point() else \
        type(v)(to32(x) for x in v) if isinstance(v, (tuple, list)) else v
    first = lambda o: o[0] if isinstance(o, tuple) else o
    h1 = module.register_forward_pre_hook(lambda m, a, k: seen.update(a=a, k=k), with_kwargs=True)
    h2 = module.register_forward_hook(lambda m, a, o: seen.update(y=first(o)))
    dev = core.layer_device(layer)
    for j in range(inps.shape[0]):
        with torch.no_grad():
            layer(inps[j].unsqueeze(0).to(dev, non_blocking=True), **kw)
        with torch.enable_grad():
            args = [to32(a) for a in seen["a"]]
            kw32 = {n: to32(v) for n, v in seen["k"].items()}
            if "position_embeddings" in kw32:
                kw32["position_embeddings"] = rope           # fp32 cos/sin instead of the fp16 ones of the sparse stream
            out = first(dense(*args, **kw32))
            loss = nn.functional.mse_loss(out, to32(seen["y"]))
            grads = torch.autograd.grad(loss, [m.weight for m in dm.values()])
        for n, g in zip(dm, grads):                      # running mean of the squared gradients (blockgpt.py 76-79)
            G[n] = G[n] * (j / (j + 1)) + g ** 2 / (j + 1)
    h1.remove(), h2.remove()
    for n, lin in lins.items():
        W = dense_w[n].to(lin.weight.device)
        mask = mask_rebuild(W, lin.weight.data == 0, G[n])
        W = W.clone()
        W[mask] = 0
        lin.weight.data.copy_(W)


def prune_model(model, windows, T):
    core, s = T["core"], T["sparsity"]
    layers = model.model.layers
    dense = [{n: m.weight.data.detach().cpu().clone() for n, m in core.find_linears(l).items()} for l in layers]

    def wanda(i, layer, D):
        for n, lin in D["linears"].items():
            W = lin.weight.data
            metric = W.abs() * torch.sqrt(D["stats"][n]["sqnorm"].reshape(1, -1))
            W.scatter_(1, torch.sort(metric, dim=-1, stable=True)[1][:, :int(W.shape[1] * s)], 0.0)

    T["seq_loop"](model, windows, wanda, needs=NEEDS)
    with torch.no_grad():
        inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
        outs = core._like(inps)
        dev = core.layer_device(layers[0])
        rope = model.model.rotary_emb(inps[0:1].to(dev).float(), torch.arange(inps.shape[1], device=dev).unsqueeze(0))
    for i, layer in enumerate(layers):
        for prefix in ("self_attn", "mlp"):
            _rebuild(core, layer, prefix, dense[i], inps, kw, rope)
        with torch.no_grad():
            core.run_layer(layer, inps, outs, kw)
        inps, outs = outs, inps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        T["log"](f"LLM-Barber: block {i} rebuilt")
    return {}
