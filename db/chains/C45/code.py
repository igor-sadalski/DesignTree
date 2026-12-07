"""NeuronAL w. Wanda: block-wise then row-wise sparsity chosen by zeroth-order search on the alignment of dense and sparse activations.

Paper : Cunegatti, Custode, Iacca, "Zeroth-Order Adaptive Neuron Alignment Based Pruning without Re-Training", TMLR 2025,
        arXiv 2411.07066 (Sec. 4, Algorithm 1).
Code  : github.com/eliacunegatti/NeuroAL @ e30b6cc9a424, main.py --prune_method wanda --top_up neuroal --neuroal_step both ->
        sparsity_distribution.py get_neuroal_sparsity_distribution (12-122), lib/neuroal.py, lib/utils.py compute_mask (450-472),
        lib/prune.py prune_wanda (32-100), ops/mask_gen (keeps the first top_k sorted indices of every row).

Exact rule (8 calibration windows for the search):
  candidate evaluation (get_neuroal_block / _row): layer by layer on the sparse stream, dense block -> a_dense = sqrt(scaler_row) of every
    linear, Wanda mask from a_dense, sparse block -> a_sparse and the next block's inputs, weights restored;
    cost = sum over linears of || a_dense/sum - a_sparse/sum ||_2 / C_in  (170, 240).
  block step : density of block l is linear in depth, from 1-S+lambda (first) to 1-S-lambda (last) (get_distribution_block 6-29, sorted
    decreasing, clipped to sparsity [0.01, 0.99]); lambda in 14 values 0.01..0.25 (S < 0.8); argmin cost, Wanda row mask int(C_in S_l).
  row step   : alignment of a linear's input neurons d = a_dense - a_sparse (from the best block candidate) is moved to the linear
    that PRODUCES those neurons: q,k,v <- o_proj inputs; o <- gate inputs; gate,up <- down inputs; down <- next block's q inputs
    (get_distribution_row 33-66); density of row j = minmax(d_j) * 2 mu, re-centred to mean 1 - S_l, sparsity clipped to [0.01, 0.99];
    the last block stays uniform; sum(d) == 0 -> uniform. mu in 15 values 0.00..0.25; argmin cost with a per-row Wanda mask that
    keeps the int((1 - s_j) C_in) best weights of row j.
  final      : sequential Wanda on all 128 windows with the chosen per-row sparsities.

Defaults: everything above is hard-coded in the repository (nsamples 8: sparsity_distribution.py:32; lambda lists: 44/46, 87).
Paper, 50 % Wanda: LLaMA-2-7B 6.92 (uniform 6.92); LLaMA-1-7B only at 60-80 % (70 %: 21.5).
"""
import numpy as np
import torch

NAME = "neuronal_wanda"
NEEDS = ("sqnorm",)
N_SEARCH = 8
LAMBDAS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 0.25]        # S < 0.8
LAMBDAS_HIGH = LAMBDAS[:-1]                                                                          # S >= 0.8
MUS = [0.0] + LAMBDAS
VRAM = "28G"
TIMEOUT = "6h"

DEVIATIONS = """
1. The 8 search windows are the first 8 of the harness's 128 (official: a second get_loaders call with the same seed, i.e. also the
   first 8 of the same sequence of random draws).
2. Producer -> consumer names are explicit (q,k,v,o,gate,up,down) instead of positional indices; same pairs for the transformers
   module order gate, up, down. (Under old transformers with the order gate, down, up the official positional code would move up_proj's
   input alignment, length d_model, to gate and down; that would not even have matching shapes, so the order above is meant.)
3. mask_gen (CUDA extension) is replaced by scatter on the sorted indices; same mask.
4. A row-alignment vector with max == min (0/0 in the official code) keeps the block's uniform sparsity.
5. Keeping int((1-s) C_in) weights per row makes the actual sparsity up to 1/C_in per row above the target, and rows clipped to
   [0.01, 0.99] are not re-centred (lib/neuroal.py:95-98); both as in the official code (about +1e-4 overall at C_in = 4096).
6. The alignment vectors are stored on the CPU, so the sum(d) == 0 test sums on the CPU (official: on the GPU, lib/neuroal.py:84).
   Different fp32 summation order; it matters only if a rounded sum is exactly 0.
7. Environment of the shared harness: transformers 5.2.0, torch 2.14.1 and the default (fast) tokenizer (official: deps/requirements.txt
   transformers 4.38.1, torch 2.2.1, use_fast=False main.py:126).
"""


def _row_mask(metric, s):
    idx = torch.sort(metric, dim=-1, stable=True)[1][:, :int(metric.shape[1] * s)]
    return torch.zeros_like(metric, dtype=torch.bool).scatter_(1, idx, True)


def _neuron_mask(metric, s_rows):
    """Row j keeps its int((1 - s_j) * C_in) largest scores."""
    idx = torch.sort(metric, dim=-1, stable=True, descending=True)[1]
    keep = (torch.tensor(1 - np.asarray(s_rows, dtype=float), device=metric.device) * metric.shape[1]).to(torch.long)
    drop = torch.arange(metric.shape[1], device=metric.device).reshape(1, -1) >= keep.reshape(-1, 1)
    return torch.zeros_like(metric, dtype=torch.bool).scatter_(1, idx, drop)


def _forward(core, layer, inps, kw):
    lins = core.find_linears(layer)
    col = {n: core.Stats(m, NEEDS) for n, m in lins.items()}
    hs = [m.register_forward_hook((lambda n: lambda _, i, o: col[n].add(i[0].data, o.data))(n)) for n, m in lins.items()]
    outs = core._like(inps)
    core.run_layer(layer, inps, outs, kw)
    for h in hs:
        h.remove()
    return {n: torch.sqrt(c.finish()["sqnorm"]) for n, c in col.items()}, outs


def _evaluate(core, layers, inps, kw, dist, mask_fn):
    """Cost of one candidate sparsity distribution and the raw alignment vectors dense - sparse (weights restored)."""
    cost, align = 0.0, {}
    for i, layer in enumerate(layers):
        lins = core.find_linears(layer)
        dense, _ = _forward(core, layer, inps, kw)
        saved = {n: m.weight.data.clone() for n, m in lins.items()}
        for n, m in lins.items():
            m.weight.data[mask_fn(saved[n].abs() * dense[n].reshape(1, -1), dist[i, n])] = 0
        sparse, inps = _forward(core, layer, inps, kw)
        for n, m in lins.items():
            m.weight.data = saved[n]
            diff = dense[n] / dense[n].sum() - sparse[n] / sparse[n].sum()
            cost += torch.norm(diff, p=2).item() / diff.numel()
            align[i, n] = (dense[n] - sparse[n]).cpu()
    return cost, align


def block_distribution(L, names, S, lam):
    g = np.arange(1, L + 1)
    g = (g - g.min()) * (1 / (g.max() - g.min()) * lam * 2)
    g = sorted(g - np.mean(g) + (1 - S), reverse=True)
    s = [0.01 if 1 - d <= 0 else 0.99 if 1 - d >= 1 else 1 - d for d in g]
    return {(i, n): s[i] for i in range(L) for n in names}


CONSUMER = {"self_attn.q_proj": "self_attn.o_proj", "self_attn.k_proj": "self_attn.o_proj", "self_attn.v_proj": "self_attn.o_proj",
            "self_attn.o_proj": "mlp.gate_proj", "mlp.gate_proj": "mlp.down_proj", "mlp.up_proj": "mlp.down_proj"}


def row_distribution(layers, find_linears, base, mu, align):
    out, L = {}, len(layers)
    for i, layer in enumerate(layers):
        for n, m in find_linears(layer).items():
            rows, s = m.weight.shape[0], base[i, n]
            if i == L - 1:
                out[i, n] = [s] * rows
                continue
            d = align[i, CONSUMER[n]] if n in CONSUMER else align[i + 1, "self_attn.q_proj"]
            g = d.double().numpy()
            if d.sum() == 0 or g.max() == g.min():
                out[i, n] = [s] * rows
                continue
            g = (g - g.min()) / (g.max() - g.min()) * mu * 2
            g = g - (np.mean(g) - (1 - s))
            out[i, n] = np.clip(1 - g, 0.01, 0.99)
    return out


@torch.no_grad()
def prune_model(model, windows, T):
    core, S, log = T["core"], T["sparsity"], T["log"]
    layers = model.model.layers
    L, names = len(layers), list(core.find_linears(layers[0]))
    inps, kw = core.capture_inputs(model, windows[:N_SEARCH], T["device"], "gpu")
    lams = LAMBDAS if S < 0.8 else LAMBDAS_HIGH
    block = {}
    for lam in lams:
        dist = block_distribution(L, names, S, lam)
        block[lam] = (*_evaluate(core, layers, inps, kw, dist, _row_mask), dist)
        log(f"NeuronAL block lambda {lam}: {block[lam][0]:.6g}")
    best = min(lams, key=lambda l: block[l][0])
    base, align = block[best][2], block[best][1]
    costs = {}
    for mu in MUS:
        dist = row_distribution(layers, core.find_linears, base, mu, align)
        costs[mu] = (_evaluate(core, layers, inps, kw, dist, _neuron_mask)[0], dist)
        log(f"NeuronAL row lambda {mu}: {costs[mu][0]:.6g}")
    best_mu = min(MUS, key=lambda m: costs[m][0])
    dist = costs[best_mu][1]
    del inps

    def layer_fn(i, layer, D):
        for n, lin in D["linears"].items():
            W = lin.weight.data
            W[_neuron_mask(W.abs() * torch.sqrt(D["stats"][n]["sqnorm"].reshape(1, -1)), dist[i, n])] = 0

    T["seq_loop"](model, windows, layer_fn, needs=NEEDS)
    return {"block_lambda": best, "row_lambda": best_mu, "block_costs": [block[l][0] for l in lams],
            "row_costs": [costs[m][0] for m in MUS]}
