"""EvoPress (unstructured sparsity): (1+lambda) evolutionary search of the sparsity level of every linear over a SparseGPT database.

Paper : Sieberling, Kuznedelev, Kurtic, Alistarh, "EvoPress: Accurate Dynamic Model Compression via Evolutionary Search",
        arXiv 2410.14649, ICML 2025.
Code  : github.com/IST-DASLab/EvoPress @ a66a6974e91d (code_manifest.csv) -> papers/EvoPress/code
        (prune.py + src/fast_obc.py = database; evo_prune_search.py = search; scripts/run_sparse_gpt.sh, run_prune_search.sh).

Rule:
  Database (src/pruner.py _prune_group, 145-165; src/fast_obc.py): every linear is pruned independently with the DENSE model's
    Hessian H = 2/N sum X X^T (the blocks stay dense), damping 1 % of mean diag, blocks of 128 columns, per-block threshold
    (the round(numel s)-th smallest W^2 / diag(Hinv-Cholesky)^2 is pruned), OBS update; one weight per level
    l in {-8..8} at sparsity s + l D / numel(W), D = 1,000,000 weights.
  Search (evo_prune_search.py 225-305): parent = all levels 0.  400 generations of
    64 offspring = parent with min(U{1..3}, U{1..3}) level switches (one random layer -1, one random layer +1; no duplicates);
    selection on random calibration sequences, fitness = KL(dense || candidate) on the logits (src/metrics.py compute_kl_div):
        64 -> 8 on 2048 tokens, 8 -> 2 on 16384 tokens, 2 + parent -> 1 on 65536 tokens (Algorithm 1 with multi-step selection).
  Result: the final parent's stitched weights (average sparsity exactly that of level 0 up to the per-block rounding).
Defaults: generations 400, offspring 64, survivors 8 2 1, tokens 2048 16384 65536, KL (scripts/run_prune_search.sh); weights_diff 1000000,
    num_levels 8 (scripts/run_sparse_gpt.sh); rel_damp 1e-2, block_size 128 (prune.py:60-61); seed 0.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

NAME = "evopress"
NEEDS = ("gram",)
VRAM = "30G"
TIMEOUT = "10h"
GENERATIONS, OFFSPRING, SURVIVORS, TOKENS = 400, 64, (8, 2, 1), (2048, 16384, 65536)
WEIGHTS_DIFF, NUM_LEVELS, REL_DAMP, BLOCK, SEED = 1_000_000, 8, 1e-2, 128, 0

DEVIATIONS = """
1. Calibration data: the harness's 128 C4-train windows of 2048 tokens (262,144 tokens) for the database and for the search, instead of
   FineWeb-Edu with 8,388,608 tokens (database) and 524,288 tokens (search). Official sequences are whole documents of variable length,
   split only above 4096 (Llama-2-7B, README.md:41) / 8192 tokens and tokenized without special tokens (src/data_utils.py:65-89); a window
   is a random slice of one document longer than 2048 tokens, tokenized with the tokenizer's default BOS (kept only if the slice starts at 0).
   Token counts per selection stage are the official ones, but an official minibatch takes as many sequences as needed and truncates
   the last one, whereas 2048 tokens is always exactly one window here. H = 2/N sum X X^T divides by the number of sequences officially, of windows here:
   a scale factor only, which cancels (damping relative to the mean diagonal).
2. The database stays in host memory, packed (fp16 nonzeros + bit mask, about 125 GB at LLaMA-7B for 17 levels), because the method
   may write no files; officially 100-200 GB of .pth files. Same weights.
3. All levels of a linear are solved in one pass (levels stacked as extra rows, thresholds per level and block); identical arithmetic.
4. Search model = the harness's fp16 LLaMA (SDPA); logits upcast to fp32 for the KL as transformers 4.43 did; targets kept fp16 on CPU.
5. If the smallest linear has fewer than 2 x num_levels x D weights (test model only), D = prune.py's own default
   int(0.5 min(s, 1 - s) / num_levels hidden^2). With fewer than 65,536 calibration tokens (test model only) the stage sizes are scaled down.
6. No evaluation during the search (the official script logs FineWeb / WikiText-2 / C4 perplexity every 10 generations; not used by it).
   random.Random(0) instead of the global generator.
7. Sparsity 0.5 (harness); scripts/run_sparse_gpt.sh ships Mistral-7B-v0.3 at 0.7. The paper's Llama-2-7B 50 % table (tab:sparsity_50) has no
   script of its own, so its other settings are assumed to be those of the shipped scripts.
"""


# ------------------------------------------------------------------------------------------------ SparseGPT database
def solve_levels(W, H, sparsities):
    """FastOBC.prune for all sparsities at once; returns [levels, rows, cols] in fp32."""
    W, H = W.clone().float(), H.clone()
    rows, cols = W.shape
    d = torch.arange(cols, device=W.device)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    H[d, d] += REL_DAMP * torch.diag(H).mean()
    W[:, dead] = 0
    zero = W.eq(0).all(dim=0)
    H[zero, :] = 0
    H[:, zero] = 0
    H[zero, zero] = 1
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    del H
    n = len(sparsities)
    w = W.repeat(n, 1)
    del W
    for c1 in range(0, cols, BLOCK):
        c2 = min(c1 + BLOCK, cols)
        wb, Hb = w[:, c1:c2].clone(), Hinv[c1:c2, c1:c2]
        score = wb ** 2 / Hb.diag().reshape(1, -1) ** 2
        mask = torch.empty_like(score, dtype=torch.bool)
        for l, s in enumerate(sparsities):
            sl = score[l * rows:(l + 1) * rows]
            mask[l * rows:(l + 1) * rows] = sl > torch.kthvalue(sl.reshape(-1), max(1, round(sl.numel() * s)))[0]
        res, errs = torch.zeros_like(wb), torch.zeros_like(wb)
        for i in range(c2 - c1):
            q = wb[:, i].clone()
            q[~mask[:, i]] = 0
            res[:, i] = q
            err = (wb[:, i] - q) / Hb[i, i]
            wb[:, i:].addr_(err, Hb[i, i:], alpha=-1)
            errs[:, i] = err
        w[:, c1:c2] = res
        w[:, c2:].addmm_(errs, Hinv[c1:c2, c2:], alpha=-1)
    return w.reshape(n, rows, cols)


BITS = [1, 2, 4, 8, 16, 32, 64, 128]


def pack(W):
    m = (W != 0).flatten()
    pad = (-m.numel()) % 8
    b = F.pad(m, (0, pad)).reshape(-1, 8).to(torch.uint8)
    b = (b * torch.tensor(BITS, dtype=torch.uint8, device=W.device)).sum(1, dtype=torch.uint8)
    return W.flatten()[m].cpu(), b.cpu()


def unpack_into(lin, packed):
    v, b = packed
    W = lin.weight.data
    b, v = b.to(W.device), v.to(W.device)
    m = ((b.unsqueeze(1) & torch.tensor(BITS, dtype=torch.uint8, device=W.device)) != 0).reshape(-1)[:W.numel()]
    flat = torch.zeros(W.numel(), dtype=W.dtype, device=W.device)
    flat[m] = v.to(W.dtype)
    W.copy_(flat.reshape(W.shape))


# --------------------------------------------------------------------------------------------------------- search
def kl_div(logits, target):
    """Token mean of KL(target || logits) over all but the last position (compute_kl_div, chunks of 1024)."""
    lo, tg, tot, n = logits[:, :-1, :], target[:, :-1, :], 0.0, 0
    for i in range(0, lo.shape[1], 1024):
        a = lo[:, i:i + 1024].reshape(-1, lo.shape[-1]).float().log_softmax(dim=-1)
        t = tg[:, i:i + 1024].reshape(-1, tg.shape[-1]).float().log_softmax(dim=-1)
        tot = tot + F.kl_div(a, t, log_target=True, reduction="sum")
        n += a.shape[0]
    return tot, n


@torch.no_grad()
def prune_model(model, windows, T):
    dev, core, s0 = torch.device(T["device"]), T["core"], T["sparsity"]
    layers, rng = model.model.layers, random.Random(SEED)
    mods = {f"model.layers.{i}.{n}": m for i, l in enumerate(layers) for n, m in core.find_linears(l).items()}
    names = sorted(mods)                                         # sorted(os.listdir(sparse_weights_path))
    diff, hid = WEIGHTS_DIFF, model.config.hidden_size
    if min(m.weight.numel() for m in mods.values()) < 2 * NUM_LEVELS * diff:
        diff = max(1, int(0.5 * min(s0, 1 - s0) / NUM_LEVELS * hid ** 2))
    data = [w.to(dev) for w in windows]
    model.config.use_cache = False
    target = [model(w).logits.to(torch.float16 if dev.type == "cuda" else torch.float32).cpu() for w in data]
    db = {}

    def layer_fn(i, layer, L):                                   # leaves the layer dense
        for n, lin in L["linears"].items():
            num = lin.weight.numel()
            lo = min(int(s0 // (diff / num)), NUM_LEVELS)
            hi = min(int((1 - s0) // (diff / num)), NUM_LEVELS)
            w = solve_levels(lin.weight.data, 2 * L["stats"][n]["gram"], [s0 + l * diff / num for l in range(-lo, hi + 1)])
            db[f"model.layers.{i}.{n}"] = {l: pack(w[l + lo].to(lin.weight.dtype)) for l in range(-lo, hi + 1)}
            del w

    T["seq_loop"](model, windows, layer_fn, needs=NEEDS)
    T["log"](f"evopress database done, D = {diff}")
    if T["progress"]:
        T["progress"](0, GENERATIONS)
    state = [None] * len(names)

    def load(new):
        for k, name in enumerate(names):
            if new[k] != state[k]:
                unpack_into(mods[name], db[name][new[k]])
                state[k] = new[k]

    def select(cands, num_survive, num_tokens):
        ids, batch, used = [], [], 0
        while used < num_tokens:                                 # exactly num_tokens tokens
            j = rng.randint(0, len(data) - 1)
            if j in ids:
                continue
            ids.append(j)
            t = min(data[j].shape[1], num_tokens - used)
            batch.append((j, t))
            used += t
        tg = [target[j][:, :t].to(dev) for j, t in batch]
        fit = []
        for c in cands:
            load(c)
            tot, n = 0.0, 0
            for (j, t), g in zip(batch, tg):
                a, b = kl_div(model(data[j][:, :t]).logits, g)
                tot, n = tot + a, n + b
            fit.append((tot / n).item())
        best = np.argsort(fit)[:num_survive]
        return [cands[b] for b in best], [fit[b] for b in best]

    avail = sum(d.shape[1] for d in data)
    tokens_per = TOKENS if avail >= TOKENS[-1] else [max(8, t * avail // 262144) for t in TOKENS]      # second case: tiny test model only
    parent, fitness, curve = [0] * len(names), float("inf"), []
    for g in range(GENERATIONS):
        off = []
        while len(off) < OFFSPRING:
            c = list(parent)
            for _ in range(min(rng.randint(1, 3), rng.randint(1, 3))):
                while True:
                    a = rng.randint(0, len(c) - 1)
                    if c[a] - 1 in db[names[a]]:
                        break
                while True:
                    b = rng.randint(0, len(c) - 1)
                    if c[b] + 1 in db[names[b]]:
                        break
                c[a] -= 1
                c[b] += 1
            if c not in off:
                off.append(c)
        for keep, tokens in zip(SURVIVORS, tokens_per):
            if keep == SURVIVORS[-1] and parent not in off:      # elitist EA
                off.append(parent)
            off, fits = select(off, keep, tokens)
        parent, fitness = off[0], fits[0]
        curve.append(round(fitness, 6))
        if g % 10 == 0 or g == GENERATIONS - 1:
            T["log"](f"evopress generation {g + 1}/{GENERATIONS}: train KL {fitness:.4g}")
        if T["progress"]:
            T["progress"](g + 1, GENERATIONS)
    load(parent)
    return {"weights_diff": diff, "levels": parent, "layer_names": names, "kl_curve": curve}
