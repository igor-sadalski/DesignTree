"""SAFE: block-wise output reconstruction with ADMM (sparsity) + SAM (flatness).

Paper : Lee, Lee, Chung, Lee, "SAFE: Finding Sparse and Flat Minima to Improve Pruning", ICML 2025, arXiv 2506.06866
Code  : github.com/LOG-postech/safe-torch @ 1a976734051b -> papers/SAFE/code (language/ = the LLM experiments)
        language/main.py --prune_method safe -> lib/prune.py prune_safe (230-442), lib/optimizers.py SAFE + SAM,
        lib/utils.py projection (6-55). Command: language/scripts/safe.sh (LLaMA-2-7B, 50 %, unstructured).

NOTE: the LLM version does NOT use the language-model loss. Each decoder block is trained alone to reproduce the output of
the still-dense block on the pruned-stream inputs (MSE, prune.py 294-298, 363, 379-383), so the 128 C4 windows are the
official data budget and nothing is reduced.

Exact rule, for each decoder block in order (fp32 weights, inputs = outputs of the already pruned blocks, 436):
  targets  Y = dense_block(X), fp32, no autocast (296-298).
  split    z = P(w), dual u = 0 for the weight of every nn.Linear of the block (optimizers.py 49, 53)
  P        per matrix: thr = sort(|w|)[int(numel * s)], zero every |w| <= thr (utils.py 49-52): one weight more than
           int(numel * s); N:M = the n smallest of every m consecutive inputs of a row (44-48).
  one step (batch of 8 windows, 378-409; optimizers.py 87-109, 187-207):
     g  = grad MSE(block(x), y) under bf16 autocast, for ALL block parameters (linears and the two RMSNorms)
     e  = rho * g / (||g||_2 + 1e-12)  (one norm over all parameters of the block);  w' = w + e             SAM ascent
     g' = grad at w' (same batch);   g' += lambda * (w' - z + u) for the linears: the code evaluates the proximal term at
          the PERTURBED point w' (optimizers.py 119, called before the weights are restored at 205); the paper's
          Algorithm 1 evaluates it at the unperturbed x^(t). The port follows the code.
     w  <- Adam(w, g')
     every K steps ((t + 1) % K == 0): z = P(w + u);  u = u + w - z                                (125-147)
  final    w = P(w) (prune.py 422), then the block's outputs with the pruned weights feed the next block (425-428).
  SAFE+ (ACTIVATION = True, --activation) uses the metric |w| * sqrt(scaler_row) (Wanda statistic of the dense block on the
  same inputs) in P; the published script has --activation False, so plain SAFE is the default here.

Hyperparameters (main.py 138-148 defaults = scripts/safe.sh = paper App. Table "Hyperparameters", Language column):
  lambda 1e-3, batch 8, lr 2e-4 (linear warm-up 2 epochs then linear decay to 0, get_linear_schedule_with_warmup), 30 epochs,
  K = 32, rho = 2e-4, Adam betas (0.9, 0.95), eps 1e-8 (torch default), no weight decay. 128/8 = 16 steps/epoch, 480 steps.
  Not followed: the usage example in language/readme.md (batch 4, lr 1e-4, 10 epochs, rho 0.05, K 10, activation True), which
  contradicts the three sources above. The paper reports SAFE+ as its best LLM variant (texts/4_experiments.tex, LLM results).
"""
import contextlib
import math

import torch

NAME = "safe"
VRAM = "34G"
TIMEOUT = "10h"
LMDA, BATCH, LR, EPOCHS, INTERVAL, WARMUP_EPOCHS, RHO = 1e-3, 8, 2e-4, 30, 32, 2, 2e-4
BETAS, ADAM_EPS, ACTIVATION, SEED = (0.9, 0.95), 1e-8, False, 0

DEVIATIONS = """
1. Seed 0 and the harness's 128 C4-train windows (script: seed 42, same C4 shard and length rule). The batch order is drawn
   from a private generator instead of the DataLoader's global RNG. It is re-seeded for every block, so all blocks see the
   same 30 epoch permutations (official: the global RNG continues from block to block).
2. LLaMA-1 7B instead of LLaMA-2 7B (the benchmark's model); the official hyperparameters are unchanged.
3. The harness loads the model in fp16, so block-0 inputs are fp16 embeddings cast to fp32 (official: fp32 model). Weights are
   cast fp16 -> fp32 exactly; blocks are cast back to fp16 at the end, as the official main.py does (line 109).
4. Inputs/targets stay in host memory in fp32 (official: inputs on the GPU, targets on the CPU); same numbers. Rotary cos/sin are
   recomputed in fp32. Forward passes use sdpa; the official transformers version used its own default attention. The official
   blocks get position_ids only (prune.py 379, 403), so attention builds cos/sin in the dtype of its value states: bf16 in the
   autocast training passes under transformers 4.45.0 (pinned; not installed here, the same code is visible in 4.37.1), fp32 in
   the target and output passes. The port uses fp32 cos/sin in all passes (the dtype of the targets' pass); effect not measured.
5. torch.sort on the device (official: sort on cuda, threshold on cpu).
"""


def _project(w, s, n, m, a):
    metric = w.abs() * a if a is not None else w.abs()
    if m:
        idx = torch.topk(metric.reshape(w.shape[0], -1, m), n, dim=2, largest=False)[1]
        mask = torch.zeros(w.shape[0], w.shape[1] // m, m, dtype=torch.bool, device=w.device).scatter_(2, idx, True).reshape(w.shape)
    else:
        thr = torch.sort(metric.flatten())[0][int(w.numel() * s)]
        mask = metric <= thr
    return w.masked_fill(mask, 0)


def _first(o):
    return o[0] if isinstance(o, tuple) else o


def _train_block(layer, X, Y, kw, imp, dev, T):
    """480 SAFE steps on one block in place; returns the last batch loss."""
    s, n, m = T["sparsity"], T["prune_n"], T["prune_m"]
    lins = list(T["core"].find_linears(layer).items())
    admm = [l.weight for _, l in lins]
    a = [imp[k] if imp else None for k, _ in lins]
    ids = {id(p) for p in admm}
    params = admm + [p for p in layer.parameters() if id(p) not in ids]
    for p in params:
        p.requires_grad_(True)
    z = [_project(w.data, s, n, m, ai) for w, ai in zip(admm, a)]
    u = [torch.zeros_like(w) for w in admm]
    opt = torch.optim.Adam(params, lr=LR, betas=BETAS, eps=ADAM_EPS)
    N = X.shape[0]
    per_epoch = math.ceil(N / BATCH)
    total, warm = EPOCHS * per_epoch, WARMUP_EPOCHS * per_epoch
    gen = torch.Generator().manual_seed(SEED)
    cast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else contextlib.nullcontext

    def backward(x, y):
        with torch.enable_grad():
            with cast():
                loss = torch.nn.functional.mse_loss(_first(layer(x, **kw)), y)
            loss.backward()
        return loss.item()

    t, loss = 0, float("nan")
    for _ in range(EPOCHS):
        order = torch.randperm(N, generator=gen)
        for b in range(0, N, BATCH):
            ix = order[b:b + BATCH]
            x, y = X[ix].to(dev), Y[ix].to(dev)
            lr = LR * (t / max(1, warm) if t < warm else max(0.0, (total - t) / max(1, total - warm)))
            loss = backward(x, y)
            with torch.no_grad():
                gn = torch.norm(torch.stack([p.grad.norm(p=2) for p in params]), p=2)
                old = [p.data.clone() for p in params]
                for p in params:
                    p.add_(p.grad * (RHO / (gn + 1e-12)))
            opt.zero_grad(set_to_none=True)
            backward(x, y)
            with torch.no_grad():
                for w, zi, ui in zip(admm, z, u):
                    w.grad.add_(LMDA * (w.detach() - zi + ui))          # at the perturbed weights, as in the code
                for p, o in zip(params, old):
                    p.data = o
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            if (t + 1) % INTERVAL == 0:
                with torch.no_grad():
                    for i, w in enumerate(admm):
                        z[i] = _project(w.data + u[i], s, n, m, a[i])
                        u[i] = u[i] + w.data - z[i]
            t += 1
    with torch.no_grad():
        for w, ai in zip(admm, a):
            w.data = _project(w.data, s, n, m, ai)
    return loss


def prune_model(model, windows, T):
    core, log = T["core"], T["log"]
    inps, kw0 = core.capture_inputs(model, windows, T["device"], "cpu")
    X = inps.float()
    del inps
    out = torch.zeros_like(X)
    layers = model.model.layers
    for i, layer in enumerate(layers):
        dev = core.layer_device(layer)
        dtype = next(layer.parameters()).dtype
        req = [p.requires_grad for p in layer.parameters()]
        layer.float()
        S = X.shape[1]
        kw = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in kw0.items()}
        pos = torch.arange(S, device=dev)[None]
        kw["position_embeddings"] = model.model.rotary_emb(torch.zeros(1, S, 1, device=dev), pos)
        lins = core.find_linears(layer)
        sq, hs = {k: 0.0 for k in lins}, []
        if ACTIVATION:
            def hook(name):
                def f(_, inp, __):
                    sq[name] = sq[name] + inp[0].detach().reshape(-1, inp[0].shape[-1]).float().pow(2).sum(0)
                return f
            hs = [l.register_forward_hook(hook(k)) for k, l in lins.items()]
        with torch.no_grad():
            Y = torch.zeros_like(X)
            for j in range(X.shape[0]):
                Y[j] = _first(layer(X[j:j + 1].to(dev), **kw))[0].to("cpu")
        for h in hs:
            h.remove()
        imp = {k: torch.sqrt(v / X.shape[0]).reshape(1, -1) for k, v in sq.items()} if ACTIVATION else None
        loss = _train_block(layer, X, Y, kw, imp, dev, T)
        with torch.no_grad():
            for j in range(X.shape[0]):
                out[j] = _first(layer(X[j:j + 1].to(dev), **kw))[0].to("cpu")
        X, out = out, X
        layer.to(dtype)
        for p, r in zip(layer.parameters(), req):
            p.grad = None
            p.requires_grad_(r)
        del Y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"SAFE layer {i}: last batch MSE {loss:.3e}")
        if T.get("progress"):
            T["progress"](i + 1, len(layers))
    return {"steps_per_block": EPOCHS * math.ceil(len(windows) / BATCH)}
