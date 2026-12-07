"""ProxSparse: train all weights with the LM loss and a 2:4 proximal step, keep only the mask, apply it to the original weights.

Paper : Liu et al., "ProxSparse: Regularized Learning of Semi-Structured Sparsity Masks for Pretrained LLMs", ICML 2025, arXiv 2502.00258.
Code  : github.com/amazon-science/ProxSparse @ 4a558bc0674c (papers/ProxSparse/code; file:line below are relative to it).

Rule (paper eq. reg, Alg. 1; end-to-end/):
  objective  min_W L(W) + lambda1 Reg_2:4(W),   Reg_2:4(w) = |w1 w2 w3| + |w2 w3 w4| + |w3 w4 w1| + |w4 w1 w2|   per group of 4 inputs
             (prox_op.py:99-104; lambda2, the frozen-weight regulariser, is 0 for LLaMA-2-7B, paper Table config, config.project_lambda2 0)
  step       V = AdamW(W, grad L);  W <- prox_{lambda1 Reg}(V) after EVERY optimiser step on every {k,q,v,o,up,down,gate}_proj weight
             (patch_transformers_trainer.py:642-646, prox_op.py:158-162). As in the code, lambda1 is NOT multiplied by the learning rate.
  prox       per group, on the sorted absolute values z (prox_op.py:109-136, paper Alg. EnumALM): the candidate of least
             0.5 ||w - z||^2 + lambda Reg(w) among  (a) the 2 largest z;  (b) alternating minimisation over the 3 largest
             (w_i <- max(z_i - lambda w_j w_k, 0));  (c) the same over all 4; at most 100 sweeps, stop when sum |w - w_prev| < 1e-8.
  optimiser  HF Trainer "adamw_torch" (main.py:104-126): lr 1e-4 (script/learn_mask_llama2_7b_prox.sh), betas (0.9, 0.999), eps 1e-8, weight
             decay 0, grad clip 1.0, linear schedule with warm-up ratio 0.1, 1 epoch, batch 1, 400 samples -> 400 steps. Pure bf16 parameters
             and optimiser states (main.py:75-79, no autocast). ALL parameters are trained (also embeddings, norms, lm_head).
  lambda1    0.25 for LLaMA-2-7B (script and paper Table config).
  result     the 2 largest |learned W| of every group (mask_op.py:25-32) of the FINAL checkpoint (the script names checkpoint-400), times the
             ORIGINAL weights (eval/eval_mask_ppl.py:321-346).
"""
import math
import time

import torch

NAME = "proxsparse"
PATTERN = "2:4"
KIND = "sparse"
VRAM = "64G"                                                # estimate (about 58 GB), not measured on a GPU
TIMEOUT = "10h"                                             # estimated run 1-5 h on an uncontended card, not measured

LAMBDA1, LR, BETA1, BETA2, EPS, CLIP, WARMUP = 0.25, 1e-4, 0.9, 0.999, 1e-8, 1.0, 0.1
STEPS, CTX, PROX_ITERS, PROX_TOL = 400, 512, 100, 1e-8
TEST_STEPS = 24            # only with the CPU / smoke test model

DEVIATIONS = """
1. Data: official = 400 C4-train documents, each truncated at 4096 tokens (mostly shorter; batch 1, no packing), BOS first, one pass.
   Here the first 400 non-overlapping 512-token chunks (4 per window) of the harness's 128 C4-train windows, one pass, no BOS: 2.0e5 tokens,
   steps and passes as officially. 512 is our choice (roughly a typical C4 document, not measured here); it was not tuned. The chunks of
   one window are not independent documents, so the data diversity is lower (128 windows instead of 400 documents). The harness draws each
   window at a random offset inside a C4-train document longer than 2048 tokens (forced by PORTING rule 3), so the port sees only long
   documents, mostly mid-document; officially documents of any length are read from their start.
2. lambda1 and lr are the LLaMA-2-7B values; the paper does not cover LLaMA-1 and sets lambda1 per model between 0.2 and 25. A wrong
   lambda1 leaves the model dense or commits the mask early (paper Sec. "lambda1 study"), so this is the main risk.
3. Optimiser: torch AdamW without foreach/fused (same update, less memory), in bf16 as officially. The rounding of the bf16 weight update
   is part of the released method (lr 1e-4 against a bf16 spacing of about 6e-5 at |w| = 0.01), so rule "fp32 optimisers" is not applied.
4. Gradient checkpointing (official: 8 GPUs, none); SDPA attention; seed 42 -> chunk order from a fixed generator.
5. Starting point: the harness's fp16 weights rounded to bf16 (official: the checkpoint loaded in bf16). The mask is applied to the fp16 weights.
6. Official Trainer evaluates on 32 held-out C4 documents every 10 % of the run but the script uses the last checkpoint anyway; skipped.
7. prox_op: scatter instead of fancy indexing; tensors are freed earlier. Same arithmetic.
8. Library versions: the harness environment (torch 2.14.1, transformers 5.2.0); requirement.txt pins torch 2.1.2, transformers 4.44.2,
   trl 0.11.1, accelerate 0.34.2. The HF Trainer / SFTTrainer loop is written out here instead of imported; no algorithmic effect is known.
"""


def alternate(z, lam, n):
    """solve_prox_sorted_alternating(_top3): coordinates n-1..0 in turn; n = 3 or 4."""
    w = torch.zeros_like(z)
    for _ in range(PROX_ITERS):
        prev = w.clone()
        for i in reversed(range(n)):
            o = [w[:, j] for j in range(n) if j != i]
            inter = o[0] * o[1] if n == 3 else o[0] * o[1] + o[1] * o[2] + o[2] * o[0]
            w[:, i] = torch.clamp(z[:, i] - lam * inter, min=0)
        if torch.sum(torch.abs(w - prev)) < PROX_TOL:
            break
    return w


def objective(w, z, lam):
    a, b, c, d = w.unbind(1)
    return 0.5 * torch.norm(w - z, p=2, dim=1) ** 2 + lam * ((a * b * c).abs() + (b * c * d).abs() + (c * d * a).abs() + (d * a * b).abs())


def prox_op(W, lam):
    shape = W.shape
    W = W.reshape(-1, 4)
    sign = torch.sign(W)
    z, idx = torch.sort(W.abs(), descending=True, dim=1)
    best = z.clone()
    best[:, 2:] = 0
    obj = objective(best, z, lam)
    for n in (3, 4):                                # strict "<" reproduces torch.min's choice of the earlier candidate on ties
        w = alternate(z, lam, n)
        o = objective(w, z, lam)
        better = o < obj
        best = torch.where(better.unsqueeze(1), w, best)
        obj = torch.where(better, o, obj)
    return (torch.zeros_like(z).scatter_(1, idx, best) * sign).view(shape)


def prune_model(model, windows, T):
    if (T["prune_n"], T["prune_m"]) != (2, 4):
        raise ValueError("ProxSparse is a 2:4 method")
    cuda = str(T["device"]).startswith("cuda")
    log, t0 = T["log"], time.time()
    dtype = torch.bfloat16 if cuda else model.dtype
    lins = [lin for layer in model.model.layers for lin in T["core"].find_linears(layer).values()]
    ids = torch.cat(windows, 0)
    ctx = min(CTX, ids.shape[1])                                     # 4 chunks per 2048-token window; 1 on the test model
    chunks = ids[:, :ids.shape[1] // ctx * ctx].reshape(-1, ctx)
    chunks = chunks[torch.randperm(chunks.shape[0], generator=torch.Generator().manual_seed(42))]
    steps = TEST_STEPS if T["fake"] else min(STEPS, chunks.shape[0])
    orig = [(p, p.data.cpu().clone(), p.requires_grad) for p in model.parameters()]
    losses, masks = [], []
    try:
        for p, _, _ in orig:
            p.data = p.data.to(dtype)                # parameters only: the rotary buffers stay fp32
            p.requires_grad_(True)
        opt = torch.optim.AdamW([p for p, _, _ in orig], lr=LR, betas=(BETA1, BETA2), eps=EPS, weight_decay=0.0, foreach=False)
        warm = math.ceil(steps * WARMUP)             # HF get_linear_schedule_with_warmup: the very first step has lr 0
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with torch.enable_grad():
            for k in range(steps):
                for gr in opt.param_groups:
                    gr["lr"] = LR * (k / max(1, warm) if k < warm else max(0.0, (steps - k) / max(1, steps - warm)))
                x = chunks[k % chunks.shape[0]].unsqueeze(0).to(T["device"])
                loss = model(x, labels=x, use_cache=False).loss
                loss.backward()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"ProxSparse: non-finite loss at step {k}")
                torch.nn.utils.clip_grad_norm_([p for p, _, _ in orig], CLIP, foreach=False)
                opt.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for lin in lins:
                        lin.weight.data.copy_(prox_op(lin.weight.data, LAMBDA1))
                losses.append(loss.item())
                if k % 20 == 0 or k == steps - 1:
                    W = lins[len(lins) // 2].weight.data.view(-1, 4)
                    log(f"ProxSparse step {k} loss {losses[-1]:.4f} groups with >=2 zeros (middle linear) "
                        f"{((W == 0).sum(1) >= 2).float().mean():.3f} {time.time() - t0:.0f}s")
                if T["progress"]:
                    T["progress"](k + 1, steps)
        with torch.no_grad():
            done = tot = 0
            for lin in lins:
                A = lin.weight.data.abs().view(-1, 4)
                done += ((A == 0).sum(1) >= 2).sum().item()
                tot += A.shape[0]
                masks.append(torch.zeros_like(A, dtype=torch.bool).scatter_(1, torch.topk(A, 2, dim=1)[1], True).view_as(lin.weight).cpu())
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
        opt = None
        for p, w, rg in orig:
            p.data = w.to(p.device)
            p.requires_grad_(rg)
            p.grad = None
    with torch.no_grad():
        for lin, mask in zip(lins, masks):
            lin.weight.data *= mask.to(lin.weight.device).to(lin.weight.dtype)
    return {"train_steps": steps, "train_loss_first": losses[0], "train_loss_last": sum(losses[-20:]) / len(losses[-20:]),
            "learned_24_fraction": done / tot}      # fraction of groups already 2:4 before the projection
