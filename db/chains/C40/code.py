"""AST (Adaptive Sparse Trainer), AST-Naive: 2:4 sparse training with annealed SR-STE decay and knowledge distillation.

Paper : Huang, Hu, Jian, Zhu, Chen, "Pruning Large Language Models with Semi-Structural Adaptive Sparse Training", AAAI 2025,
        arXiv 2407.20584
Code  : github.com/thu-ml/Adaptive-Sparse-Trainer @ 28bd2772548d -> papers/AST/code; the LLaMA path is LLaMA-2-7B/:
        train.py, llmshearing/sparse/sparse_modeling.py, llmshearing/models/composer_llama.py, configs/llama2/7b.yaml,
        single_node_slurm.sh (the values in the .sh override the yaml).

NOT A REPRODUCTION: the official LLaMA run trains 15,000 batches x 128 sequences x 4,096 tokens (about 7.5B tokens of seven
RedPajama domains, 8 GPUs). Here: 1,000 batches x 8 sequences over 120 fixed C4 windows (0.25M distinct tokens, 67 passes).
The update rule is the paper's; the data are about 30,000 times fewer, so the result says little about the paper's claim.

Exact rule, sparse linears = every nn.Linear of the decoder blocks (not lm_head: sparse_utils.py get_linear_list):
  forward   y = F.linear(x, W * m): dense W is kept, the mask acts in the forward only (STE, sparse_modeling.py 10-23, 103-112)
  backward  STE: dL/dW = dL/d(W*m) for ALL entries (22-23)
  mask m    the 2 largest |W| of every 4 consecutive inputs of a row; set at the start and recomputed every 10 batches
            (87-97; 7b.yaml training.calculate_mask_every_batch; magnitude metric, train.py:235)
  loss      CE(student) + 0.5 * KL(teacher || student) with T = 2: T^2/num_tokens * sum KL of softened logits
            (composer_llama.py 963-991; kl_weight 0.5, kl_temp 2.0 in 7b.yaml = the paper's alpha = 1/3); teacher = dense model
  decay     after gradient clipping (norm 1.0), grad(W) += lambda_t * (1 - m) * W, lambda_t = min(t * 2e-8, 6e-5): linear up to
            batch 3,000 of 15,000 (train.py 320-353; Eq. eq2-eq3). The gradient then goes through the optimiser (the appendix of
            the paper decouples the decay from Adam's moments; the released code adds it to the gradient -> the code is followed).
  optimiser DecoupledAdamW lr 2e-5, betas (0.9, 0.95), eps 1e-8, weight decay 0, on all parameters (embeddings, norms, lm_head
            included); cosine with warm-up: 500 of 15,000 batches linear from 0, then cosine to 0.1 * lr (7b.yaml scheduler).
  result    W * m with the last training mask (eval forward uses the stored mask).
AST-Boosted (SLoRB, +12.5 % parameters, 7b.yaml LoRB.enable) is not used: the benchmark is strict 2:4 = the paper's AST-Naive.
Paper: LLaMA-2-7B 2:4, WikiText-2 5.82 (AST-Naive; Wanda 11.02, dense 5.12). No LLaMA-1 value.
"""
import contextlib
import math

import torch

NAME = "ast"
PATTERN = "2:4"
VRAM = "66G"
TIMEOUT = "10h"
STEPS, BATCH = 1000, 8                       # official 15,000 batches of 128 sequences (DEVIATIONS 1)
MASK_EVERY, LR, BETAS, EPS, CLIP = 10, 2e-5, (0.9, 0.95), 1e-8, 1.0
KL_WEIGHT, KL_TEMP, DECAY_MAX = 0.5, 2.0, 6e-5
WARMUP_FRAC, DECAY_FRAC, ALPHA_F = 500 / 15000, 3000 / 15000, 0.1        # official step counts as fractions of the run
HOLDOUT_FRAC, EVAL_EVERY, SEED = 1 / 16, 50, 0

DEVIATIONS = """
1. DATA AND BUDGET (not a reproduction): see the docstring. 1,000 x 8 windows of 2,048 tokens is what fits about 4-5 H100-hours.
   Warm-up and decay-ramp lengths keep the official fractions of the run (1/30 and 1/5); the decay ends at the official 6e-5.
   Learning rate, betas, clipping, KL weight and mask period keep the official values. Decay * lr acts over 15x fewer
   steps, so the masked weights shrink far less than in the paper.
2. CHECKPOINT CHOICE: the repository's main.py (GPT-2/OPT, 349-368) keeps the checkpoint with the best WikiText perplexity. WikiText
   is forbidden here; instead 8 of the 128 C4-train windows are held out, the sparse model is scored on them every 50
   steps, and the best one is returned. The training set is the other 120 windows. (The LLaMA script has no such selection.)
3. Mask recomputed every 10 batches before the forward of that batch. In the official code the counter sits in forward() (last
   micro-batch of batch 10) and activation checkpointing re-runs forward, so the real period there may be shorter: the counter
   limit is 10 x 4 accumulations = 40 forwards (train.py 208-209; 128 sequences / 8 GPUs / micro-batch 4), and if the re-run
   also counts (8 forwards per batch) the mask changes every 5 batches. Inferred from the code, not run; the port uses 10.
4. Teacher logits are computed once from the dense fp16 model and kept in host memory in fp16 (official: a second copy of the model
   under bf16 autocast). Same teacher, no second 13.5 GB model on the GPU.
5. Adam's moments live in pinned host memory; weights and gradients are fp32 on the GPU; micro-batch 1 with gradient
   checkpointing; forward under bf16 autocast (official: amp_bf16, FSDP on 8 GPUs). Masks are bit-packed.
6. LLaMA-1 7B instead of LLaMA-2 7B; sequences of 2,048 instead of 4,096 tokens; weights return to fp16 at the end.
7. NO SLoRB: the only released LLaMA run is AST-Boosted (7b.yaml LoRB.enable true, k 16, +12.5 % parameters). The port is AST-Naive
   (the paper's strict 2:4 variant; same code with LoRB.enable false), because the benchmark is strict 2:4.
8. NO DYNAMIC DOMAIN LOADING: single_node_slurm.sh sets dynamic=True, update_type=doremi (seven domains, proportions re-weighted at
   every evaluation, 100 batches; dynamic_loading_callback.py). Only C4 windows are available, so they are shuffled uniformly.
9. Paper versus code, decay ramp: the appendix gives T0 = T1 / 4; train.py 323-326 hard-codes 3,000 batches of 15,000 (1/5) and
   ignores the yaml decay value (both 6e-5). The code is followed.
"""

_BITS = (1, 2, 4, 8, 16, 32, 64, 128)


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, mask):
        return w * mask

    @staticmethod
    def backward(ctx, g):
        return g, None


def _mask(w, n, m):
    idx = torch.topk(w.abs().reshape(w.shape[0], -1, m), m - n, dim=2)[1]
    return torch.zeros(w.shape[0], w.shape[1] // m, m, dtype=torch.bool, device=w.device).scatter_(2, idx, True).reshape(w.shape)


def _pack(b):
    return (b.reshape(-1, 8) * torch.tensor(_BITS, device=b.device)).sum(1).to(torch.uint8)


def _unpack(p, shape):
    return ((p[:, None] & torch.tensor(_BITS, dtype=torch.uint8, device=p.device)) != 0).reshape(shape)


def _lr(t):
    w = max(1, round(WARMUP_FRAC * STEPS))
    if t < w:
        return LR * t / w
    frac = (t - w) / max(1, STEPS - w)
    return LR * (ALPHA_F + (1 - ALPHA_F) * 0.5 * (1 + math.cos(math.pi * frac)))


def prune_model(model, windows, T):
    core, log = T["core"], T["log"]
    n, m = T["prune_n"] or 2, T["prune_m"] or 4
    dev = model.get_input_embeddings().weight.device
    cuda = dev.type == "cuda"
    ids = torch.cat([w.reshape(1, -1) for w in windows])
    nh = max(1, round(len(ids) * HOLDOUT_FRAC))
    hold, train = list(range(len(ids) - nh, len(ids))), list(range(len(ids) - nh))
    model.config.use_cache = False
    with torch.no_grad():                                                           # teacher = the dense model
        teacher = [model(input_ids=ids[j:j + 1].to(dev), use_cache=False).logits[0].cpu() for j in train]
    dtypes = [p.dtype for p in model.parameters()]
    for p in model.parameters():
        p.data = p.data.float()
        p.requires_grad_(True)
    params = list(model.parameters())
    lins = [l for layer in model.model.layers for l in core.find_linears(layer).values()]
    packed = {}

    def refresh():
        for l in lins:
            packed[l] = _pack(_mask(l.weight.data, n, m))
    refresh()
    for l in lins:
        l.forward = (lambda l: lambda x: torch.nn.functional.linear(x, _STE.apply(l.weight, _unpack(packed[l], l.weight.shape)), l.bias))(l)
    owner = {id(l.weight): l for l in lins}
    cast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)) if cuda else contextlib.nullcontext
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    state = [[torch.zeros(p.shape, pin_memory=cuda) for _ in range(2)] for p in params]

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = 0.0
        for j in hold:
            x = ids[j:j + 1].to(dev)
            with cast():
                tot += model(input_ids=x, labels=x, use_cache=False).loss.item()
        model.train()
        return tot / len(hold)

    @torch.no_grad()
    def snapshot():
        keep = []
        for p, d in zip(params, dtypes):
            w = p.data if id(p) not in owner else p.data * _unpack(packed[owner[id(p)]], p.shape)
            keep.append(w.to(d).cpu())
        return keep

    @torch.no_grad()
    def step(t):
        gn = torch.norm(torch.stack([p.grad.norm(2) for p in params]), 2).item()
        clip, lr = min(1.0, CLIP / (gn + 1e-6)), _lr(t - 1)
        lam = DECAY_MAX * min(1.0, (t - 1) / max(1.0, DECAY_FRAC * STEPS))
        b1, b2 = BETAS
        for p, (ms, vs) in zip(params, state):
            g = p.grad.mul_(clip)
            if id(p) in owner:
                g.add_(p.data * ~_unpack(packed[owner[id(p)]], p.shape), alpha=lam)
            mo = ms.to(p.device, non_blocking=True, copy=True).mul_(b1).add_(g, alpha=1 - b1)
            v = vs.to(p.device, non_blocking=True, copy=True).mul_(b2).addcmul_(g, g, value=1 - b2)
            p.grad = None
            p.data.addcdiv_(mo, v.sqrt().div_((1 - b2 ** t) ** 0.5).add_(EPS), value=-lr / (1 - b1 ** t))
            ms.copy_(mo, non_blocking=True)
            vs.copy_(v, non_blocking=True)
        if cuda:
            torch.cuda.synchronize()

    gen, order, best, best_w, best_t, curve = torch.Generator().manual_seed(SEED), [], float("inf"), None, 0, []
    for t in range(1, STEPS + 1):
        if t % MASK_EVERY == 0:
            with torch.no_grad():
                refresh()
        ce_tot = kl_tot = 0.0
        for _ in range(BATCH):
            if not order:
                order = torch.randperm(len(train), generator=gen).tolist()
            j = order.pop()
            x = ids[train[j]][None].to(dev)
            with torch.enable_grad():
                with cast():
                    logits = model(input_ids=x, use_cache=False).logits.float()
                ce = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:])
                tl = teacher[j].to(dev, non_blocking=True).float()
                kl = torch.nn.functional.kl_div(torch.log_softmax(logits[0] / KL_TEMP, -1), torch.log_softmax(tl / KL_TEMP, -1),
                                                log_target=True, reduction="sum") * KL_TEMP ** 2 / x.numel()
                ((ce + KL_WEIGHT * kl) / BATCH).backward()
            ce_tot += ce.item() / BATCH
            kl_tot += kl.item() / BATCH
            del logits, tl, ce, kl
        step(t)
        if t % EVAL_EVERY == 0 or t == STEPS:
            h = evaluate()
            curve.append(round(h, 4))
            if h < best:
                best, best_t, best_w = h, t, snapshot()
            log(f"AST step {t}: train CE {ce_tot:.4f} KL {kl_tot:.4f}, held-out C4-train loss {h:.4f} (best {best:.4f} @ {best_t})")
        if T.get("progress"):
            T["progress"](t, STEPS)
    for l in lins:
        del l.forward
    model.gradient_checkpointing_disable()
    model.eval()
    for p, w in zip(params, best_w):
        p.grad = None
        p.data = w.to(p.device)
    del state, teacher
    if cuda:
        torch.cuda.empty_cache()
    return {"steps": STEPS, "best_step": best_t, "best_holdout_loss": best, "holdout_curve": curve}
