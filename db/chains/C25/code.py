"""ELSA: surrogate-free ADMM pruning. All weights are trained with the language-model loss under an ADMM sparsity split.

Paper : Lee, Jang, Lee, Alistarh, Lee, "The Unseen Frontier: Pushing the Limits of LLM Sparsity with Surrogate-Free ADMM",
        ICLR 2026, arXiv 2510.01650
Code  : github.com/log-postech/elsa @ 03322d677f5e -> papers/ELSA/code
        main.py -> lib/prune.py globalprune_admm -> lib/trainer.py ADMMTrainer -> lib/optimizers.py ADMMOptimizer

Data: the official sampler (lib/data.py: 32,768 random 2048-token crops of C4-train shard 0, seed 0), one pass, no window repeated
by epoch. The earlier port cycled over 128 windows and memorised them (last loss 0.0004, WikiText-2 75.4).

Exact rule (lib/optimizers.py unless noted). min_x f(x) + I_S(z) s.t. x = z, f = next-token loss on C4 windows (Eq. admm_split):
  start    z = P(w), u = 0 for the weight of every nn.Linear except lm_head (trainer.py 330-365; init projection uses |w|,
           importance None, 183-186). All other parameters (embeddings, norms, lm_head) are trained too, without a penalty.
  one step (405): g = accumulated mean gradient under bf16 autocast, fp32 weights; global norm clipped to 1.0 over all
           parameters (HF TrainingArguments default max_grad_norm, trainer.py 1300); then, AFTER clipping,
             g += lambda / num_processes * (w - z + u)   (linears only, _proximal_update 206-247; the division is in 212-219 and
                                         240-241, after a gradient that FSDP has already averaged)
             w <- Adam(w, g)             (torch Adam, eps 1e-8, no weight decay); lr decays linearly to 0 (HF "linear", no warm-up)
  dual     when step_index % K == 0 with step_index = 0, 1, 2, ... (257, 404: so also right after the first step):
             z = P(w + u);  u = u + w - z                                                        (308-313)
  P        per matrix ("layer" group): metric = v * x^2 with v = Adam's exp_avg_sq ("momentum" mode, Eq. projection_step: the
           empirical-Fisher diagonal), or |x| in "identity" mode; zero every metric <= the int(numel*s)-th smallest
           (utils.py 100-108); N:M = the n smallest of every m consecutive inputs of a row (83-98).
  final    w = P(w) with the same metric (407-432).

Hyperparameters: the paper's tables for LLaMA-2-7B at 50 % (lr 5e-5, lambda 1e-3 constant, K 32, betas (0.9, 0.999), 1,024 steps x 32
windows, "momentum" projection); applied lambda 1e-3 / 4 for the paper's 4 processes. The repository's own
README command for this setting (lr 2e-4, lambda 0.01, betas (0.9, 0.95), identity projection, 4,096 steps x 8 windows) is the second run,
algorithms_v2/ELSA; the tables are used here because the objective-aware projection is the paper's method and the README command leaves it off.
"""
import os
import contextlib

import numpy as np
import torch

NAME = "elsa"
VRAM = "66G"
TIMEOUT = "24h"         # no checkpoint, a timeout loses the run
STEPS = 1024            # App. Table bs_steps_rules
BATCH = 32
MICRO_TOKENS = 2048     # tokens per forward pass with gradient checkpointing: one 2048-token window
WORLD = 4               # the paper's GPUs for 7B models; the official code divides lambda by it (optimizers.py 212-219, 240-241)
LR, LMDA, INTERVAL = 5e-5, 1e-3 / WORLD, 32
BETAS, EPS, CLIP, PROJECTION, SEED = (0.9, 0.999), 1e-8, 1.0, "momentum", 0

DEVIATIONS = """
1. DATA: as official (c4_data/prepare_c4.py replays lib/data.py with seed 0), except the fast tokenizer instead of the slow one.
2. Hyperparameters from the paper's tables, not the README command; lambda / 4 imitates the 4-process run; the released "momentum" branch
   fails for fp32 Adam (utils.py 72-78 sets z_metric only inside the Adam4bit case), the intended metric v * weight^2 is used.
3. Adam's m, v and the ADMM u, z - u live in pinned host memory in fp32 and visit the GPU one parameter at a time (official: on the GPUs).
4. Micro-batch 1 (2048 tokens) with gradient checkpointing (official 2 windows per device): same mean gradient over the batch.
5. fp16 checkpoint cast to fp32 for training and back to fp16 at the end (the official main.py also evaluates in fp16).
6. LLaMA-1 7B instead of LLaMA-2 7B.
7. Sample order: the Trainer's own shuffle (seed 42) is replaced by a fixed random order (seed 0).
"""


def c4_windows(name, windows, T):
    """C4-train token windows prepared by c4_data/prepare_c4.py (environment WCT_C4_DIR); the test model uses the calibration windows."""
    if T["fake"]:
        return torch.cat([w.reshape(1, -1) for w in windows])
    return torch.from_numpy(np.load(os.path.join(os.environ["WCT_C4_DIR"], name)).astype(np.int64))


def _project(x, v, s, n, m):
    metric = x.abs() if v is None else v * x.square()
    if m:
        idx = torch.topk(metric.reshape(x.shape[0], -1, m), n, dim=2, largest=False)[1]
        mask = torch.zeros(x.shape[0], x.shape[1] // m, m, dtype=torch.bool, device=x.device).scatter_(2, idx, True).reshape(x.shape)
        return x.masked_fill(mask, 0)
    k = int(x.numel() * s)
    if k == 0:
        return x.clone()
    kth = torch.sort(metric.flatten(), stable=True)[0][k - 1]
    return x.masked_fill(metric <= kth, 0)


class _ADMM:
    """Adam + ADMM with the state in host memory (pinned when the parameter is on the GPU)."""

    def __init__(self, params, admm_ids, T):
        self.params, self.T, self.t = params, T, 0
        self.admm = [id(p) in admm_ids for p in params]
        self.st = []
        for p, a in zip(params, self.admm):
            new = lambda: torch.zeros(p.shape, dtype=torch.float32, pin_memory=p.device.type == "cuda")
            st = {"m": new(), "v": new()}
            if a:
                st["u"] = new()
                st["d"] = new()                                         # d = z - u
                st["d"].copy_(self.P(p.data, None))
            self.st.append(st)

    def P(self, x, v):
        return _project(x, v, self.T["sparsity"], self.T["prune_n"], self.T["prune_m"])

    @torch.no_grad()
    def step(self, lr):
        b1, b2 = BETAS
        gn = torch.norm(torch.stack([p.grad.norm(2) for p in self.params if p.grad is not None]), 2)
        clip = min(1.0, CLIP / (gn.item() + 1e-6))
        idx, self.t = self.t, self.t + 1
        for p, a, st in zip(self.params, self.admm, self.st):
            if p.grad is None:
                continue
            g, dev = p.grad.mul_(clip), p.device
            get = lambda k: st[k].to(dev, non_blocking=True, copy=True)
            put = lambda k, x: st[k].copy_(x, non_blocking=True)
            if a:
                g.add_(p.data - get("d"), alpha=LMDA)                   # lambda / num_processes * (w - z + u), not clipped
            m = get("m").mul_(b1).add_(g, alpha=1 - b1)
            v = get("v").mul_(b2).addcmul_(g, g, value=1 - b2)
            p.grad = None
            den = v.sqrt().div_((1 - b2 ** self.t) ** 0.5).add_(EPS)
            p.data.addcdiv_(m, den, value=-lr / (1 - b1 ** self.t))
            put("m", m)
            put("v", v)
            if a and idx % INTERVAL == 0:
                u = get("u")
                z = self.P(p.data + u, v if PROJECTION == "momentum" else None)
                u = u + (p.data - z)
                put("u", u)
                put("d", z - u)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return gn.item()

    @torch.no_grad()
    def finish(self):
        for p, a, st in zip(self.params, self.admm, self.st):
            if a:
                v = st["v"].to(p.device) if PROJECTION == "momentum" else None
                p.data.copy_(self.P(p.data, v))


def prune_model(model, windows, T):
    core, log = T["core"], T["log"]
    dtypes = [p.dtype for p in model.parameters()]
    admm_ids = {id(l.weight) for layer in model.model.layers for l in core.find_linears(layer).values()}
    for p in model.parameters():
        p.data = p.data.float()
        p.requires_grad_(True)
    params = list(model.parameters())
    cuda = params[0].device.type == "cuda"
    cast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)) if cuda else contextlib.nullcontext
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = _ADMM(params, admm_ids, T)
    ids = c4_windows("llama-7b_elsa_windows.npy", windows, T)
    micro = min(BATCH, max(1, MICRO_TOKENS // ids.shape[1]))
    gen, order, dev, losses = torch.Generator().manual_seed(SEED), [], model.get_input_embeddings().weight.device, []
    for t in range(STEPS):
        tot = 0.0
        while len(order) < BATCH:
            order += torch.randperm(len(ids), generator=gen).tolist()
        batch, order = order[:BATCH], order[BATCH:]
        for i in range(0, BATCH, micro):
            x = ids[batch[i:i + micro]].to(dev)
            with torch.enable_grad():
                with cast():
                    loss = model(input_ids=x, labels=x, use_cache=False).loss * len(x) / BATCH
                loss.backward()
            tot += loss.item()
        gn = opt.step(LR * (STEPS - t) / STEPS)
        losses.append(tot)
        if t % 32 == 0 or t == STEPS - 1:
            log(f"ELSA step {t}: loss {tot:.4f}, grad norm {gn:.3f}")
        if T.get("progress"):
            T["progress"](t + 1, STEPS)
    opt.finish()
    model.gradient_checkpointing_disable()
    model.eval()
    for p, d in zip(model.parameters(), dtypes):
        p.grad = None
        p.data = p.data.to(d)
    if cuda:
        torch.cuda.empty_cache()
    return {"train_windows": len(ids), "steps": STEPS, "batch_windows": BATCH, "first_loss": losses[0], "last_loss": sum(losses[-20:]) / len(losses[-20:])}
