"""PermLLM (Wanda metric): learn block-wise input-channel permutations so that a 2:4 mask in the PERMUTED order keeps better weights.

Paper : Zou et al., "PermLLM: Learnable Channel Permutation for N:M Sparse Large Language Models", NeurIPS 2025, arXiv 2510.10136.
Code  : github.com/lanchengzou/PermLLM @ b321b35f949c (papers/PermLLM/code; file:line below are relative to it).
        ls = lib/learnable_sparsity.py, lu = lib/layer_utils.py, pr = lib/prune.py

Rule (weights frozen; per decoder layer 4 permutations: q/k/v share one, o, gate/up share one, down; lu:128-160, 234-262):
  metric    S = |W| * sqrt(scaler_row), Wanda statistic of the DENSE model on the calibration set (pr:335-378, lu:87-92)
  soft P    parameters A (blocks of 64 x 64 on the diagonal) ~ U(-1/8, 1/8), scale s = 8;  B = clamp(A s, -1, 1) (value only, straight-
            through; ls:46-56, 108-110);  Sinkhorn: P~ = softmax(B / tau, rows), then 5 x (row normalisation, column normalisation) (ls:15-29)
            tau linear from 1 to 0.1 over the 50 epochs (ls:106-107, main.py:49-50; updated once per epoch)
  hard P    Hungarian on -P~ per block; P = (hard - P~).detach() + P~ (ls:116-160)
  mask      keep the 2 largest of each group of 4 columns of S P, mapped back with P^T; straight-through gradient of
            softmax(S P per group) P^T (lu:93-118);  W~ = W * mask  (x stays in the original order)
  loss      all layers end to end from the embeddings: mean over tokens of 1 - cos(output of the last decoder layer (before the final
            norm), same output of the dense model)  (pr:404-425, recon_list = [last layer])
  optimiser AdamW on A and s, lr 1e-3 (README; paper App. A: 1e-3 for Wanda), weight decay 0.1, CosineAnnealingLR over all steps,
            batch 16, 50 epochs of 128 samples of 1024 tokens (seqlen // 2, pr:297) -> 400 steps (main.py:44-55, pr:404-408)
  result    the hard permutation of the last training forward of the last epoch. (pr:412, 436-440: best_loss is re-initialised inside
            the epoch loop, so the "best" index is always the latest; kept as is.)  W[mask == 0] = 0.
Deployment: 2:4 only after permuting the input channels, so the mask is NOT 2:4 on consecutive original columns (as algorithms/E-Sparse):
KIND "permuted 2:4"; the 2:4 pattern in the permuted order is asserted here for every matrix and the permutations are kept in PERMS.
"""
import math
import time

import torch
import torch.nn.functional as F

NAME = "permllm"
PATTERN = "2:4"
KIND = "permuted 2:4"
VRAM = "45G"
TIMEOUT = "8h"

BLOCK, EPOCHS, BATCH, SEQ_DIV, LR, WD, TAU, SINKHORN = 64, 50, 16, 2, 1e-3, 0.1, (1.0, 0.1), 5
TEST_EPOCHS = 4            # only with the CPU / smoke test model
PERMS = {}                 # (layer, slot name) -> CPU int64 theta: permuted column j is original column theta[j]

DEVIATIONS = """
1. Calibration: the first 1024 tokens of each of the harness's 128 C4-train windows (official: its own 128 random 1024-token C4-train
   crops, seed 0). The harness draws from documents longer than 2048 tokens, the official loader from documents longer than 1024
   (lib/data.py:122). Same number of samples, tokens and epochs: the official training budget is kept.
2. One GPU with per-layer gradient checkpointing (official: 4 A100, 2.5 h for 7B); same gradients. Micro-batching is not used.
3. Forward in bf16 as officially (main.py:22-28), but permutation parameters, Sinkhorn, metric and mask arithmetic in fp32 (official bf16:
   there (hard - P~) + P~ is only approximately 0/1, and an update of the scale s = 8 by lr 1e-3 rounds to nothing, i.e. s stays 8, while here it
   moves slightly; likewise in bf16 the 0.1 weight decay, 1e-4 relative per step, always rounds away, and so do AdamW steps on the larger
   entries of A late in the cosine schedule, while in fp32 both act). The cosine loss is computed in fp32 from the bf16 outputs and targets
   (official: in bf16, pr:417). The final weights are the harness's fp16 weights times the mask.
4. Hungarian: exact batched shortest-augmenting-path solver in torch (hungarian below, checked against scipy's
   linear_sum_assignment) instead of scipy, which the repository rules exclude. Solved once per step and reused in the
   checkpoint recomputation. Optimal assignments can differ only where they tie.
5. Block-diagonal products are done block by block instead of with a dense D x D matrix. SDPA attention instead of eager.
6. The Wanda-metric variant is used (README usage; LLaMA-7B 9.41); PermLLM_RIA (9.95) is not.
7. Matrices whose input size is not a multiple of 64 are not supported (the official class fails there as well).
"""


def hungarian(cost):
    """(B, n, n) cost -> (B, n) column of every row, minimum-cost perfect matching (batched Kuhn-Munkres, potentials)."""
    B, n, _ = cost.shape
    dev, inf = cost.device, float("inf")
    c = cost.double()
    u, v = torch.zeros(B, n + 1, dtype=c.dtype, device=dev), torch.zeros(B, n + 1, dtype=c.dtype, device=dev)
    p = torch.zeros(B, n + 1, dtype=torch.long, device=dev)                      # row (1-based) matched to column j
    way = torch.zeros(B, n + 1, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    for i in range(1, n + 1):
        p[:, 0] = i
        j0 = torch.zeros(B, dtype=torch.long, device=dev)
        minv = torch.full((B, n + 1), inf, dtype=c.dtype, device=dev)
        used = torch.zeros(B, n + 1, dtype=torch.bool, device=dev)
        act = torch.ones(B, dtype=torch.bool, device=dev)
        for _ in range(i):                                                        # at most i columns are scanned for row i
            used[ar, j0] |= act
            i0 = p[ar, j0]
            cur = c[ar, (i0 - 1).clamp(min=0)] - u[ar, i0].unsqueeze(1) - v[:, 1:]
            upd = (cur < minv[:, 1:]) & ~used[:, 1:] & act.unsqueeze(1)
            minv[:, 1:] = torch.where(upd, cur, minv[:, 1:])
            way[:, 1:] = torch.where(upd, j0.unsqueeze(1).expand(-1, n), way[:, 1:])
            delta, j1 = minv[:, 1:].masked_fill(used[:, 1:], inf).min(1)
            delta = torch.where(act, delta, torch.zeros_like(delta)).unsqueeze(1)
            d = delta * (used & act.unsqueeze(1))
            u.scatter_add_(1, p, d)
            v -= d
            minv = torch.where(used | ~act.unsqueeze(1), minv, minv - delta)
            j0 = torch.where(act, j1 + 1, j0)
            act = act & (p[ar, j0] != 0)
            if not act.any():
                break
        while True:                                                              # augment along way
            m = j0 != 0
            if not m.any():
                break
            j1 = way[ar, j0]
            p[ar, j0] = torch.where(m, p[ar, j1], p[ar, j0])
            j0 = torch.where(m, j1, j0)
    p[:, 0] = 0                                   # drop the sentinel (= n): a duplicate scatter index has no defined winner on CUDA
    out = torch.zeros(B, n + 1, dtype=torch.long, device=dev)
    out.scatter_(1, p, torch.arange(n + 1, device=dev).expand(B, -1))
    return out[:, 1:] - 1


class Perm:
    """One learnable block permutation (LearnablePerm, ls)."""

    def __init__(self, cols, dev, gen):
        if cols % BLOCK:
            raise ValueError(f"{cols} input channels is not a multiple of {BLOCK}")
        self.n = cols // BLOCK
        b = 1.0 / math.sqrt(BLOCK)
        self.A = torch.empty(self.n, BLOCK, BLOCK, device=dev).uniform_(-b, b, generator=gen).requires_grad_(True)
        self.scale = torch.tensor(math.sqrt(BLOCK), device=dev, requires_grad=True)
        self.idx = None                                                           # (n, 64): column of every row

    def soft(self, tau):
        B = self.A * self.scale
        B.data.clamp_(-1, 1)
        P = torch.softmax(B / tau, dim=-1)
        for _ in range(SINKHORN):
            P = P / P.sum(-1, keepdim=True)
            P = P / P.sum(-2, keepdim=True)
        return P

    def hard(self):
        return F.one_hot(self.idx, BLOCK).float()

    def ste(self, tau):
        S = self.soft(tau)
        return (self.hard() - S).detach() + S


def top2(X):
    g = X.reshape(X.shape[0], -1, 4)
    return torch.zeros_like(g).scatter_(2, torch.topk(g, 2, dim=2)[1], 1.0).view_as(X)


def blockmul(X, P):
    """X (R, n * 64) times the block-diagonal matrix P (n, 64, 64)."""
    return torch.bmm(X.reshape(X.shape[0], -1, BLOCK).transpose(0, 1), P).transpose(0, 1).reshape(X.shape)


def mask_ste(lin, P):
    """SparseLinear.mask (lu:87-118) with a straight-through hard permutation P."""
    S = blockmul(lin.weight.float().abs() * lin.row_norm, P)
    soft = torch.softmax(S.reshape(S.shape[0], -1, 4), dim=-1).reshape(S.shape)
    soft = blockmul(soft, P.transpose(1, 2))
    with torch.no_grad():
        hard = blockmul(top2(S), P.round().transpose(1, 2))
    return (hard - soft).detach() + soft


class Run:
    tau = 1.0


def dense_pass(model, ids, lins):
    """Pre-norm output of the last layer and Wanda's scaler_row of every linear, dense model."""
    acc = {lin: torch.zeros(lin.in_features, dtype=torch.float64, device=lin.weight.device) for lin in lins}

    def hook(lin, inp):
        acc[lin] += inp[0].detach().reshape(-1, lin.in_features).float().pow(2).sum(0).double()
    hs = [lin.register_forward_pre_hook(hook) for lin in lins]
    outs = [model.model(x.unsqueeze(0).to(model.device), use_cache=False).last_hidden_state[0].cpu() for x in ids]
    for h in hs:
        h.remove()
    for lin in lins:
        lin.row_norm = torch.sqrt(acc[lin] / len(ids)).float()
    return torch.stack(outs)


def prune_model(model, windows, T):
    if (T["prune_n"], T["prune_m"]) != (2, 4):
        raise ValueError("this port covers the paper's 2:4 setting")
    cuda = str(T["device"]).startswith("cuda")
    dev, log, t0 = T["device"], T["log"], time.time()
    dtype = torch.bfloat16 if cuda else model.dtype
    ids = torch.cat(windows, 0)
    ids = ids[:, :max(8, ids.shape[1] // SEQ_DIV)]                                   # 1024 tokens
    groups, lins = [], []
    orig = [(p, p.data.cpu().clone(), p.requires_grad) for p in model.parameters()]
    norm = model.model.norm
    gen = torch.Generator(dev).manual_seed(0)
    best = None
    try:
        for p, _, _ in orig:
            p.requires_grad_(False)
            p.data = p.data.to(dtype)                   # parameters only: the rotary buffers stay fp32
        for i, layer in enumerate(model.model.layers):
            a, m = layer.self_attn, layer.mlp
            for nm, ls in (("qkv", (a.q_proj, a.k_proj, a.v_proj)), ("o", (a.o_proj,)), ("up", (m.gate_proj, m.up_proj)), ("down", (m.down_proj,))):
                groups.append((i, nm, ls, Perm(ls[0].in_features, dev, gen)))
                lins += ls
        assert len(lins) == sum(len(T["core"].find_linears(l)) for l in model.model.layers)
        model.model.norm = torch.nn.Identity()           # the loss is on the output of the last decoder layer
        with torch.no_grad():
            target = dense_pass(model, ids, lins)
        for _, _, ls, perm in groups:
            for lin in ls:
                lin.forward = (lambda x, lin=lin, perm=perm: F.linear(x, (lin.weight.float() * mask_ste(lin, perm.ste(Run.tau))).to(dtype), lin.bias))
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        epochs = TEST_EPOCHS if T["fake"] else EPOCHS
        nb = math.ceil(len(ids) / BATCH)
        params = [q for *_, perm in groups for q in (perm.A, perm.scale)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nb)
        shuffle = torch.Generator().manual_seed(0)
        curve = []
        with torch.enable_grad():
            for ep in range(epochs):
                Run.tau = TAU[0] + (TAU[1] - TAU[0]) * ep / epochs
                tot = 0.0
                for b in torch.randperm(len(ids), generator=shuffle).split(BATCH):
                    with torch.no_grad():                 # hard permutations of this step, all blocks of the model in one batch
                        j = hungarian(-torch.cat([g[3].soft(Run.tau) for g in groups]))
                        for g, part in zip(groups, j.split([g[3].n for g in groups])):
                            g[3].idx = part
                    out = model.model(ids[b].to(dev), use_cache=False).last_hidden_state
                    loss = (1 - F.cosine_similarity(out.float(), target[b].to(dev).float(), dim=2)).mean()
                    loss.backward()
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"PermLLM: non-finite loss in epoch {ep}")
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    tot += loss.item() * len(b)
                best = [g[3].idx.clone() for g in groups]     # pr:436-440, see the docstring
                curve.append(tot / len(ids))
                log(f"PermLLM epoch {ep} loss {curve[-1]:.5f} tau {Run.tau:.2f} {time.time() - t0:.0f}s")
                if T["progress"]:
                    T["progress"](ep + 1, epochs)
        masks = []
        with torch.no_grad():
            for (i, nm, ls, perm), idx in zip(groups, best):
                P = F.one_hot(idx, BLOCK).float()
                assert (P.sum(1) == 1).all()
                theta = (idx.argsort(1) + BLOCK * torch.arange(len(idx), device=idx.device).unsqueeze(1)).reshape(-1)
                PERMS[(i, nm)] = theta.cpu()
                for lin in ls:
                    keep = top2(blockmul(lin.weight.float().abs() * lin.row_norm, P))
                    M = blockmul(keep, P.transpose(1, 2))
                    assert torch.equal(M[:, theta], keep) and (keep.reshape(len(keep), -1, 4).sum(2) == 2).all()
                    masks.append(M.bool().cpu())
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
        model.model.norm = norm
        for lin in lins:
            lin.__dict__.pop("forward", None)
            lin.__dict__.pop("row_norm", None)
        for p, w, rg in orig:
            p.data = w.to(p.device)
            p.requires_grad_(rg)
    with torch.no_grad():
        for lin, M in zip(lins, masks):
            lin.weight.data *= M.to(lin.weight.device).to(lin.weight.dtype)
    return {"param_ratio": 0.5, "train_epochs": epochs, "cos_loss_first": curve[0], "cos_loss_last": curve[-1]}
