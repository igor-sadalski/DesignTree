"""HyperPrune: one small MLP hypernetwork, shared by all linears, picks one of the 6 2:4 patterns for every group of 4 weights.

Paper : Lu Sun, Jun Sakuma, "Learning Semi-Structured Sparsity for LLMs via Shared and Context-Aware Hypernetwork", ICLR 2026
        (no arXiv version; removed/HyperPrune/HyperPrune.pdf).
Code  : github.com/futuresun912/HyperPrune @ 6d093d74d93e (removed/HyperPrune/code; file:line below are relative to it).
Config: configs/variants/prior_sparsegpt_no_comp.yaml = configs/llama2_7b.yaml ("best 2:4 recipe, paper Table 1") without the
        dense boundary layers [0, 1] and without SparseGPT weight compensation: strict 2:4 in every layer, frozen weights, as in the
        paper's Table 1 ("2:4 sparsity on models with frozen weights").

Rule (the code path of prune.py main() with ft_mode cascade, shared hypernet, block_size 1):
  hypernet  h(g) = MLP(9 -> 256 -> 256 -> 256 -> 6), SiLU, xavier-uniform weights, zero biases (prune.py:167-237); input per group g of
            4 consecutive inputs of a row: [w_g (4), a_g (4), mean_k(w_k^2 a_k^2)] with a_j = RMS of input channel j over the
            calibration tokens (prune.py:595/710; the 9th entry = use_hessian_diag proxy, prune.py:557-559). Layer and component
            embeddings exist in the code (paper Fig. 1) but are switched off in every released config (use_layer_emb/use_comp_emb false).
            Output = logits over the patterns S = {1100, 1010, 1001, 0110, 0101, 0011} (combinations order, prune.py:195-201).
  prior     Phase B (prune.py:3300-3420): sequential pass; per layer SparseGPT 2:4 (fasterprune, percdamp 0.01, block 128, 128
            windows; prune.py:615-711, vendor/sparsegpt.py) gives the prior pattern p_g of every group; its weight update is
            discarded; the stream is propagated through W * M_sgpt (compensated_propagation false); a_j is measured on that stream.
  Stage A   (prune.py:3569-3711) 12000 steps; each step one random (layer, linear) and 50,000 random groups of it (all rows),
            cross-entropy(h(g), p_g); AdamW lr 1e-3, weight decay 0.01, cosine schedule over the 12000 steps; original weights.
  Stage B   (cascade_consistent_ft, prune.py:2413-2937; fresh AdamW lr 3e-4, wd 0.01, constant, prune.py:3991) layer by layer on the
            stream of the already HyperPrune-pruned layers: for 300 inner steps, sample s = step mod 4 of the first 4 windows,
            for every linear c: rows [0, 200) (fixed_rows_count 200, fixed_rows_pos first), soft mask
            M = softmax((h(g) + alpha onehot(p_g) + Gumbel) / tau) @ S with alpha 2.0 (wanda_residual_alpha), tau 0.5,
            loss_c = MSE(x_c (W_c[rows] * M)^T, x_c W_c[rows]^T) / 7 (dense target from the same inputs), backward per linear,
            one optimiser step per inner step (Eq. 8 of the paper, theorem 1 surrogate).
  result    rows [0, 200) of every linear: argmax(h(g) + alpha onehot(p_g)); all other rows keep the SparseGPT prior pattern p_g
            (prune.py:2815-2890); W <- W * M (original weights, frozen); the next layer is trained on the pruned stream.
Hyperparameters: configs/variants/prior_sparsegpt_no_comp.yaml (identical to configs/llama2_7b.yaml lines 21-42 except the
  compensation flags and dense_layers_list); BATCH_GROUPS 50,000 prune.py:3592; weight decay 0.01 prune.py:3573 and 3991.
Paper values: Table 1, LLaMA-2-7B 2:4, WikiText-2 10.11 (SparseGPT 10.39, Wanda 11.09, dense 5.12); no LLaMA-1-7B number.
  The repo's docs/reproducibility.md reports 8.77 for configs/llama2_7b.yaml at 40.66 % sparsity (2 dense layers + compensation).
"""
import random
import time
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

NAME = "hyperprune"
PATTERN = "2:4"
KIND = "sparse"
VRAM = "30G"                 # estimate: 13.5 GB model + grams + SparseGPT + hypernet activations of 550k groups (about 22 GB)
TIMEOUT = "4h"               # estimate 30-60 min on an uncontended H100 (official: 17.2 min training on an RTX 5090, reproducibility.md)
AUTOGRAD_SCOPE = "local"     # gradients flow to the hypernetwork only; model weights frozen; no dense-grad cache

SEED = 42                                            # data.seed
HIDDEN, EMB = 256, 64                                # hypernet.hidden_dim, emb_dim
USE_HESS, USE_LAYER_EMB, USE_COMP_EMB = True, False, False   # hypernet.use_hessian_diag / use_layer_emb / use_comp_emb
SUP_STEPS, SUP_LR, BATCH_GROUPS = 12000, 1e-3, 50_000         # training.sup_steps, sup_lr; prune.py:3592
FT_LR, FT_NSAMPLES, INNER, TAU = 3e-4, 4, 300, 0.5            # training.ft_lr, ft_nsamples, cascade_inner_steps, tau
ALPHA = 2.0                                          # training.wanda_residual_alpha (one-hot bias on the prior pattern)
FIXED_ROWS, ROWS_PER_STEP = 200, 400                 # fixed_rows_count (pos "first"); 0 = random rows_per_step rows + all rows deployed
WD = 0.01                                            # prune.py:3573, 3991 (paper App. D.3 says 0.1; the code decides)
COMPENSATE = False                                   # True = configs/llama2_7b.yaml (compensated_propagation, use_weight_compensation,
                                                     #        train_on_compensated): SparseGPT-updated weights, NOT frozen
PERCDAMP, BLOCK = 0.01, 128                          # prune.py:672-673
TEST_SUP, TEST_INNER = 200, 20                       # only with the CPU / smoke test model
COMP = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3, "gate_proj": 4, "up_proj": 5, "down_proj": 6}   # utils/layer_wrapper.py:22

DEVIATIONS = """
1. Configuration: configs/variants/prior_sparsegpt_no_comp.yaml, not configs/llama2_7b.yaml. The latter keeps decoder layers 0 and 1
   dense (40.66 % sparsity) and writes SparseGPT's compensated weights; the benchmark needs 50 % of all decoder linears (PORTING rule 4)
   and the paper's Table 1 is "frozen weights", strict 2:4. COMPENSATE = True restores the three compensation flags of llama2_7b.yaml
   (stream through SparseGPT-updated weights, dense target = SparseGPT-updated weights, final W = W_sgpt * M as at prune.py:2915).
2. The paper's objective (Eq. 9-12) has a feature-outlier term lambda1 R_outlier and a continual-pruning term lambda2 R_continual,
   an annealed Gumbel temperature (App. B) and a decaying cosine-similarity prior (Eq. 38-39); the released training path has none of
   them (no outlier/continual term anywhere in prune.py; tau constant 0.5, prior_transfer false, residual one-hot bias alpha 2.0
   instead). Paper Table 3 lists AdamW lr 5e-4, wd 0.1, 2000 iterations; the code and paper Table 4 use Stage A 12000 steps lr 1e-3 and
   Stage B 300 steps/layer lr 3e-4, wd 0.01. The code is followed. Embeddings off as in every released config.
3. The hypernetwork only modulates rows [0, 200) of every linear (fixed-row regime, paper App. D.14, default of all released configs):
   about 4.9 % of the rows of q/k/v/o/down and 1.8 % of gate/up; all other rows are the SparseGPT mask on the ORIGINAL weights.
   FIXED_ROWS = 0 gives the random-row regime (400 random rows per step, hypernet mask deployed on all rows; configs/variants/rows_random.yaml
   also raises cascade_inner_steps to 1500).
4. SparseGPT prior mask = the solver's own 2:4 selection (exactly 2 kept per group), computed in fp32; official = (fp16 updated weight != 0)
   then nearest pattern (prune.py:676, 3386); differs only where a kept weight underflows to 0 in fp16 or for dead inputs.
   H = 2 * gram = SparseGPT.add_batch's H; a_j = sqrt(sqnorm * windows / tokens) = the official (sum_t x^2 / tokens)^0.5.
5. Calibration: the harness's 128 C4-train windows (official: its own C4 sampler, seed 42, same 128 x 2048 protocol; LLaMA-2 tokenizer).
   No extra C4 text is needed: Stage A uses weights only and Stage B the first 4 windows. LLaMA-1-7B instead of LLaMA-2-7B.
6. Random numbers: own generators seeded 42 (task choice, group sampling, Gumbel noise via -log Exp(1), the law of F.gumbel_softmax);
   the hypernet is initialised under a forked RNG seeded 42. Different random numbers from the official run.
7. Dropped as logging-only: the Wanda reference masks/reconstruction and mask agreement in Stage B, Stage A accuracy probes, model saves.
   The hard hypernet mask is evaluated only on the rows it is used for (same result). No layer CPU offloading: the harness keeps the
   model on the GPU; TF32 is disabled during the run as in vendor/sparsegpt.py:8-9.
"""

PATTERNS = torch.tensor([[1.0 if k in c else 0.0 for k in range(4)] for c in combinations(range(4), 2)])
LUT = torch.full((16,), -1, dtype=torch.long)
for _j, _p in enumerate(PATTERNS):
    LUT[int((_p * torch.tensor([8.0, 4, 2, 1])).sum())] = _j


class HyperNet(nn.Module):
    """V5HyperNet (prune.py:167-273) with the released switches; logits over the 6 patterns."""

    def __init__(self, n_layers):
        super().__init__()
        d = 9 if USE_HESS else 8
        if USE_LAYER_EMB:
            self.lemb = nn.Embedding(n_layers, EMB); nn.init.normal_(self.lemb.weight, std=0.1); d += EMB
        if USE_COMP_EMB:
            self.cemb = nn.Embedding(7, EMB); nn.init.normal_(self.cemb.weight, std=0.1); d += EMB
        self.mlp = nn.Sequential(nn.Linear(d, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
                                 nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 6))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, wg, ng, li, ci, bias=None):
        n, parts = wg.shape[0], [wg, ng]
        if USE_LAYER_EMB:
            parts.append(self.lemb.weight[li].expand(n, -1))
        if USE_COMP_EMB:
            parts.append(self.cemb.weight[ci].expand(n, -1))
        if USE_HESS:
            parts.append((wg.pow(2) * ng.pow(2)).mean(-1, keepdim=True))
        out = self.mlp(torch.cat(parts, -1))
        return out if bias is None else out + bias


def sparsegpt_24(W, H):
    """vendor/sparsegpt.py fasterprune(0.5, 2, 4) in fp32; returns (updated weights, keep mask)."""
    W = W.float().clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H.diagonal().add_(PERCDAMP * torch.mean(torch.diag(H)))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    pruned = torch.zeros_like(W, dtype=torch.bool)
    for i1 in range(0, cols, BLOCK):
        i2 = min(i1 + BLOCK, cols)
        W1, Err1, Hi = W[:, i1:i2].clone(), torch.zeros_like(W[:, i1:i2]), Hinv[i1:i2, i1:i2]
        Q1, mask1 = torch.zeros_like(W1), torch.zeros_like(W1, dtype=torch.bool)
        for i in range(i2 - i1):
            if i % 4 == 0:
                tmp = W1[:, i:i + 4] ** 2 / torch.diag(Hi)[i:i + 4].reshape(1, -1) ** 2
                mask1.scatter_(1, i + torch.topk(tmp, 2, dim=1, largest=False)[1], True)
            w = W1[:, i]
            q = torch.where(mask1[:, i], torch.zeros_like(w), w)
            Q1[:, i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hi[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i1:i2], pruned[:, i1:i2] = Q1, mask1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W, ~pruned


def prune_model(model, windows, T):
    if (T["prune_n"], T["prune_m"]) != (2, 4):
        raise ValueError("HyperPrune is a 2:4 method")
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _run(model, windows, T)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _run(model, windows, T):
    log, t0, fake = T["log"], time.time(), T["fake"]
    sup_steps, inner = (TEST_SUP, TEST_INNER) if fake else (SUP_STEPS, INNER)
    layers = model.model.layers
    dev = next(layers[0].parameters()).device
    P, W8 = PATTERNS.to(dev), torch.tensor([8.0, 4, 2, 1], device=dev)
    lins, norms, target, orig, comp = {}, {}, {}, {}, {}

    # ---- Phase B: SparseGPT 2:4 prior, stream through W * M_sgpt (or the SparseGPT-updated weights with COMPENSATE)
    def prior_fn(i, layer, L):
        for n, lin in L["linears"].items():
            k = (i, n)
            lins[k], st = lin, L["stats"][n]
            orig[k] = lin.weight.data.cpu().clone()
            norms[k] = (st["sqnorm"].float() * st["windows"] / st["tokens"]).sqrt().to(dev)
            Q, keep = sparsegpt_24(lin.weight.data, 2 * st["gram"].float())
            target[k] = LUT.to(dev)[(keep.view(-1, 4).float() @ W8).long()].to(torch.int8).cpu()
            if COMPENSATE:
                comp[k] = Q.to(lin.weight.dtype).cpu()
                lin.weight.data.copy_(Q.to(lin.weight.dtype))
            else:
                lin.weight.data.mul_(keep.to(lin.weight.dtype))
    T["seq_loop"](model, windows, prior_fn, needs=("gram",))
    for k, w in orig.items():
        lins[k].weight.data.copy_(w)
    del orig
    log(f"HyperPrune: SparseGPT prior done {time.time() - t0:.0f}s")

    # ---- Stage A: supervised imitation of the prior patterns, all layers jointly
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        hn = HyperNet(len(layers)).float().to(dev)
    rng, gcpu = random.Random(SEED), torch.Generator().manual_seed(SEED)
    ggum = torch.Generator(device=dev).manual_seed(SEED)
    tasks = sorted(lins, key=lambda k: (k[0], COMP[k[1].split(".")[-1]]))
    opt = torch.optim.AdamW(hn.parameters(), lr=SUP_LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sup_steps)
    with torch.enable_grad():
        for step in range(sup_steps):
            k = rng.choice(tasks)
            w = lins[k].weight.data
            gpr, N = w.shape[1] // 4, w.numel() // 4
            idx = torch.randint(0, N, (min(BATCH_GROUPS, N),), generator=gcpu)
            wg = w.view(-1, 4)[idx.to(dev)].float()
            ng = norms[k].view(-1, 4)[(idx % gpr).to(dev)]
            loss = F.cross_entropy(hn(wg, ng, k[0], COMP[k[1].split(".")[-1]]), target[k][idx].long().to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % max(1, sup_steps // 10) == 0 or step == sup_steps - 1:
                log(f"HyperPrune stage A step {step} CE {loss.item():.4f} {time.time() - t0:.0f}s")
    del opt, sched

    # ---- Stage B: cascade reconstruction fine-tuning, layer by layer on the HyperPrune-pruned stream
    opt = torch.optim.AdamW(hn.parameters(), lr=FT_LR, weight_decay=WD)
    stats = {"recon_first": [], "recon_last": []}

    def stage_b(i, layer, L):
        names = list(L["linears"])
        cap = {n: [] for n in names}
        hs = [L["linears"][n].register_forward_pre_hook(lambda _, a, n=n: cap[n].append(a[0].detach().clone()))
              for n in names]
        L["run"](layer, L["inps"][:min(FT_NSAMPLES, L["inps"].shape[0])])
        for h in hs:
            h.remove()
        Wd = {n: (comp[(i, n)].to(dev) if COMPENSATE else L["linears"][n].weight.data) for n in names}   # dense target weights
        dense = {n: [F.linear(x.float(), Wd[n].float()).to(x.dtype) for x in cap[n]] for n in names}
        ns, hist = len(cap[names[0]]), []
        with torch.enable_grad():
            for step in range(inner):
                s, tot = step % ns, 0.0
                opt.zero_grad()
                for n in names:
                    w = L["linears"][n].weight.data
                    od, idim = w.shape
                    gpr = idim // 4
                    R = min(FIXED_ROWS, od) if FIXED_ROWS else min(ROWS_PER_STEP, od)
                    rs = 0 if FIXED_ROWS else rng.randint(0, od - R)
                    wr = w[rs:rs + R].float()
                    wg = wr.reshape(-1, 4)
                    ng = norms[(i, n)].view(-1, 4).repeat(R, 1)
                    bias = ALPHA * F.one_hot(target[(i, n)][rs * gpr:(rs + R) * gpr].long().to(dev), 6).float()
                    lg = hn(wg, ng, i, COMP[n.split(".")[-1]], bias)
                    gum = -torch.empty_like(lg).exponential_(generator=ggum).log()
                    m = torch.softmax((lg + gum) / TAU, -1) @ P
                    pr = F.linear(cap[n][s].float(), wr * m.view(R, idim))
                    rc = F.mse_loss(pr, dense[n][s][..., rs:rs + R].float()) / len(names)
                    rc.backward()
                    tot += rc.item()
                opt.step()
                hist.append(tot)
        stats["recon_first"].append(hist[0]); stats["recon_last"].append(hist[-1])
        with torch.no_grad():
            for n in names:
                lin = L["linears"][n]
                od, idim = lin.weight.shape
                gpr = idim // 4
                R = min(FIXED_ROWS, od) if FIXED_ROWS else od
                mask = P[target[(i, n)].long().to(dev)]                  # rows outside the slice: the SparseGPT prior
                wg = lin.weight.data[:R].float().reshape(-1, 4)
                ng = norms[(i, n)].view(-1, 4).repeat(R, 1)
                tg = target[(i, n)][:R * gpr].long().to(dev)
                for a in range(0, wg.shape[0], BATCH_GROUPS):
                    b = min(a + BATCH_GROUPS, wg.shape[0])
                    lg = hn(wg[a:b], ng[a:b], i, COMP[n.split(".")[-1]], ALPHA * F.one_hot(tg[a:b], 6).float())
                    mask[a:b] = P[lg.argmax(-1)]
                base = comp[(i, n)].to(dev) if COMPENSATE else lin.weight.data
                lin.weight.data = (base.float() * mask.view(od, idim)).to(lin.weight.dtype)
        del cap, dense, Wd
        if i % 4 == 0 or i == len(layers) - 1:
            log(f"HyperPrune stage B layer {i}: recon {hist[0]:.3e} -> {hist[-1]:.3e} {time.time() - t0:.0f}s")
    T["seq_loop"](model, windows, stage_b, needs=("sqnorm",))
    return {"sup_steps": sup_steps, "inner_steps": inner, "fixed_rows": FIXED_ROWS,
            "recon_first_mean": sum(stats["recon_first"]) / len(layers), "recon_last_mean": sum(stats["recon_last"]) / len(layers)}
