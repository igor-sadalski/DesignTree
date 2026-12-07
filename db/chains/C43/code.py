"""EPTS: Wanda masks + hierarchical LoRA compensation learned block by block for seven sparsity groups at once.

Paper : Xu, Wan, Hu, Pu, Wang, "EPTS: Elastic Post-Training Sparsity for Efficient Large Language Model Compression",
        arXiv 2606.25285, KDD 2026.
Code  : github.com/xuke225/EPTS @ e3e373d6f732 (code_manifest.csv) -> papers/EPTS/code (scripts/llama7b_run.sh: precompute
        Wanda importance, main.py, inference.py).
One run gives an elastic model for 0-70 %; this file runs the whole multi-sparsity training and reads it out at the target (50 %).

Rule (utils/reconstruction.py reconstruction_llama, utils/ms_hilora.py, utils/pruner.py):
    importance  I_ij = |W_ij| sqrt(mean over windows and tokens of x_j^2), DENSE model inputs (pruner.py 506-617)
    mask M_s    per row, keep the max(1, int(C (1 - s))) largest I (pruner.py _generate_mask_row_wise), same s for all 7 linears
    weights     W_s = (W + Phi_k) o M_s,  Phi_k = sum_{j<=k} B_j A_j, seven rank-8 modules                   (paper eq. cumulative chain)
    groups k    (0,.4] (.4,.45] (.45,.5] (.5,.55] (.55,.6] (.6,.65] (.65,.7]                                  (main.py:33-39)
    per window (batch 1, 10 epochs): for every group draw s (stratified uniform, rounded to 0.001), pruned-stream input ->
        L_0 = lp(f(x; W_s0), y_dense);  L_k = 0.5 lp(f(x; W_sk), sg f(x; W_s0)) + 0.5 lp(f(x; W_sk), y_dense), k = 1..6
        lp(a, b) = ((a - b)^2).sum(tokens).mean();  y_dense = dense block on the DENSE stream; gradients of the 7 losses add up,
        one Adam step (lr 1e-3, cosine to 0 over 10 x 128 steps)
    then  group 0 is switched off in this block if its LoRA does not lower lp at s = 0.3 on the dense stream (evaluate_lora_effectiveness);
        next pruned-stream input = 0.1,0.1,0.1,0.1,0.2,0.2,0.2-weighted mix of the 7 group outputs at one drawn s per group (feature_mixer
        "datasets"); the dense stream advances with dense weights.
    read-out (inference.py): weight = (W + Phi_{group(s)}) o M_s at s = 0.5, i.e. modules 0, 1, 2.
Defaults: rank 8 per group (ms_hilora.py:43), A kaiming_uniform(a = sqrt 5), B = 0, epochs 10 (reconstruction.py signature), lr 1e-3,
    seed 1024 (main.py:27-28).
"""
import math
import random

import torch
from torch.func import functional_call

NAME = "epts"
NEEDS = ()
VRAM = "34G"
TIMEOUT = "12h"
GROUPS = [(0.0, 0.4), (0.4, 0.45), (0.45, 0.5), (0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7)]
MIX = [0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2]
RANK, EPOCHS, LR, LOW, SEED = 8, 10, 1e-3, 0.3, 1024
DTYPE = torch.bfloat16           # forward dtype of the official run

DEVIATIONS = """
1. LoRA factors and Adam state in fp32 (official bf16, a PORTING.md rule); the block forward/backward stays bf16 as official.
   Largest numerical departure: in bf16, exp_avg_sq * 0.999 rounds back to itself (the second moment never decays) and small
   late updates round away, so the official optimiser is not textbook Adam.
   W_s is formed in fp32 from the fp16 weights and cast to bf16 once; the final weights are written in fp16 (harness dtype), not bf16.
2. Gradients of A_j, B_j come from dL/dW_s by the chain rule (gB = (dL/dW_s o M) A^T, gA = B^T (dL/dW_s o M)); identical to autograd.
3. Masks by rank: one argsort per block and (rank < keep) instead of a top-k per step (same mask up to ties).
4. Wanda importance: fp32 second moments of the bf16 dense stream. The official hook squares fp16 activations (|x| > 255 -> inf, the
   column is then always kept) and its per-position window sums are fp16 (mean x^2 > 512 at one position -> inf); not reproduced.
   Size on the cached dense LLaMA-7B C4 statistics at 50 %: 2 input columns reach |x| >= 256 (layers 2 and 31 down_proj), 223 of
   3.24e9 kept entries; at most 0.03 % with the window sums (upper bound). The official product |W| * rms is also fp16
   (pruner.py:635), here fp32: 0.016 % of kept entries differ. (AutoPrune's port reproduces the fp16 overflow; this one does not.)
5. y_dense is computed once per block, not once per step (same values). Dense / pruned streams are kept on the CPU in bf16.
6. Random sparsities: same stratified sampler on a fresh random.Random(1024). Official `random` is seeded with 1024 in get_c4
   (utils/data.py:47) and then advanced by the calibration-window draws; that state cannot be replayed on the harness windows.
   A is drawn from a torch.Generator(1024) in fp32 (official: global torch RNG seeded 1024, bf16 parameters).
7. Calibration: the harness's 128 C4-train windows (official: 128 C4-train windows of 2048 tokens, seed 1024).
8. Mixer edge case, low-group draw rounding to s = 0.000: official keeps the previously active modules ([0] in the first window, all 7
   later); here no LoRA. Never drawn in the real run (checked: seed 1024, 32 blocks, 128 windows).
9. Attention mask: official passes the label tensor (-100, real id last) as attention_mask; in transformers 4.39 only entries equal
   to 0 mask a token (from memory, not installed here), so the plain causal mask of the harness is the same.
10. Rotary cos/sin: the harness's fp16 values cast to bf16 (official: computed in bf16 by each layer); rounding only.
11. Paper vs code (the code is followed): the paper has K = 3 groups with ranks [24, 16, 16], scores from the current x, plain L_rec, and
    draws the mixer rates per batch; the code has 7 groups of rank 8, precomputed dense-input scores, the 0.5/0.5 loss, rates per block.
"""


class Rates:
    """UniformRandomGenerator (reconstruction.py:11-43)."""

    def __init__(self, lohi, total, rng):
        self.low, self.high = min(lohi), max(lohi)
        w = (self.high - self.low) / total
        self.iv = [(self.low + i * w, self.low + i * w + w) for i in range(total)]
        rng.shuffle(self.iv)
        self.i, self.rng = 0, rng

    def next(self):
        a, b = self.iv[self.i]
        s = self.rng.uniform(a, b)
        if s <= self.low:
            s = self.rng.uniform(a + 1e-6, b)
        self.i += 1
        return round(min(s, self.high), 3)


def group_of(s):
    for k, (lo, hi) in enumerate(GROUPS):
        if lo < s <= hi:
            return k
    return None


def lp(a, b):
    return (a - b).abs().pow(2.0).sum(1).mean()


class Block:
    """One decoder layer with LoRA-compensated masked weights; everything that is not a linear weight is frozen bf16."""

    def __init__(self, layer, linears, dev, kw, gen):
        self.layer, self.lin, self.dev, self.kw = layer, linears, dev, kw
        self.fixed = {k: v.detach().to(DTYPE) for k, v in layer.named_parameters()}
        self.W = {n: m.weight.data.float() for n, m in linears.items()}
        self.A, self.B, self.rank = {}, {}, {}
        for n, W in self.W.items():
            r, c = W.shape
            bound = 1.0 / math.sqrt(c)                           # kaiming_uniform_(r x in, a = sqrt 5)
            A = torch.empty(len(GROUPS), RANK, c).uniform_(-bound, bound, generator=gen)
            self.A[n] = A.to(dev)
            self.B[n] = torch.zeros(len(GROUPS), r, RANK, device=dev)

    def set_rank(self, sq):
        for n, W in self.W.items():
            order = torch.argsort(W.abs() * torch.sqrt(sq[n].float()).reshape(1, -1), dim=1, descending=True, stable=True)
            rk = torch.empty(order.shape, dtype=torch.int16, device=order.device)
            rk.scatter_(1, order, torch.arange(W.shape[1], dtype=torch.int16, device=order.device).expand_as(order))
            self.rank[n] = rk

    def mask(self, n, s):
        return self.rank[n] < (max(1, int(self.W[n].shape[1] * (1 - s))) if s > 0 else self.W[n].shape[1])

    def factors(self, n, k):
        """(m x 8(k+1), 8(k+1) x n) factors of Phi_k."""
        B, A = self.B[n][:k + 1], self.A[n][:k + 1]
        return B.permute(1, 0, 2).reshape(B.shape[1], -1), A.reshape(-1, A.shape[2])

    def weight(self, n, s, k):
        W = self.W[n]
        if k is not None:
            B, A = self.factors(n, k)
            W = W + B @ A
        return W * self.mask(n, s)

    def weights(self, s, k):
        return {n: self.weight(n, s, k).to(DTYPE) for n in self.W}

    def run(self, x, w):
        o = functional_call(self.layer, {**self.fixed, **({n + ".weight": v for n, v in w.items()} if w else {})}, (x,), self.kw)
        return o[0] if isinstance(o, tuple) else o


def prune_model(model, windows, T):
    dev, core = torch.device(T["device"]), T["core"]
    rng, gen = random.Random(SEED), torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        inps, kw = core.capture_inputs(model, windows, dev, "cpu")
    cast = lambda v: v.to(dev, DTYPE) if torch.is_tensor(v) and v.is_floating_point() else v
    kw = {k: (tuple(cast(t) for t in v) if isinstance(v, tuple) else cast(v)) for k, v in kw.items()}
    dense, pruned = inps.to(DTYPE), inps.to(DTYPE)
    del inps
    N, layers, off, last = len(windows), model.model.layers, [], []
    get = lambda t, j: t[j:j + 1].to(dev, non_blocking=True)
    for i, layer in enumerate(layers):
        linears = core.find_linears(layer)
        blk = Block(layer, linears, dev, kw, gen)
        # dense stream: outputs and Wanda second moments of the dense inputs
        sq = {n: torch.zeros(m.in_features, device=dev, dtype=torch.float64) for n, m in linears.items()}

        def hook(n):
            def f(_, a, o):
                sq[n] += a[0].detach().float().pow(2).reshape(-1, a[0].shape[-1]).sum(0, dtype=torch.float64)
            return f
        hs = [m.register_forward_hook(hook(n)) for n, m in linears.items()]
        dout = torch.empty_like(dense)
        with torch.no_grad():
            for j in range(N):
                dout[j:j + 1].copy_(blk.run(get(dense, j), None))
        for h in hs:
            h.remove()
        tok = N * dense.shape[1]
        blk.set_rank({n: v / tok for n, v in sq.items()})
        # phase 1: MS-HiLoRA
        names = list(linears)
        params = [blk.A[n] for n in names] + [blk.B[n] for n in names]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * N, eta_min=0.0)
        gens = [Rates(g, EPOCHS * N, rng) for g in GROUPS]
        rec = 0.0
        for e in range(EPOCHS):
            for j in range(N):
                x, y, first = get(pruned, j), get(dout, j), None
                for p in params:
                    p.grad = torch.zeros_like(p)
                for k in range(len(GROUPS)):
                    s = gens[k].next()
                    with torch.no_grad():
                        w = blk.weights(s, k)
                    for v in w.values():
                        v.requires_grad_(True)
                    with torch.enable_grad():
                        out = blk.run(x, w)
                        loss = lp(out, y) if k == 0 else 0.5 * lp(out, first) + 0.5 * lp(out, y)
                    if k == 0:
                        first = out.detach()
                    gw = torch.autograd.grad(loss, [w[n] for n in names])
                    with torch.no_grad():
                        for n, g in zip(names, gw):
                            B, A = blk.factors(n, k)
                            g = g.float() * blk.mask(n, s)
                            r, c = g.shape
                            blk.B[n].grad[:k + 1] += (g @ A.t()).reshape(r, k + 1, RANK).permute(1, 0, 2)
                            blk.A[n].grad[:k + 1] += (B.t() @ g).reshape(k + 1, RANK, c)
                    if e == EPOCHS - 1 and k == 2:
                        rec += loss.detach().float().item() / N
                    del out, loss, gw, w
                opt.step()
                sched.step()
        for p in params:
            p.grad = None
            p.requires_grad_(False)
        del opt
        last.append(rec)
        with torch.no_grad():
            # evaluate_lora_effectiveness at s = 0.3, module 0, dense stream
            tot = [0.0, 0.0]
            for q, k in enumerate((None, 0)):
                w = blk.weights(LOW, k)
                for j in range(N):
                    tot[q] += lp(blk.run(get(dense, j), w), get(dout, j)).item()
            low_off = not (tot[0] - tot[1] > 0)
            off.append(int(low_off))
            # phase 2: multi-sparsity feature mixer
            if i < len(layers) - 1:
                mg = [Rates(g, N, rng) for g in GROUPS]
                rates, ws, active = [g.next() for g in mg], [], None
                for q, s in enumerate(rates):
                    if q == 0 and low_off:
                        ws.append(blk.weights(s, None))
                    else:
                        active = group_of(s) if group_of(s) is not None else active
                        ws.append(blk.weights(s, active))
                for j in range(N):
                    x = get(pruned, j)
                    pruned[j:j + 1].copy_(sum(c * blk.run(x, w) for c, w in zip(MIX, ws)))
                del ws
            dense = dout
            # read-out at the target sparsity (inference.py)
            s = T["sparsity"]
            k = group_of(s)
            if k == 0 and low_off:
                k = None
            for n, m in linears.items():
                m.weight.data.copy_(blk.weight(n, s, k).to(m.weight.dtype))
        T["log"](f"epts block {i}: group l3 loss {rec:.4g}, low group off {low_off}")
        del blk
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if T["progress"]:
            T["progress"](i + 1, len(layers))
    return {"low_group_off": off, "l3_loss": last}
