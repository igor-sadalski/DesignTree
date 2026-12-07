"""3BASiL-TM: sparse + low-rank decomposition of every linear by 3-block ADMM, followed by transformer matching (TM) of the whole block.

Paper : Makni, Behdin, Xu, Ponomareva, Mazumder, "3BASiL: An Algorithmic Framework for Sparse plus Low-Rank Compression of LLMs", NeurIPS 2025,
        arXiv 2603.01376
Code  : github.com/mazumder-lab/3BASiL @ 5ce1037c1e9d, compress.py (randomized_svd 25-43, rank_regression 45-53, threebasil 347-453,
        LLM_Compressor.add_batch 475-489, .threebasil 492-533), pipeline.py (transformer_matching 51-137, llm_compressor 141-352),
        config_utils.py (unstructured + compression-ratio mode), models/lora_utils.py:75-100 (rank, lora_alpha 16)

Exact rule, sequentially over the layers, all linears of a layer from one forward pass of the not yet compressed layer:
  H       2/N sum X^T X; dead diag = 1; H += diag(0.005 diag H) + 0.005 mean(diag H) I  (README: --percdamp 0.005 --hess_diag True --hess_percdamp 0.005)
  ADMM    min_{S,L} tr((W-S-L) H (W-S-L)^T), |S|_0 = k over the whole matrix, rank L = r; column-scaled variable as in ALPS (X_norm = sqrt diag H + 1e-9):
          B = (Hs + rho I)^-1 ( Hs scaled (W - L) - V + rho D ), D = top-k of B + V/rho, V += rho (B - D),
          L = argmin rank-r of ||(W - B)H^{1/2}|| = closed form through H = V diag(s) V^T and a randomized SVD (q = r + 5, niter 2)
          rho0 = 0.1; every 10 iterations from the support change s: s/k > 0.1 -> rho *= 1.1; > 0.005 -> 1.05; > 0.5 entries -> 1.02 (or, before the
          first increase, rho /= 5 and restart); else stop; also stop at iteration >= 100 when s/k < 3e-4; at most 2000 iterations
          final S = top-k of B (compress.py:347-453)
  TM      the block's S (masked gradients), A, B factors and RMSNorm weights are trained in fp32 to reproduce the dense block's outputs on the same
          (compressed-stream) inputs: Adam, lr 2e-5 with cosine decay to lr/5, 20 epochs over batches of 8 windows, squared loss summed over the
          batch, first epoch without updates (pipeline.py:51-137). LoRA factors are stored divided by sqrt(16/r), as peft does in the official run.
  write   S + (16/r) B A as dense weight, RMSNorm weights as trained.
Budget: rho_c = 0.5 retained parameters with rank_ratio 0.25 (config_utils.py: unstructured + compression-ratio-driven mode): sparsity of S =
0.5 + rr - 0.5 rr = 0.625, rank = floor(rr 0.5 do di/(do+di)) (256 for 4096 x 4096): the split of the paper's "3:8 + LR" rows at rho = 0.5.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVIATIONS = """
1. Split: the README's unstructured example is 50 % sparsity PLUS rank 128 (about 55 % stored on LLaMA-7B, 0.549). We use the repo's
   compression-ratio mode at 50 % stored parameters, with the rank ratio 0.25 implied by the paper's rho = 0.5, 3:8 + LR rows (the better of its two
   rho = 0.5 splits; 2:8 + LR is 0.5). No unstructured setting with exactly 50 % stored is published: run.py's rank_ratio default is -1 (fixed rank).
2. OWL deltas (default True in run.py) exist only for Llama-3-8B (algos.py:68): the official code would not apply them to LLaMA-7B, nor do we.
3. eigh in fp64 replaces torch.linalg.svd of the symmetric H; eigendecompositions are shared by q,k,v and by up,gate (same input, same H).
4. Harness C4 windows (128 x 2048), seed 0: same shard, draw procedure and seed as the official loader (loaders.py:31-47, default seed 0). The
   README's seed 42 is only the global seed (randomized SVD, LoRA init); ours is the harness seed, so torch.svd_lowrank draws differ.
5. TM runs in fp32 as the official run does (torch_dtype None); the rest of the model is fp16, so the block is trained in an fp32 copy and the result
   is rounded to fp16 at the end (official: fp32 model throughout). So the Hessian activations, TM inputs, TM targets and rotary cos/sin are fp16
   values cast to fp32, and the propagated/evaluated block uses the merged fp16 dense weight (official: S and LoRA forwarded separately in fp32).
6. rho is floored at 1e-6 (safety only: the code divides it by 5 without bound while the support does not move).
7. The support bookkeeping uses boolean masks; rho schedule, order of the updates and stopping rules are the code's. Logging dropped.
8. Budget kept in full (max 2000 ADMM iterations, 20 TM epochs), which may exceed the ~6 H100-hours of PORTING rule 6: a CPU check of layer 15
   q_proj took 320 ADMM iterations; GPU time is not measured (rough estimate 5-12 h), hence the 20h TIMEOUT."""
NAME = "3basil-tm"
KIND = "sparse+lowrank"
VRAM = "45G"
TIMEOUT = "20h"
RANK_RATIO, PERCDAMP, HESS_PERCDAMP, RHO, MAX_ITER, UPDATE_ITER, SWITCH_ITER = 0.25, 0.005, 0.005, 0.1, 2000, 10, 100
TM_EPOCHS, TM_CHUNK, TM_LR, LORA_ALPHA = 20, 8, 2e-5, 16


def topk_keep(M, n_zero):
    D = M.reshape(-1).clone()
    D[torch.topk(-D ** 2, n_zero)[1]] = 0
    return D.reshape(M.shape)


def spectra(H):
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    dg = torch.diag(H).clone()
    d = torch.arange(H.shape[0], device=H.device)
    H[d, d] += HESS_PERCDAMP * dg + PERCDAMP * dg.mean()
    s, V = torch.linalg.eigh(H.double())
    X_norm = torch.diag(H).sqrt() + 1e-9
    Hs = ((H / X_norm).T / X_norm).T
    L, Q = torch.linalg.eigh(Hs.double())
    return {"H": H, "V": V.float(), "Dinv": (1 / s.clamp_min(1e-30).sqrt()).float().unsqueeze(1), "xn": X_norm, "Hs": Hs, "L": L, "Q": Q}


def rank_regression(sp, Wdiff, r):
    M = sp["Dinv"] * (sp["V"].t() @ (sp["H"] @ Wdiff.t()))
    U, S, V = torch.svd_lowrank(M, r + 5)
    c = torch.sqrt(S)
    left, rightT = (U * c)[:, :r], (V.mH * c.unsqueeze(1))[:r, :]
    return (sp["V"] @ (sp["Dinv"] * left)).t(), rightT.t()          # A (r x d_in), B (d_out x r)


def threebasil(W, sp, sparsity, r):
    Hs, xn, L, Q = sp["Hs"], sp["xn"], sp["L"], sp["Q"]
    rho = RHO
    inv = lambda q: (Q @ ((1 / (L + q)) * Q).T).float()          # noqa: E731
    Xi = inv(rho)
    B0 = (W * xn).t().clone()
    k = int(round((1 - sparsity) * W.numel()))
    n_zero = W.numel() - k
    D = topk_keep(B0, n_zero)
    D_init, prev = D.clone(), D == 0
    V = torch.zeros_like(B0)
    LR = torch.zeros_like(W)                                          # LoRA B starts at zero
    init_rho, it = False, 0
    for it in range(MAX_ITER):
        B = Xi @ ((((W - LR) * xn) @ Hs).T - V + rho * D)
        D = topk_keep((V + rho * B) / rho, n_zero)
        V = V + rho * (B - D)
        fa, fb = rank_regression(sp, W - B.t() / xn, r)
        LR = fb @ fa
        if (it + 1) % UPDATE_ITER == 0:
            cur = D == 0
            change = (cur != prev).sum().item()
            if change / k > 0.1:
                init_rho = True
                rho *= 1.1
            elif change / k > 0.005:
                init_rho = True
                rho *= 1.05
            elif change > 0.5:
                if init_rho:
                    rho *= 1.02
                else:
                    rho /= 5
                    B, D, V = B0.clone(), D_init.clone(), torch.zeros_like(V)
            else:
                if init_rho:
                    break
                rho /= 5
            prev = cur
            rho = max(min(rho, 1e6), 1e-6)                           # floor: only to keep degenerate (tiny) problems finite
            Xi = inv(rho)
            if it >= SWITCH_ITER and change / k < 0.0003:
                break
    return topk_keep(B, n_zero).t() / xn, fa, fb, it + 1


class SLR(nn.Module):
    def __init__(self, S, A, B, r):
        super().__init__()
        self.scale = LORA_ALPHA / r
        self.S = nn.Parameter(S.contiguous().clone())
        self.A, self.B = nn.Parameter((A / math.sqrt(self.scale)).contiguous()), nn.Parameter((B / math.sqrt(self.scale)).contiguous())

    def forward(self, x):
        return F.linear(x, self.S) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def dense(self):
        return self.S + self.scale * (self.B @ self.A)


def transformer_matching(block, inps, targets, kw, dev):
    block.train()
    for p in block.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(block.parameters(), lr=TM_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TM_EPOCHS, eta_min=TM_LR / 5)
    slr = [m for m in block.modules() if isinstance(m, SLR)]
    losses = []
    with torch.enable_grad():
        for ep in range(TM_EPOCHS):
            tot = 0.0
            for x, y in zip(torch.split(inps, TM_CHUNK), torch.split(targets, TM_CHUNK)):
                with torch.set_grad_enabled(ep > 0):
                    out = block(x.to(dev).float(), **kw)
                    out = out[0] if isinstance(out, tuple) else out
                    loss = (out - y.to(dev).float()).pow(2).sum()
                if ep > 0:                                           # official: first epoch is evaluated only
                    opt.zero_grad()
                    loss.backward()
                    for m in slr:
                        m.S.grad.mul_(m.S != 0)
                    opt.step()
                tot += loss.item()
            sched.step()
            losses.append(tot)
    return losses


@torch.no_grad()
def prune_model(model, windows, T):
    ratio = T["sparsity"]
    sparsity = ratio + RANK_RATIO - ratio * RANK_RATIO
    stored = total = 0
    as_float = lambda v: v.float() if torch.is_tensor(v) and v.is_floating_point() else tuple(map(as_float, v)) if isinstance(v, (tuple, list)) else v  # noqa: E731

    def layer_fn(i, layer, L):
        nonlocal stored, total
        dev = next(layer.parameters()).device
        block = copy.deepcopy(layer).float()
        info, cache = [], {}
        for name, lin in L["linears"].items():
            gram = L["stats"][name].pop("gram")
            leaf = name.split(".")[-1]
            key = "attn" if leaf in ("q_proj", "k_proj", "v_proj") else "mlp" if leaf in ("up_proj", "gate_proj") else leaf
            if key not in cache:
                cache.clear()
                cache[key] = spectra(2 * gram)
            do, di = lin.weight.shape
            r = math.floor(RANK_RATIO * (1 - ratio) * (do * di) / (do + di))
            S, A, B, it = threebasil(lin.weight.data.float(), cache[key], sparsity, r)
            parent, _, child = name.rpartition(".")
            setattr(block.get_submodule(parent), child, SLR(S, A, B, r))
            info.append(it)
            stored, total = stored + int((S != 0).sum()) + r * (do + di), total + do * di
            del gram, S, A, B
        cache.clear()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        kw = {k: as_float(v) for k, v in L["kw"].items()}
        ls = transformer_matching(block, L["inps"], L["outs_densew"], kw, dev)
        for name, lin in L["linears"].items():
            lin.weight.data.copy_(block.get_submodule(name).dense().to(lin.weight.dtype))
        for norm in ("input_layernorm", "post_attention_layernorm"):
            t = getattr(layer, norm).weight
            t.data.copy_(getattr(block, norm).weight.data.to(t.dtype))
        T["log"](f"3basil layer {i}: ADMM iterations {info}, TM loss {ls[0]:.4g} -> {ls[-1]:.4g}")

    T["seq_loop"](model, windows, layer_fn, needs=("sqnorm", "gram"))
    return {"param_ratio": stored / total}
