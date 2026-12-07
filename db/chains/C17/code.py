"""ARMOR: W ~ A (S) B with block-diagonal A, B and a 2:4 sparse core S, optimised against the diagonal-Hessian proxy loss.

Paper : Liu et al., "ARMOR: High-Performance Semi-Structured Pruning via Adaptive Matrix Factorization", ICLR 2026, arXiv 2510.05528
Code  : github.com/LawrenceRLiu/ARMOR @ 31a471346204, src/ARMOR_compress.py (BlockCompressLearnable 31-127, sparse_core_step 164-368,
        ARMOR_sparse_ 458-608), src/sparse_compress.py sparsify (NoWag-P start), src/utils/normalizer.py, src/utils/compress.py 38-49,
        config/compress/{ARMOR,prune}.yaml, scripts/replicate/compress_llama2.bash, scripts/compress/ARMOR.bash

Exact rule, every decoder linear independently, from statistics of the DENSE model (generate.py runs one dense forward; not sequential):
  h        hessianDiag = 2 * mean over tokens of x_j^2; non-positive entries replaced by the mean of the valid ones
  scale    W_n = W / c / r, c = column norms + 1e-5, r = row norms of W/c + 1e-5 (norm_order [0,1], p 2, eps 1e-5)
  start    A = B = I; per 4 consecutive inputs keep the 2 largest W_n^2 h (2:4); core values X = W_n on the mask
  loss     mean((A (X*M) B - W_n)^2 h) / mean(W_n^2 h)
  loop     n_iters times: (a) one Adam step (lr 1e-4) on A, B, X jointly; (b) one sparse-core step: in every (A-block, B-block) pair
           draw one 4-group with probability proportional to the L1 norm of dloss/dS over the group ("gradient_all_random"); among the 6
           choices of 2 positions minimise -f^T (B_g B_g^T + 1e-9 I)^-1 f, f = B_g R_rem^T a (R_rem = A S B - W_n with that group removed,
           B_g and R_rem scaled by sqrt h); set mask and values -(B_g B_g^T)^-1 f / (|a|^2 + 1e-8)
  stop     patience 100 iterations without a relative (1e-6) and absolute (1e-8) decrease of the loss
  write    c r * (A S B); stored = 50 % core + (do + di) * block per matrix (about 54.9 % for a 7B LLaMA; cost["param_ratio"])
Hyperparameters: block size 128, 2:4, lr 1e-4 (compress_llama2.bash, ARMOR.yaml, paper App. experimental details); patience/rtol/atol ARMOR.yaml.
Every block pair is updated at once in (b), which is exact: the pairs do not interact.
"""
import math

import torch

DEVIATIONS = """
1. N_ITERS = 10000 instead of 20000 (compress_llama2.bash, paper); 20000 would not fit the ~6 H100-hour budget (estimate, not measured: 5-9 h for
   10000 iterations on an unloaded card, twice that for 20000; a shared card is slower). The repo's own ARMOR.bash default is 5000 and the paper reports that most of the loss reduction happens in the first 2500 iterations.
2. Gradients written in closed form and the sparse-core step done with rank-one updates per block pair (same update as the official autograd +
   recomputed reconstructions, checked against them; about 3x less work). The loss for the patience test is read in the next forward pass
   (same parameters, same value).
3. Calibration: harness 128 C4 windows of 2048 tokens; official: 128 SlimPajama samples of 4096 tokens (paper Tab.: minimally sensitive).
4. Block size = gcd(128, dimension) so the tiny test model works; 128 for every LLaMA-7B dimension.
5. Product written in fp16 (official: factors in the model dtype), so the harness's zero count, N:M check and storage fields describe a dense matrix;
   only cost["param_ratio"] carries the compression. The paper evaluates WikiText-2 and C4 at 4096 tokens; the harness uses 2048.
6. N:M only: unstructured ARMOR (paper's extension table, continuous step only) is not the native method and not run here.
7. h summed in float64 and divided once; hessianDiag_mean_logging keeps a running float32 mean (same estimator 2 * mean x^2, rounding differs).
8. Run on LLaMA-1-7B; the paper reports Llama-2/3 and Qwen only, so there is no paper value to check against. Same dimensions as Llama-2-7B:
   block 128 and its 4.94 % overhead carry over."""
NAME = "armor-2to4"
KIND = "factorized"
PATTERN = "2:4"
VRAM = "34G"
TIMEOUT = "30h"                                                # 48 ms per iteration on average; no checkpoint, shared cards are 2-3x slower
N_ITERS, LR, BLOCK, PATIENCE, RTOL, ATOL, EPS = 10000, 1e-4, 128, 100, 1e-6, 1e-8, 1e-8


def lmul(A, M):                                   # block-diagonal A (nA, b, b) times M (d, m)
    return torch.bmm(A, M.reshape(A.shape[0], A.shape[1], -1)).reshape(M.shape)


def rmul(M, B):                                   # M (m, d) times block-diagonal B (nB, b, b)
    m = M.reshape(M.shape[0], B.shape[0], B.shape[1]).transpose(0, 1)
    return torch.bmm(m, B).transpose(0, 1).reshape(M.shape)


def blocks(M, ba, bb):                            # (d_out, d_in) -> (nA * nB, ba, bb), row-major over the block pairs
    nA, nB = M.shape[0] // ba, M.shape[1] // bb
    return M.reshape(nA, ba, nB, bb).transpose(1, 2).reshape(nA * nB, ba, bb)


def gradients(A, B, S, R, h, scale):
    """dloss/dA, dloss/dB, dloss/dS for loss = mean(R^2 h) / scale, R = A S B - W."""
    nA, ba, nB, bb = A.shape[0], A.shape[1], B.shape[0], B.shape[1]
    SB = rmul(S, B)
    G = R * h * (2 / (R.numel() * scale))
    gA = torch.bmm(G.reshape(nA, ba, -1), SB.reshape(nA, ba, -1).transpose(1, 2))
    AtG = lmul(A.transpose(1, 2), G)
    sp = S.reshape(S.shape[0], nB, bb).permute(1, 2, 0)                              # (nB, bb, d_out)
    gB = torch.bmm(sp, AtG.reshape(S.shape[0], nB, bb).transpose(0, 1))
    return gA, gB, rmul(AtG, B.transpose(1, 2))


def core_step(A, B, X, M, W, h, scale, combos, gen):
    nA, ba, nB, bb = A.shape[0], A.shape[1], B.shape[0], B.shape[1]
    S = X * M
    R = lmul(A, rmul(S, B)) - W
    gS = rmul(lmul(A.transpose(1, 2), R * h * (2 / (R.numel() * scale))), B.transpose(1, 2))
    gn = blocks(gS, ba, bb).reshape(nA * nB, ba * (bb // 4), 4).abs().sum(-1)        # L1 norm per group
    sel = torch.multinomial(gn, 1, generator=gen).squeeze(-1)
    t = torch.arange(nA * nB, device=W.device)
    j, k = t // nB, t % nB
    row, col = sel // (bb // 4), (sel % (bb // 4)) * 4                               # inside the block pair
    four = torch.arange(4, device=W.device)
    r0 = (j * ba + row).unsqueeze(1)
    c0 = (k * bb + col).unsqueeze(1) + four
    a = A[j, :, row]                                                                 # (pairs, ba): column of A
    Bg = B[k.unsqueeze(1), col.unsqueeze(1) + four, :] * torch.sqrt(h).reshape(nB, 1, bb)[k]
    old = S[r0, c0]
    Rt_a = torch.bmm(blocks(R * torch.sqrt(h), ba, bb).transpose(1, 2), a.unsqueeze(2)).squeeze(2)
    aa = (a ** 2).sum(1, keepdim=True)
    Rt_a = Rt_a - torch.bmm(old.unsqueeze(1), Bg).squeeze(1) * aa                    # residual without the selected group
    f = torch.bmm(Bg, Rt_a.unsqueeze(2)).squeeze(2)                                  # (pairs, 4)
    Bs = Bg[:, combos, :]                                                            # (pairs, 6, 2, bb)
    gram = Bs @ Bs.transpose(-1, -2) + torch.eye(2, device=W.device) * 1e-9
    inv = torch.cholesky_inverse(torch.linalg.cholesky_ex(gram)[0])
    fs = f[:, combos].unsqueeze(-1)
    sol = inv @ fs
    best = (-(fs * sol).sum((-1, -2))).argmin(1)
    val = -sol[t, best].squeeze(-1) / (aa + EPS)
    M[r0, c0] = False
    c1 = (k * bb + col).unsqueeze(1) + combos[best]
    M[r0, c1] = True
    X[r0, c1] = val


def armor(W0, hdiag, seed):
    do, di = W0.shape
    h = hdiag.clone()
    ok = torch.isfinite(h) & (h > 0)
    h[~ok] = h[ok].mean()
    c = W0.norm(dim=0) + 1e-5
    W = W0 / c
    r = (W.norm(dim=1) + 1e-5).unsqueeze(1)
    W = W / r
    top = torch.argsort((W ** 2 * h).reshape(-1, 4), dim=1, descending=True)[:, :2]
    M = torch.zeros(do * di // 4, 4, dtype=torch.bool, device=W.device).scatter_(1, top, True).reshape(do, di)
    ba, bb = math.gcd(BLOCK, do), math.gcd(BLOCK, di)
    A = torch.eye(ba, device=W.device).repeat(do // ba, 1, 1).requires_grad_()
    B = torch.eye(bb, device=W.device).repeat(di // bb, 1, 1).requires_grad_()
    X = (W * M).requires_grad_()
    opt = torch.optim.Adam([A, B, X], lr=LR)
    combos = torch.combinations(torch.arange(4, device=W.device), r=2)
    gen = torch.Generator(device=W.device).manual_seed(seed)
    scale = (W ** 2 * h).mean().item()
    prev, patience, it = None, PATIENCE, 0
    for it in range(N_ITERS + 1):
        S = X.data * M
        R = lmul(A.data, rmul(S, B.data)) - W
        loss = ((R ** 2 * h).mean() / scale).item()
        if prev is not None:
            if loss > (1 - RTOL) * prev or loss > prev - ATOL:
                patience -= 1
            else:
                patience = PATIENCE
            if patience == 0:
                break
        prev = loss
        if it == N_ITERS:
            break
        A.grad, B.grad, gS = gradients(A.data, B.data, S, R, h, scale)
        X.grad = gS * M
        opt.step()
        core_step(A.data, B.data, X.data, M, W, h, scale, combos, gen)
    out = lmul(A.data, rmul(X.data * M, B.data)) * r * c
    return out, int(M.sum()) + A.numel() + B.numel(), loss, it


@torch.no_grad()
def prune_model(model, windows, T):
    core = T["core"]
    layers = model.model.layers
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs = core._like(inps)
    stored = total = 0
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        lins = core.find_linears(layer)
        acc = {n: [torch.zeros(m.in_features, device=m.weight.device, dtype=torch.float64), 0] for n, m in lins.items()}

        def hook(n):
            def f(m, args, o):
                x = args[0].reshape(-1, args[0].shape[-1]).float()
                acc[n][0] += (x ** 2).sum(0)
                acc[n][1] += x.shape[0]
            return f

        hs = [m.register_forward_hook(hook(n)) for n, m in lins.items()]
        core.run_layer(layer, inps, outs, kwd)                  # dense outputs feed the next layer: the statistics are those of the dense model
        for q in hs:
            q.remove()
        for n, lin in lins.items():
            W = lin.weight.data
            new, nnz, loss, it = armor(W.float(), (2 * acc[n][0] / acc[n][1]).float(), seed=0)
            W.copy_(new.to(W.dtype))
            stored, total = stored + nnz, total + W.numel()
            T["log"](f"armor layer {i} {n}: proxy loss {loss:.4f} after {it} iterations")
        inps, outs = outs, inps
        if T["progress"]:
            T["progress"](i + 1, len(layers))
    return {"param_ratio": stored / total}
