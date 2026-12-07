"""MaskPro: learn a 2:4 mask with a forward-only policy gradient on per-weight categorical logits (loss residual + moving average).

Paper : Sun et al., "MaskPro: Linear-Space Probabilistic Learning for Strict (N:M)-Sparsity on LLMs", arXiv 2506.12876 (ICLR 2026
        according to the repository's README).
Code  : github.com/woodenchild95/Maskpro @ 347168c58799 (papers/MaskPro/code; file:line below are relative to it).

Rule (W frozen; a group = 4 consecutive inputs of a row):
  init        m0 = mask of a SparseGPT 2:4 model (README "Training", get_mask.py: weight != 0), logits pi = 10 * m0 (wrapper.py:57)
  one step    mini-batch xi of 32 sequences of 128 tokens, unshuffled order (train.py:109, batchsize 32, sqlen 128):
              f = loss(m_t * W, xi) (forward only);  r = f - f(m0 * W, xi) (pre-computed, inference_loss.py)  (paper Sec. 3.3 "loss residual")
              delta = 0.99 delta + 0.01 r                                                                       (train.py:148)
              p = clamp(softmax(pi), 1e-8, 1);  R = 1 / sum_j m_j / (1 - p_j + 1e-8)
              g = m / p + R m / ((1 - p)^2 + 1e-8);  grad = p (g - <g, p>)                                       (train.py:150-162)
              pi <- pi - lr (r - delta) grad, lr 50                                                           (train.py:164)
              m_{t+1} ~ 2 of 4 sampled without replacement with probabilities p (wrapper.py:7-18)
  result      the 2 largest pi of every group (wrapper.py:20-31), applied to the original weights.
  budget      512 sequences, batch 32, 625 epochs = 10,000 steps (README: train.py --dataset_size 512 --batchsize 32 --lr 50
              --logits 10 --epoch 625). The official budget is kept: it is forward-only on 4096 tokens per step.
Order inside train.py: the first step evaluates m0 itself (r = 0), the update uses the mask that produced the loss, then re-samples.
"""
import math
import time

import torch
import torch.nn.functional as F

NAME = "maskpro"
PATTERN = "2:4"
KIND = "sparse"
VRAM = "54G"
TIMEOUT = "10h"

LR, LOGITS, ALPHA = 50.0, 10.0, 0.99          # README command, paper Table "Hyperparameters selections" (LLaMA-2-7B row)
STEPS, SAMPLES, BATCH, SQLEN = 10000, 512, 32, 128
TEST_STEPS = 64                               # only with the CPU / smoke test model

DEVIATIONS = """
1. Data: official = the first 128 tokens (BOS included) of the first 512 long-enough documents of C4-train shard 00000; here
   512 non-overlapping 128-token chunks made of the first 4 chunks of each of the harness's 128 C4-train windows, because only those windows
   may be read. They are random crops, so the chunks are mid-document and have no BOS; none is prepended, to keep the harness's token stream.
   A batch of 32 holds 4 consecutive chunks of 8 windows (official: 32 documents). Same number of tokens (65,536), so this is not a
   data-budget reduction; the paper itself reports MaskPro at 1-512 samples.
2. m0 comes from the SparseGPT 2:4 solver below (fasterprune with weight update, percdamp 0.01, block 128, the 128 C4 windows), run
   here instead of from a saved checkpoint; the README allows SparseGPT / Wanda. The 'm0 * W' model uses the ORIGINAL weights, as officially.
   The mask is Q != 0 of the fp32 solver output (get_mask.py: weight != 0 of the saved fp16 model), and a group with fewer than 2 nonzeros
   (dead inputs) is completed to exactly 2, so that m0 is a valid 2:4 mask; differs only for dead inputs and fp16 underflow.
3. Sampling: torch.multinomial(p, 2, replacement=False) on 1.6e9 groups is replaced by the identical law arg-top-2 of p / Exp(1)
   (exponential race, which is also torch's own method), selected by pairwise comparisons instead of a sort. Different random numbers.
4. Update rule and dtypes are those of train.py (logits fp32, model fp16).
5. LLaMA-1-7B instead of LLaMA-2-7B (its hyper-parameters are used unchanged). The paper selects lr from {25, 50, 100, 200} per model; we
   take the README's 50. The paper gives no 2:4 WikiText value for LLaMA-1-7B; its main 2:4 table has a Wiki. perplexity column for
   LLaMA-2-7B (dense 8.71, SparseGPT 21.07, MaskPro 17.17; masks applied to the original weights).
6. Numerical guards: a non-finite loss or non-finite SparseGPT weights stop the run (official: none).
Not a deviation: train.py:67 passes the string args.targets[0] ('.0.') to mask_wrapper, whose `any(target in prefix for target in targets)`
then iterates over its characters; '.' is in every layer name, so the official run trains all decoder linears, as here.
"""


def top2(x):
    """(n, 4) -> bool mask of the two largest per row; exact, ties to the lower index."""
    a, b, c, d = x.unbind(1)
    ab, ac, ad, bc, bd, cd = a >= b, a >= c, a >= d, b >= c, b >= d, c >= d
    u = lambda t: t.to(torch.uint8)
    beat = (3 - u(ab) - u(ac) - u(ad), 2 + u(ab) - u(bc) - u(bd), 1 + u(ac) + u(bc) - u(cd), u(ad) + u(bd) + u(cd))   # entries above it
    return torch.stack([t < 2 for t in beat], 1)


def sample_mask(p, gen):
    return top2(p / torch.empty_like(p).exponential_(generator=gen).clamp_(min=1e-30))


def sparsegpt_24(W, gram, percdamp=0.01, blocksize=128):
    """fasterprune of IST-DASLab/sparsegpt for 2:4; returns the pruned weights (fp32)."""
    W, H = W.float().clone(), 2 * gram
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H.diagonal().add_(percdamp * torch.mean(torch.diag(H)))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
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
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W


def initial_masks(model, windows, T):
    """Sequential SparseGPT 2:4; returns {linear: mask} and restores the dense weights."""
    masks, dense = {}, {}

    def layer_fn(i, layer, L):
        for n, lin in L["linears"].items():
            dense[lin] = lin.weight.data.cpu().clone()
            Q = sparsegpt_24(lin.weight.data, L["stats"][n]["gram"])
            if not torch.isfinite(Q).all():
                raise RuntimeError(f"SparseGPT init: non-finite weights in layer {i} {n}")
            lin.weight.data.copy_(Q)
            mask = Q.view(-1, 4) != 0
            few = mask.sum(1) < 2                                    # dead inputs: complete to exactly 2 kept
            if few.any():
                mask[few] = top2(mask[few].float())
            masks[lin] = mask.cpu()
    T["seq_loop"](model, windows, layer_fn, needs=("gram",))
    for lin, w in dense.items():
        lin.weight.data.copy_(w)
    return masks


@torch.no_grad()
def prune_model(model, windows, T):
    if (T["prune_n"], T["prune_m"]) != (2, 4):
        raise ValueError("this port covers the paper's 2:4 setting")
    torch.backends.cuda.matmul.allow_tf32 = False
    dev, log, t0 = T["device"], T["log"], time.time()
    slots = [[lin, m.to(lin.weight.device), None] for lin, m in initial_masks(model, windows, T).items()]
    log(f"MaskPro: SparseGPT initial mask {time.time() - t0:.0f}s")
    ids = torch.cat(windows, 0)
    sq = min(SQLEN, ids.shape[1] // 4)                               # 128; 8 on the test model
    per = math.ceil(SAMPLES / len(windows)) if not T["fake"] else 4  # 4 chunks per window
    chunks = ids[:, :per * sq].reshape(-1, sq)[:SAMPLES]
    batches = [b.to(dev) for b in chunks.split(min(BATCH, chunks.shape[0]))]
    batches = [b for b in batches if b.shape[0] == batches[0].shape[0]]
    for s in slots:
        s[2] = s[1].float().mul_(LOGITS)
        lin = s[0]
        lin.forward = (lambda x, s=s, lin=lin: F.linear(x, lin.weight * s[1].view_as(lin.weight).to(lin.weight.dtype), lin.bias))
    gens = {}
    try:
        f = lambda b: model(b, labels=b, use_cache=False).loss.item()
        vanilla = [f(b) for b in batches]                           # f(m0 * W, xi), inference_loss.py
        delta, first, hist = 0.0, None, []
        steps = TEST_STEPS if T["fake"] else STEPS
        for k in range(steps):
            loss, v = f(batches[k % len(batches)]), vanilla[k % len(batches)]
            if not math.isfinite(loss):
                raise RuntimeError(f"MaskPro: non-finite loss at step {k}")
            r = loss - v
            delta = delta * ALPHA + r * (1 - ALPHA)
            for s in slots:
                m, pi = s[1].float(), s[2]
                p = torch.softmax(pi, dim=1).clamp_(min=1e-8, max=1.0)
                R = 1 / (m / (1 - p + 1e-8)).sum(1, keepdim=True)
                g = m / p + R * m / ((1 - p) ** 2 + 1e-8)
                pi -= LR * (r - delta) * p * (g - (g * p).sum(1, keepdim=True))
                p = torch.softmax(pi, dim=1).clamp_(min=1e-8, max=1.0)
                gen = gens.setdefault(pi.device, torch.Generator(pi.device).manual_seed(0))
                s[1] = sample_mask(p, gen)
            hist.append(r)
            if k % 200 == 0 or k == steps - 1:
                log(f"MaskPro step {k} loss {loss:.4f} (m0 {v:.4f}) delta {delta:+.5f} {time.time() - t0:.0f}s")
            if T["progress"] and (k % 50 == 49 or k == steps - 1):
                T["progress"](k + 1, steps)
    finally:
        for s in slots:
            s[0].__dict__.pop("forward", None)
    for lin, _, pi in slots:
        lin.weight.data *= top2(pi).view_as(lin.weight).to(lin.weight.dtype)
    return {"train_steps": steps, "loss_residual_last100": sum(hist[-100:]) / len(hist[-100:])}
