"""ISC + mixed sparsity (MixGPT): SparseGPT with the Improved Saliency Criterion and a per-matrix sparsity ranked by Hessian-trace sensitivity.

Paper : Shao, Liu, Qian, "One-Shot Sensitivity-Aware Mixed Sparsity Pruning for Large Language Models", ICASSP 2024, arXiv 2310.09499
        (Eq. 5 ISC, Eqs. 6-7 sensitivity, Algorithm 1).
Code  : github.com/talkking/MixGPT @ 83ab44899cb4, llama.py --sparsity 0.5 --sparsity_way weight-level (llama.py 60-290, 462-503),
        sparsegpt.py fasterprune (67-175), Myhessian.py (Hutchinson trace), sensitivity/llama7B.py (precomputed traces).

Exact rule:
  1. Sensitivity of every weight of the decoder blocks: |v_w^T (H v)_w| with H the Hessian of the next-token cross entropy w.r.t. ALL
     parameters (embedding, norms, head included), v Rademacher (Myhessian.py 88-125; llama.py calls trace(maxIter=1) on one calibration
     window, 248-257), fp32, not divided by the size (average_by_param_size = False).
  2. Allocation (get_weight_sparsity 178-183; get_sensitivity 467-490): rank = bisect_left among the sorted sensitivities of all ".weight"s
     of the blocks, the 2 RMS norms of every block INCLUDED (llama.py 481-483; 288 entries for LLaMA-7B, not 224);
     density = 0.4 + rank * (2 (1 - S) - 0.8) / (count - 1), sparsity = 1 - density, i.e. in [0.4, 0.6] at S = 0.5.
  3. SparseGPT with that sparsity per matrix: Hessian H = 2/N sum_windows X^T X, 1 % damping, blocks of 128 columns; mask of a block =
     lowest ISC = w^2 * (H_jj + 1 / U_jj), H damped, U = upper Cholesky factor of H^-1 (sparsegpt.py 112-113, 119), threshold
     sort[int(numel * s)] with <=; then the usual OBS column updates (128-157). All 7 linears of a block from one pass (true_sequential off).
     Code versus paper: Eq. 5 has 1/[H^-1]_jj, the code 1/U_jj (and the result depends on the 2/N scale of H); the code decides.

Defaults: half-width 0.1 (paper Sec. 2.3.2; lower_bound 0.4, llama.py:180), percdamp 0.01, blocksize 128 (402-415), 128 C4 windows.
"weight-level" is the paper's Algorithm 1 and the "Mixed" row of Table 1.
Paper, LLaMA-7B "50 %": mixed + ISC 6.76, uniform + ISC 7.11. CAUTION: with the released sensitivity/llama7B.py the allocation prunes only
47.8 % of the decoder weights (mean over parameters; computed from the released numbers), so the paper's mixed rows are probably not
at 50 %. This port shifts all sparsities by one constant to prune exactly 50 %.
"""
import bisect
import math

import torch
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

NAME = "isc_mixed"
NEEDS = ()
N_PROBES, N_WINDOWS, SEED = 1, 1, 0                 # official: trace(maxIter=1) on the first calibration window
LOWER, PERCDAMP, BLOCKSIZE = 0.4, 0.01, 128
VRAM = "40G"
TIMEOUT = "6h"

DEVIATIONS = """
1. Overall sparsity: one constant is added to all per-matrix sparsities so that the parameter-weighted mean is the target; the official
   allocation does not control it (cost["official_overall_sparsity"] = its value before the shift).
2. Sensitivities are recomputed (first C4-train calibration window, one Rademacher probe, seed 0) instead of loading the released table
   sensitivity/llama7B.py (llama.py as released even imports the 13B table). That table is also a one-probe estimate (all 291 entries
   are exact fp32 values, which np.mean over several probes would not give), but its calibration windows and random seed are unknown.
   The port is the same estimator with another draw (per-parameter seeded torch generators instead of the global RNG); a one-probe
   estimate is noisy, so ranks and per-matrix sparsities differ from those of the paper's run.
3. Hessian-vector product computed block by block in fp32 (forward tangent by the double-vjp trick, then a reverse sweep with tangents)
   instead of one backward(create_graph=True) over the whole model; the same exact quantity with one block's graph in memory. Attention
   runs on the SDPA math kernel (it is twice differentiable).
4. Pruning runs on the linear's GPU with the harness's sequential loop; same solver as the official fasterprune (no quantizer).
   N:M: official branch uses the OBS score without ISC and is not ported.
"""


# ------------------------------------------------------------------ Hutchinson traces (Myhessian.py), block by block
def _rademacher(params, seed):
    out = {}
    for k, (n, p) in enumerate(params.items()):
        g = torch.Generator(device=p.device).manual_seed(1_000_003 * seed + k)
        out[n] = torch.randint(0, 2, p.shape, generator=g, device=p.device).to(p.dtype) * 2 - 1
    return out


def _hvp_traces(model, ids, probe, device):
    """{(block, parameter name): v^T (H v)} for one window and one probe; H = Hessian of the cross entropy w.r.t. all parameters."""
    layers = model.model.layers
    L = len(layers)
    seed = lambda b: SEED * 1_000_000 + probe * 1000 + b
    fp32 = lambda mod: {n: p.detach().float() for n, p in mod.named_parameters()}
    tup = lambda o: o[0] if isinstance(o, tuple) else o
    dot = lambda A, B: sum((a * b).sum() for a, b in zip(A, B))
    ids = ids.to(device)
    E = fp32(model.model.embed_tokens)
    h = torch.nn.functional.embedding(ids, E["weight"])
    dh = torch.nn.functional.embedding(ids, _rademacher(E, seed(L))["weight"])
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    rope = model.model.rotary_emb(h, pos)
    kw = dict(attention_mask=None, position_ids=pos, use_cache=False, position_embeddings=rope)
    hs, dhs = [h], [dh]
    with sdpa_kernel([SDPBackend.MATH]), torch.enable_grad():
        for i, layer in enumerate(layers):                              # forward: h_{i+1} and its tangent along (V, dh)
            P = {n: p.requires_grad_(True) for n, p in fp32(layer).items()}
            V = _rademacher(P, seed(i))
            x = hs[-1].detach().requires_grad_(True)
            out = tup(functional_call(layer, P, (x,), kw))
            u = torch.zeros_like(out, requires_grad=True)
            g = torch.autograd.grad(out, [x, *P.values()], grad_outputs=u, create_graph=True)
            t = torch.autograd.grad(dot(g, [dhs[-1], *V.values()]), u)[0]
            hs.append(out.detach()), dhs.append(t.detach())
            del P, V, x, out, u, g, t
        norm, head = fp32(model.model.norm), fp32(model.lm_head)        # loss = CE(lm_head(norm(h)))
        th = {"n": norm["weight"].requires_grad_(True), "h": head["weight"].requires_grad_(True)}
        V = _rademacher(th, seed(L + 1))
        x = hs[-1].detach().requires_grad_(True)
        z = functional_call(model.model.norm, {"weight": th["n"]}, (x,))
        logits = torch.nn.functional.linear(z, th["h"])[:, :-1]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        g = torch.autograd.grad(loss, [x, *th.values()], create_graph=True)
        dct = torch.autograd.grad(dot(g, [dhs[-1], *V.values()]), x)[0].detach()
        ct = g[0].detach()
        del th, V, x, z, logits, loss, g
        res = {}
        for i in range(L - 1, -1, -1):                                  # reverse: cotangent, its tangent, and (H v) of the block
            P = {n: p.requires_grad_(True) for n, p in fp32(layers[i]).items()}
            V = _rademacher(P, seed(i))
            x = hs[i].detach().requires_grad_(True)
            out = tup(functional_call(layers[i], P, (x,), kw))
            g = torch.autograd.grad(out, [x, *P.values()], grad_outputs=ct, create_graph=True)
            s = dot(g, [dhs[i], *V.values()]) + (dct * out).sum()
            Hv = torch.autograd.grad(s, [x, *P.values()])
            for (n, v), q in zip(V.items(), Hv[1:]):
                res[i, n] = (v * q).sum().item()
            ct, dct = g[0].detach(), Hv[0].detach()
            del P, V, x, out, g, s, Hv
    return res


def sensitivities(model, windows, device):
    """|mean over probes of v^T H v| with H averaged over the windows, for every '.weight' of the blocks."""
    acc = {}
    for probe in range(N_PROBES):
        for w in windows[:N_WINDOWS]:
            for k, t in _hvp_traces(model, w, probe, device).items():
                acc[k] = acc.get(k, 0.0) + t / (N_PROBES * len(windows[:N_WINDOWS]))
    return {k: abs(v) for k, v in acc.items() if k[1].endswith(".weight")}


# ------------------------------------------------------------------ SparseGPT with ISC (sparsegpt.py fasterprune)
def _hinit(cols, device):
    return (torch.zeros((cols, cols), device=device), 0)


def _hupdate(state, x):
    H, n = state
    H *= n / (n + 1)
    n += 1
    x = math.sqrt(2 / n) * x.t()
    H += x.matmul(x.t())
    return (H, n)


def isc_prune(lin, H, sparsity):
    dev, W = lin.weight.device, lin.weight.data.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    idx = torch.arange(cols, device=dev)
    H[idx, idx] += PERCDAMP * torch.mean(torch.diag(H))
    Hdiag = torch.diag(H).clone()                                        # the official self.H: dead-fixed and damped
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, cols, BLOCKSIZE):
        i2 = min(i1 + BLOCKSIZE, cols)
        W1 = W[:, i1:i2].clone()
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        isc = W1 ** 2 * (Hdiag[i1:i2].reshape(1, -1) + 1.0 / torch.diag(Hinv1).reshape(1, -1))
        thresh = torch.sort(isc.flatten())[0][int(isc.numel() * sparsity)]
        mask1 = isc <= thresh
        for i in range(i2 - i1):
            w, d = W1[:, i], Hinv1[i, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    lin.weight.data.copy_(W.to(lin.weight.dtype))


def prune_model(model, windows, T):
    core, S = T["core"], T["sparsity"]
    torch.backends.cuda.matmul.allow_tf32 = False
    sen = sensitivities(model, windows, T["device"])
    ranked = sorted(sen.values())
    upper = 2 * (1 - S) - LOWER
    sp, num = {}, {}
    for i, layer in enumerate(model.model.layers):
        for n, lin in core.find_linears(layer).items():
            rank = bisect.bisect_left(ranked, sen[i, n + ".weight"])
            sp[i, n] = 1 - (LOWER + rank * (upper - LOWER) / (len(ranked) - 1))
            num[i, n] = lin.weight.numel()
    overall = sum(sp[k] * num[k] for k in sp) / sum(num.values())
    T["log"](f"ISC: official allocation would prune {overall:.4f}; shifting every matrix by {S - overall:+.4f}")
    sp = {k: v + S - overall for k, v in sp.items()}

    def layer_fn(i, layer, L):
        for n, lin in L["linears"].items():
            isc_prune(lin, L["stats"][n]["hessian"], sp[i, n])
            L["stats"][n]["hessian"] = None

    T["seq_loop"](model, windows, layer_fn, needs=("sqnorm",), extra={"hessian": (_hinit, _hupdate, lambda s, t, w: s[0])})
    return {"official_overall_sparsity": overall, "matrix_sparsity": [sp[k] for k in sp],
            "sensitivity": [sen[i, n + ".weight"] for i, n in sp]}
