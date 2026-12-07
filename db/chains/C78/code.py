"""RobOP-ALPS: ALPS (ADMM + PCG layer-wise reconstruction) on a robustified Hessian XtX + R(gamma, XtX); gamma picked on C4-train.

Paper : Afriat, Hazimeh, Paparas, Mazumder, "A Robust Optimization Guided Pruning Framework for Vision and Large Language
        Models", ICML 2026 (PMLR 306), no arXiv version -> removed/RobOP/RobOP.pdf, paper_text.txt.
Code  : github.com/mazumder-lab/RobOP @ e4e394c1fa50 (code_manifest.csv) -> removed/RobOP/code/RobOP-ALPS
        (robop_alps.py llama_sequential / main, utils_alps.py ALPS_prune.compute_damp / ALPS_admm / cg_batch).
        u = utils_alps.py, r = robop_alps.py, e = utils_evaluations.py, d = datautils.py (line numbers of those files).

Rule. Per decoder linear, layer-wise reconstruction  min ||X W^T - X What^T||_F^2  s.t. ||What||_0 <= k  with the uncertain
Hessian XtX = sum over the N = 128 x 2048 calibration tokens of x x^T (u:78, fp32, type_H 32 = README / r:229 default) replaced
by its robust counterpart (paper Thm. 3.1 / Cor. 3.5 / Thm. 3.8): min_d max_{Delta in U} d^T (XtX + Delta) d = d^T (XtX + R) d,
  baseline  R = gamma mean(diag XtX) I                   (plain ALPS, gamma fixed to 0.01)          u:83-84
  cte       R = gamma I                                  (||Delta||_F <= gamma, Problem (5) -> (6))  u:87-88
  trace     R = gamma Tr(XtX) / sqrt(N) I                (||Delta||_F <= gamma Tr/sqrt N, (11) -> (12))  u:85-86   <- PORTED
  eigh      R = gamma U diag(sqrt(xi_j Tr(XtX)) / sqrt N) U^T, XtX = U diag(xi) U^T  (|mu_j| <= ..., (15) -> (16), (17))  u:89-93
The rest is ALPS_admm unchanged (u:121-308), i.e. the solver of algorithms/ALPS/code.py line for line:
  x_norm = sqrt(diag) + 1e-8, XtX <- XtX / x_norm / x_norm^T, B = (W x_norm)^T, YtX = (W x_norm) XtX; rho0 = 0.1 (r:137);
  ADMM max_iter 300, update_iter 3, switch_iter 30, support-change rho schedule 1.3 / 1.2 / 1.1 / 5, rho <= 1e6 (u:99, 182-259);
  final top-k by B^2 over the whole matrix (k = round((1 - sp) numel) kept, u:159); PCG on the support, rtol 1e-4, 10 it (u:288-289);
  W = B^T / x_norm (u:308). Driver r:93-161: all 7 linears of a block get their statistics from one forward of the still-dense
  block (on pruned-stream inputs), are pruned, then the block is rerun -> T["seq_loop"].

Choice of gamma (paper Sec. 4.2 "Tuning of uncertainty size"): grid {1e-7, 5e-7, ..., 5e-1, 1, 5}; for each gamma the whole model
is pruned and the gamma with the lowest perplexity on 1024 extra C4 samples is kept. The released script runs one gamma per call
(r:214 --gamma, README --nsamples_val 1024) and stores val_ppl_c4_1024; that validation set is C4 TRAIN: e:33-39 draw
nsamples + nsamples_val = 1152 windows with d:54-75 (shard c4-train.00000-of-01024, random.seed(seed), document > seqlen tokens,
random crop) and evaluate windows 128..1151, windows 0..127 being the calibration set (r:294-305). Here: the same draw through
T["core"].c4_calibration (the harness's Wanda get_c4 = d:54-75) with 1152 windows, windows 128..1151, perplexity = mean token NLL
per window (e:150-176 = core.perplexity). The first 128 windows of that draw are checked against the harness's calibration windows.
No WikiText-2 and no C4 validation text is read.

Which uncertainty set: the paper reports all three (Table 2, Llama-3.1-8B and Llama-2-13b-hf, 60/70/80 %) and picks none. We port
"trace" (gamma Tr(XX^T)/sqrt(N) I): the set of the main-text gamma study (Fig. 3) and of the "up to 10 WikiText2 points" headline
(Llama-3.1-8B 80 %: 113.18 -> 103.44, Table 2a), the one Sec. 3.3 ties to ALPS's own dampening, and free to compute (eigh is tied on
perplexity; Table 2 differences between trace / eigh / cte are within the standard errors). UNCERTAINTY_SET switches to cte / eigh;
"baseline" with GAMMA = 0.01 is plain ALPS and gives bit-identical weights to algorithms/ALPS/code.py (checked on random data).

Paper numbers: no LLaMA-1 and no 50 % result. Closest: Llama-2-13b-hf 60 %, WikiText-2 7.55 +- 0.05 (trace, gamma 5e-3) vs ALPS 7.62
(Table 2b; gamma from Table 7); Llama-3.1-8B 60 %: 14.03 (trace, gamma 5e-5) vs 13.94. Best gamma (Table 7) varies from 5e-7 to 5e-3
across models and sparsities, so no reported value transfers to LLaMA-7B 50 %: the grid search is run.
"""
import math
import time

import numpy as np
import torch

NAME = "robop"
NEEDS = ("gram",)
PATTERN = "unstructured"
KIND = "sparse"
VRAM = "32G"          # ALPS: 24.9 GB peak on LLaMA-7B (paper harness), + 1 window of fp32 logits for the validation perplexity
TIMEOUT = "6h"        # 16 full ALPS prunes (~6 min each on an H100) + 16 x 1024-window perplexities (~1 min each): ~2.5 h

UNCERTAINTY_SET = "trace"                                      # README / r:225 choices baseline | cte | trace | eigh
GAMMA_GRID = (1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0, 5.0)   # paper Sec. 4.2
GAMMA = None          # a float skips the search and prunes once with that gamma (e.g. 0.01 with "baseline" = ALPS)
NSAMPLES_VAL = 1024   # README --nsamples_val 1024; paper Sec. 4.2 "1024 C4 samples for the LLMs"
RHO0, MAX_ITER, UPDATE_ITER, SWITCH_ITER = 0.1, 300, 3, 30    # r:137 rho=0.1; u:99 defaults
PCG_ITERS, PCG_RTOL = 10, 1e-4                                 # u:288-289

DEVIATIONS = """
1. Model / sparsity: the paper prunes Llama-3.1-8B and Llama-2-13b-hf at 60-80 %; here LLaMA-1-7B at 50 % (benchmark). The gamma grid
   and the selection protocol are the paper's; the selected gamma is whatever the C4-train validation picks for this model.
2. One uncertainty set (trace) out of the three the paper reports side by side; see the docstring. The paper does not select across sets.
3. The gamma loop runs inside one job (16 prunes from the same dense weights, kept in host memory); the official code is one process per
   gamma and the selection is done afterwards from the stored val_ppl_c4_1024 (not part of the release). Ties: the first gamma in grid order.
4. Validation windows come from the harness's tokenizer (fast) and data loader; the official datautils uses use_fast=False (d:14, 88).
   Same documents, same RNG stream; the tokenization of a few documents can differ. The official run also draws windows 0..127 = the
   calibration set from the same stream (r:294); the harness's 128 windows are the same draw (Wanda get_c4, seed 0; checked: equal).
   Data source (PORTING.md rule 3): C4-TRAIN shard 00000 read through the harness loader T["core"].c4_calibration, not a WCT_C4_DIR
   file, because that reproduces the official validation windows exactly (none of the 1024 equals a calibration window; 30 s).
   The draw uses seed 0 (T does not carry --seed); for another seed the log line reports that the first 128 do not match.
5. Validation perplexity: one full-model forward per window (core.perplexity; cross entropy on fp32 logits) instead of the official
   layer-by-layer replay with CE on fp16 logits (e:42-176); same quantity up to fp16 rounding. Used only to choose gamma.
6. Everything of ALPS_admm runs on the linear's device (official: also cuda:0); Res0 / errorc / error printouts are logging only
   (the in-place projection of B through the Btest view, u:238-241, has no effect, see algorithms/ALPS/code.py DEVIATIONS 2).
7. The official robop_alps.py calls LLaMA-1 layers without position embeddings (r:150-154, breaks with transformers 5); the harness
   runs the layers with the proper rotary kwargs. Zero-shot / PTB evaluation of the official script is not part of the method.
"""
VERBOSE = False
LOG = []


def _damp(XtX, gamma, uset, N):
    """utils_alps.ALPS_prune.compute_damp (u:82-96): diagonal vector, or a full PSD matrix for eigh."""
    ones = torch.ones(XtX.shape[0], dtype=XtX.dtype, device=XtX.device)
    if uset == "baseline":
        return gamma * ones * torch.mean(torch.diag(XtX))
    if uset == "trace":
        return gamma * ones * torch.trace(XtX) / math.sqrt(N)
    if uset == "cte":
        return gamma * ones
    if uset == "eigh":
        evals, U = torch.linalg.eigh(XtX)
        evals = evals.clamp_min(1e-12)
        new_diag = torch.sqrt(evals * torch.trace(XtX)) / math.sqrt(N)
        return gamma * torch.einsum("ij,j,kj->ik", U, new_diag, U)
    raise ValueError(uset)


def _project(M, n_zero, nm_keep, nm_m):
    """P_k on the (C_in x C_out) variable (u:162-178, 189-199, 261-270)."""
    cin, cout = M.shape
    if nm_m == 0:
        D = M.reshape(-1).clone()
        _, idx = torch.topk(-D ** 2, n_zero)
        D[idx] = 0
        return D.reshape(cin, cout)
    G = M.t().reshape(cin * cout // nm_m, nm_m)
    _, idx = torch.topk(-G ** 2, nm_m - nm_keep, dim=1)
    G = G.scatter(src=torch.zeros((G.shape[0], nm_m - nm_keep), device=M.device, dtype=M.dtype), dim=1, index=idx)
    return G.reshape(cout, cin).t()


def _zero_set(D, nm_m):
    if nm_m == 0:
        return (D.reshape(-1) == 0).to(torch.float)
    cin, cout = D.shape
    return (D.t().reshape(cin * cout // nm_m, nm_m) == 0).to(torch.float)


def _cg_batch(A, B, A_supp, X0, rtol, maxiter):
    """u:320-436 cg_batch with M_bmm = identity, atol = 0."""
    X_k = X0
    R_k = (B - A @ X_k) * A_supp
    Z_k = R_k
    P_k = torch.zeros_like(Z_k)
    R_k1, X_k1, Z_k1 = R_k, X0, Z_k
    B_norm = torch.norm(B, dim=1)
    stop = torch.max(rtol * B_norm, 0. * torch.ones_like(B_norm))
    k = 0
    for k in range(1, maxiter + 1):
        Z_k = R_k
        if k == 1:
            P_k, R_k1, X_k1, Z_k1 = Z_k, R_k, X_k, Z_k
        else:
            R_k2, Z_k2, P_k1 = R_k1, Z_k1, P_k
            R_k1, Z_k1, X_k1 = R_k, Z_k, X_k
            den = (R_k2 * Z_k2).sum(0)
            den[den == 0] = 1e-8
            beta = (R_k1 * Z_k1).sum(0) / den
            P_k = Z_k1 + beta.unsqueeze(0) * P_k1
        AP = A @ P_k
        den = (P_k * AP).sum(0)
        den[den == 0] = 1e-8
        alpha = (R_k1 * Z_k1).sum(0) / den
        X_k = X_k1 + alpha.unsqueeze(0) * P_k
        R_k = (R_k1 - alpha.unsqueeze(0) * AP) * A_supp
        if (torch.norm(A @ X_k - B, dim=1) <= stop).all():
            break
    return X_k, k


@torch.no_grad()
def robop_alps_solve(W, XtX, sp, gamma, uset, N, nm_n=0, nm_m=0):
    """ALPS_prune.ALPS_admm (u:99-314). W: (C_out x C_in) fp32; XtX: (C_in x C_in) fp32 SUM of x x^T over N tokens.
    nm_n = weights KEPT per group of nm_m (official convention). Returns (new W fp32, info)."""
    XtX = XtX.to(W.device, torch.float32).clone()
    damp1 = _damp(XtX, gamma, uset, N)                                  # u:113-119
    if uset == "eigh":
        XtX += damp1
    else:
        diag = torch.arange(XtX.shape[0], device=XtX.device)
        XtX[diag, diag] += damp1
    del damp1
    X_norm = torch.diag(XtX).sqrt() + 1e-8                              # u:122-125
    XtX = XtX / X_norm
    XtX = (XtX.T / X_norm).T
    YtX = torch.matmul(W * X_norm, XtX)                                 # u:129
    B = (W * X_norm).t().clone()
    B_orig = B.clone()
    totp, num_cout = B.shape
    L, Q = torch.linalg.eigh(XtX.double())                             # u:145-146, 235
    inv = lambda r: (Q @ ((1 / (L + r)) * Q).T).float()               # noqa: E731
    rho = RHO0
    XTX_inv = inv(rho)
    init_rho = False
    if nm_n == 0:
        k_spar = int(np.round((1 - sp) * B.numel()))                    # u:158-159
        n_zero = totp * num_cout - k_spar
    else:
        k_spar, n_zero = totp * num_cout * nm_n / nm_m, 0
    D = _project(B, n_zero, nm_n, nm_m)
    D_suppp = _zero_set(D, nm_m)
    D_init = D.clone()
    V = torch.zeros_like(B)
    YtXT = YtX.T
    it = 0
    for it in range(MAX_ITER):                                          # u:182-259
        B = XTX_inv @ (YtXT - V + rho * D)
        D = _project((V + rho * B) / rho, n_zero, nm_n, nm_m)
        V = V + rho * (B - D)
        if (it + 1) % UPDATE_ITER == 0:
            D_supp = _zero_set(D, nm_m)
            supp_change = torch.sum((D_supp - D_suppp) ** 2).item()
            if supp_change / k_spar > 0.1:
                init_rho = True
                rho *= 1.3
            elif supp_change / k_spar > 0.005:
                init_rho = True
                rho *= 1.2
            elif supp_change > 0.5:
                if init_rho:
                    rho *= 1.1
                else:
                    rho /= 5
                    B, D, V = B_orig.clone(), D_init.clone(), torch.zeros_like(B)
            else:
                if init_rho:
                    break
                rho /= 5
            D_suppp = D_supp.clone()
            rho = min(rho, 1e6)
            XTX_inv = inv(rho)
            if it >= SWITCH_ITER and supp_change / k_spar < 0.0003:
                break
    B = _project(B, n_zero, nm_n, nm_m)                                 # u:261-270
    del V, D, D_init, XTX_inv
    B, cg_it = _cg_batch(XtX, YtXT, (B != 0).to(torch.float), B, PCG_RTOL, PCG_ITERS)   # u:288-289
    err = (torch.sum((B - B_orig) * (XtX @ B - YtXT)) / torch.sum(B_orig * YtXT)).item()
    return B.t() / X_norm, {"admm_iters": it + 1, "rho": rho, "cg_iters": cg_it, "rel_obj": err}


@torch.no_grad()
def _prune_once(model, windows, T, gamma, pn, pm):
    def layer_fn(i, layer, L):
        for n, lin in L["linears"].items():
            st = L["stats"][n]
            XtX = st["gram"] * st["windows"]                     # back to the official sum over tokens (exact for 2^k windows)
            W = lin.weight.data
            Wn, info = robop_alps_solve(W.float(), XtX, T["sparsity"], gamma, UNCERTAINTY_SET, st["tokens"],
                                        nm_n=(pm - pn) if pn else 0, nm_m=pm if pn else 0)
            W.copy_(Wn.reshape(W.shape).to(W.dtype))
            info.update(layer=i, name=n, gamma=gamma)
            LOG.append(info)
            if VERBOSE:
                T["log"](f"robop gamma {gamma:g} layer {i} {n}: {info}")
            del Wn, XtX
    T["seq_loop"](model, windows, layer_fn, needs=NEEDS)


def _val_windows(model, windows, T):
    """C4-TRAIN windows 128..1151 of the seed-0 draw (e:33-39 + d:54-75); the test model uses the calibration windows."""
    if T["fake"]:
        return torch.cat([w.reshape(1, -1) for w in windows], dim=1)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model.config._name_or_path)
    n = len(windows)
    allw = T["core"].c4_calibration(tok, n + NSAMPLES_VAL, 0, model.seqlen)
    same = all(torch.equal(a.reshape(-1).cpu(), b.reshape(-1).cpu()) for a, b in zip(allw[:n], windows))
    T["log"](f"robop: validation = C4-train windows {n}..{n + NSAMPLES_VAL - 1} of the seed-0 draw; "
             f"first {n} equal the calibration windows: {same}")
    return torch.cat([w.reshape(1, -1) for w in allw[n:]], dim=1)


@torch.no_grad()
def prune_model(model, windows, T):
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32, "RobOP-ALPS runs fp32 matmuls without TF32 (u:14)"
    pn, pm = T.get("prune_n", 0), T.get("prune_m", 0)
    lins = [lin for layer in model.model.layers for lin in T["core"].find_linears(layer).values()]
    if GAMMA is not None:
        _prune_once(model, windows, T, GAMMA, pn, pm)
        return {"uncertainty_set": UNCERTAINTY_SET, "gamma": float(GAMMA)}
    val = _val_windows(model, windows, T)
    dense = [lin.weight.data.to("cpu", copy=True) for lin in lins]
    best, best_w, ppls, secs = None, None, [], []
    for g in GAMMA_GRID:
        t0 = time.perf_counter()
        for lin, w in zip(lins, dense):
            lin.weight.data.copy_(w)
        _prune_once(model, windows, T, g, pn, pm)
        ppl = T["core"].perplexity(model, val, seqlen=model.seqlen)[0]
        ppl = ppl if ppl == ppl else float("inf")
        ppls.append(ppl)
        secs.append(time.perf_counter() - t0)
        T["log"](f"robop {UNCERTAINTY_SET} gamma {g:g}: C4-train validation ppl {ppl:.4f} ({secs[-1]:.0f}s)")
        if best is None or ppl < ppls[best]:
            best = len(ppls) - 1
            best_w = [lin.weight.data.to("cpu", copy=True) for lin in lins]
    for lin, w in zip(lins, best_w):
        lin.weight.data.copy_(w)
    del dense, best_w
    T["log"](f"robop: selected gamma {GAMMA_GRID[best]:g} (validation ppl {ppls[best]:.4f})")
    return {"uncertainty_set": UNCERTAINTY_SET, "gamma": float(GAMMA_GRID[best]), "gamma_grid": list(GAMMA_GRID),
            "val_ppl_grid": ppls, "grid_seconds": secs, "val_windows": int(val.numel() // model.seqlen)}
