"""ALPS: ADMM with a support-driven rho schedule + PCG refinement, per nn.Linear (layer-wise reconstruction).

Paper : Meng, Behdin, Wang, Mazumder, "ALPS: Improved Optimization for Highly Sparse One-Shot Pruning for Large
        Language Models", NeurIPS 2024, arXiv 2406.07831 (v3) -> papers/alps_2406.07831.pdf
Code  : github.com/mazumder-lab/ALPS @ 8af9e6b5c8b1b06a028bde6065e5c38829df3a19 -> repos/alps
        (llama.py llama_sequential -> alps.py ALPS_prune.add_batch / ALPS_admm / cg_batch)

Problem (paper eq. 1, App. B.1):  min_What ||X W^T - X What^T||_F^2 + lambda2 ||W - What||_F^2  s.t. ||What||_0 <= k,
solved on the transposed, column-scaled variable B = (W * x_norm)^T  (C_in x C_out).

Exact rule (repos/alps/alps.py; line numbers of that file):
  Statistic  XtX = sum over all calibration tokens of x x^T, fp32 (add_batch 41-69; one 2048-token window per call).
  Ridge      XtX += 0.01 * mean(diag XtX) * I                                   (86-88; the paper says 0.01 Tr, code = mean)
  Scaling    x_norm = sqrt(diag XtX) + 1e-8;  XtX <- XtX / x_norm / x_norm^T      (91-93; unit diagonal, so the paper's
             Jacobi preconditioner Diag(H) is the identity and cg_batch's M_bmm=None is the same thing)
             YtX = (W * x_norm) @ XtX  (C_out x C_in);  B = B_orig = (W * x_norm)^T  (95-105)
  Eigen      L, Q = eigh(XtX) in float64;  (XtX + rho I)^-1 = Q diag(1/(L+rho)) Q^T, cast to fp32  (113-114, 201)
  k          k_spar = round((1 - sp) * numel) weights KEPT per matrix (125): comparison group = the whole matrix,
             by squared value of the scaled variable, i.e. |W_ij| * x_norm_j ("layer" group on a Wanda-like score).
             N:M (134-144, 161-165): keep the nm_n largest |B| of every nm_m consecutive INPUTS of each output row
             (official nm_n = number kept; harness prune_n = number pruned, so nm_n = prune_m - prune_n).
  Init       D = P_k(B_orig), V = 0, rho = 0.1 (llama.py:121 passes rho=0.1; the --rho 300 CLI arg is unused)
  ADMM loop  max_iter=300, update_iter=3, switch_iter=30 (defaults of ALPS_admm, 72), for it = 0..299:   (148-225)
               B = (XtX + rho I)^-1 (YtX^T - V + rho D);  D = P_k(B + V/rho);  V += rho (B - D)
               every 3rd it: s = #support flips of D since the last check (symmetric difference of zero sets)
                 s/k > 0.1   -> rho *= 1.3 (init_rho = True)
                 s/k > 0.005 -> rho *= 1.2 (init_rho = True)
                 s > 0.5     -> rho *= 1.1 if init_rho else (rho /= 5; B, D, V reset to B_orig, D_init, 0)
                 else        -> break if init_rho else rho /= 5
                 rho = min(rho, 1e6); refresh the inverse; break if it >= 30 and s/k < 3e-4
  Final      B = P_k(B)  (227-236)
  PCG        cg_batch(A=XtX, rhs=YtX^T, support=(B != 0), X0=B, rtol=1e-4, atol=0, maxiter=10)  (251-252, 280-396):
             support-projected CG on XtX B = YtX^T (= H W_dense in scaled coordinates), all output columns at once;
             stops early when every row of the residual has norm <= 1e-4 * row norm of the rhs.
  Write back W = (B^T / x_norm) cast to the layer dtype (266-268).
  Driver     (llama.py 30-148) one group with ALL linears of a decoder layer: statistics of all 7 linears from the
             same forward of the (not yet pruned) layer, then each is pruned, then the layer is rerun for the next
             layer's inputs -- exactly prune_lib.prune_calibrated. 128 calibration windows x 2048 tokens, seed 0
             (model.seqlen = 2048 even for LLaMA-3, llama.py:21).

Harness mapping: NEEDS = ("gram",); prune(lin, stats, ctx) runs the solver above and writes lin.weight in place.
Our gram is (sum over tokens of x x^T) / windows; the solver is invariant to a positive rescaling of XtX up to the
1e-8 in x_norm, and we undo it anyway (XtX = gram * windows, exact for 128 = 2^7 windows) so XtX is the official sum.

DEVIATIONS (none changes the algorithm; see also the test, which matches the official code to fp rounding):
  1. Everything runs on the linear's device. The official code keeps XtX on the CPU and does the normalization,
     YtX = (W x_norm) @ XtX (fp32), eigh (fp64) and every Q diag Q^T refresh (fp64) on the CPU (78-114, 201); we do
     the same fp32/fp64 operations on the GPU (faster; results differ only by BLAS/cuSOLVER rounding).
  2. The objective printouts (Res0, errorc every 3 iterations, error before/after PCG) are logging only; errorc is
     skipped. Its side effect -- Btest = B.reshape(-1) is a view, so the unstructured branch projects B in place
     (204-206) -- changes nothing: B is recomputed at the next iteration and the final projection is idempotent.
     We compute the final relative objective once for the log.
  3. Calibration windows: the official get_c4_val (datautils.py:96-148) draws the 128 windows from the C4 VALIDATION
     shard en/c4-validation.00000-of-00008 (docs with >= seqlen+1 tokens, slow tokenizer) despite the paper saying
     "first shard of C4"; the harness uses the C4 train shard 00000 like Wanda/SparseGPT. Evaluation: WikiText-2 test
     is the same protocol; the official C4 ppl uses 256 random validation windows (seed 0), the harness the Wanda
     repo's first-1100-documents slice, so C4 numbers are not comparable.
  4. dtype: official get_llama loads torch_dtype='auto' (LLaMA-3-8B -> bfloat16); the harness loads fp16 for every
     model. LLaMA-1/2 are fp16 either way.
  5. TF32: alps.py:13 disables it globally; PyTorch's default is already IEEE fp32 matmul, we only assert it.
Defaults (official LLaMA path): rho0 0.1, max_iter 300, update_iter 3, switch_iter 30, damp 0.01 * mean diag, PCG 10
iterations with rtol 1e-4. Override via module attributes RHO0, MAX_ITER, UPDATE_ITER, SWITCH_ITER, PCG_ITERS, PCG_RTOL.

Self-contained copy: nothing to inline: the original published/alps.py imports only time, numpy and torch and reads
no file (repos/alps is cited for line numbers only); this is a verbatim copy. 
The file is loaded by `submission/llm weight prunning/harness/prune_bench.py` (importlib from its path).
"""
import time

import numpy as np
import torch

NAME = "alps"
NEEDS = ("gram",)
RHO0, MAX_ITER, UPDATE_ITER, SWITCH_ITER = 0.1, 300, 3, 30
DAMP, PCG_ITERS, PCG_RTOL = 0.01, 10, 1e-4
VERBOSE = True
LOG = []          # one dict per pruned linear: iterations, final rho, relative objective, seconds


def _project(M, n_zero, nm_keep, nm_m):
    """P_k on the (C_in x C_out) variable: zero the n_zero smallest M^2 of the whole matrix, or the nm_m - nm_keep
    smallest of every nm_m consecutive inputs of each output column (alps.py 128-144 / 155-165 / 227-236)."""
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
    """(D == 0) in the layout the official code compares supports in (flat, or N:M groups)."""
    if nm_m == 0:
        return (D.reshape(-1) == 0).to(torch.float)
    cin, cout = D.shape
    return (D.t().reshape(cin * cout // nm_m, nm_m) == 0).to(torch.float)


def _cg_batch(A, B, A_supp, X0, rtol, maxiter):
    """alps.py cg_batch (280-396) with M_bmm = identity and atol = 0: support-projected CG for A X = B."""
    X_k = X0
    R_k = (B - A @ X_k) * A_supp
    Z_k = R_k
    P_k = torch.zeros_like(Z_k)
    R_k1 = R_k
    X_k1 = X0
    Z_k1 = Z_k
    B_norm = torch.norm(B, dim=1)
    stop = torch.max(rtol * B_norm, 0. * torch.ones_like(B_norm))
    for k in range(1, maxiter + 1):
        Z_k = R_k
        if k == 1:
            P_k = Z_k
            R_k1 = R_k
            X_k1 = X_k
            Z_k1 = Z_k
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
def alps_solve(W, XtX, sp, nm_n=0, nm_m=0, rho=RHO0, max_iter=MAX_ITER, update_iter=UPDATE_ITER,
               switch_iter=SWITCH_ITER, damp=DAMP, pcg_iters=PCG_ITERS, pcg_rtol=PCG_RTOL):
    """ALPS_admm on one weight. W: (C_out x C_in) fp32, XtX: (C_in x C_in) fp32 sum over tokens of x x^T (not
    modified). nm_n = weights KEPT per group of nm_m (official convention). Returns (new W fp32, info)."""
    dev = W.device
    if torch.cuda.device_count() > 1 and dev.type == "cuda":    # 2026-10-29: LLaMA-30B leaves <10 GB beside the
        dev = torch.device("cuda", 1 - dev.index if dev.index in (0, 1) else 0)   # weights; solve on the second GPU
        W = W.to(dev)                                           # (same ops, same dtypes -> identical numbers)
    XtX = XtX.to(dev, torch.float32).clone()
    diag = torch.arange(XtX.shape[0], device=dev)
    XtX[diag, diag] += damp * torch.mean(torch.diag(XtX)).item()
    X_norm = torch.diag(XtX).sqrt() + 1e-8
    XtX = XtX / X_norm
    XtX = (XtX.T / X_norm).T
    YtX = torch.matmul(W * X_norm, XtX)
    B = (W * X_norm).t().clone()
    B_orig = B.clone()
    totp, num_cout = B.shape
    L, Q = torch.linalg.eigh(XtX.double())
    inv = lambda r: (Q @ ((1 / (L + r)) * Q).T).float()          # noqa: E731  (alps.py 114 / 201)
    XTX_inv = inv(rho)
    init_rho, params = False, B.numel()
    if nm_n == 0:
        k_spar = int(np.round((1 - sp) * params))
        n_zero = totp * num_cout - k_spar
    else:
        k_spar, n_zero = totp * num_cout * nm_n / nm_m, 0
    D = _project(B, n_zero, nm_n, nm_m)
    D_suppp = _zero_set(D, nm_m)
    D_init = D.clone()
    V = torch.zeros_like(B)
    YtXT = YtX.T
    it = 0
    for it in range(max_iter):
        B = XTX_inv @ (YtXT - V + rho * D)
        D = _project((V + rho * B) / rho, n_zero, nm_n, nm_m)
        V = V + rho * (B - D)
        if (it + 1) % update_iter == 0:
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
                    B = B_orig.clone()
                    D = D_init.clone()
                    V = torch.zeros_like(B)
            else:
                if init_rho:
                    break
                rho /= 5
            D_suppp = D_supp.clone()
            if rho > 1e6:
                rho = 1e6
            XTX_inv = inv(rho)
            if it >= switch_iter and supp_change / k_spar < 0.0003:
                break
    B = _project(B, n_zero, nm_n, nm_m)
    del V, D, D_init, XTX_inv
    B, cg_it = _cg_batch(XtX, YtXT, (B != 0).to(torch.float), B, pcg_rtol, pcg_iters)
    # relative objective (alps.py 241-245, logging only): <B - B_orig, XtX B - YtX^T> / <B_orig, YtX^T>
    err = (torch.sum((B - B_orig) * (XtX @ B - YtXT)) / torch.sum(B_orig * YtXT)).item()
    return (B.t() / X_norm), {"admm_iters": it + 1, "rho": rho, "cg_iters": cg_it, "rel_obj": err}


@torch.no_grad()
def prune(lin, stats, ctx):
    if lin.weight.is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32, "ALPS runs fp32 matmuls without TF32 (alps.py:13)"
    t0 = time.perf_counter()
    XtX = stats["gram"] * stats["windows"]            # back to the official sum over tokens (exact for 2^k windows)
    pn, pm = ctx.get("prune_n", 0), ctx.get("prune_m", 0)
    W = lin.weight.data
    # module attributes are read at call time (alps_solve's keyword defaults are frozen at import, so overriding
    # alps.RHO0 etc. after import would otherwise be silently ignored)
    Wn, info = alps_solve(W.float(), XtX, ctx["sparsity"], nm_n=(pm - pn) if pn else 0, nm_m=pm if pn else 0,
                          rho=RHO0, max_iter=MAX_ITER, update_iter=UPDATE_ITER, switch_iter=SWITCH_ITER, damp=DAMP,
                          pcg_iters=PCG_ITERS, pcg_rtol=PCG_RTOL)
    W.copy_(Wn.reshape(W.shape).to(W.dtype))
    del Wn, XtX
    if W.is_cuda:
        torch.cuda.synchronize()
    info.update(layer=ctx.get("layer"), name=ctx.get("name"), seconds=time.perf_counter() - t0,
                sparsity=(W == 0).float().mean().item())
    LOG.append(info)
    if VERBOSE:
        print(f"alps layer {info['layer']} {info['name']}: {info['admm_iters']} admm it, rho {info['rho']:.3g}, "
              f"{info['cg_iters']} cg it, rel obj {info['rel_obj']:.4g}, sparsity {info['sparsity']:.4f}, "
              f"{info['seconds']:.1f}s", flush=True)
