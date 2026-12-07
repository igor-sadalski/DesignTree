"""OPTIMA: Wanda mask, then the layer reconstruction QP of every output row solved with the mask fixed.

Paper : Mozaffari, Kushnir, Mehri Dehnavi, Yazdanbakhsh, "OPTIMA: Optimal One-shot Pruning for LLMs via Quadratic Programming Reconstruction",
        ACML 2026, arXiv 2512.13886 (Algorithm 1; QP eqs. (constrained_objective), (constraints); tolerances Table "hyperparameters").
Code  : github.com/paramathic/optima @ 41206019ec29, optima/prune.py:165-480 prune_wanda, optima/weight_update.py update_weights_qp / optimize_weights,
        scripts/run.sh (METHOD wanda, 50 % unstructured, --update_weights --use_qp_solver, qp_eps_abs = qp_eps_rel = 1e-2, attention NOT skipped).

Exact rule, per linear, on the statistics of one forward of the dense layer (sequential layers):
  mask  : per output row the int(cols * sparsity) lowest |W| sqrt(scaler_j + min positive scaler), stable sort (prune.py:305-325 prune_wanda;
          the shift is --shift_zero_metrics, run.sh:82: shift_zeros in slim/utils.py:71-79 of the submodule pinned by the repo,
          github.com/Mohammad-Mozaffari/slim @ 1c38e11586d6).
  QP    : for every row w:  min_D  D Q D'   s.t.  D_i = -w_i for pruned i,   Q = token-mean input covariance (update_weights_qp: input_cov).
  accept: the candidate w + D (pruned entries set to 0) replaces the masked weights only if its mean reconstruction error is lower (optimize_weights).
"""
import torch

DEVIATIONS = """
1. QP solver: the official solver is rAPDHG from MPAX (JAX), eps_abs = eps_rel = 1e-2, up to 100,000 iterations; about 40 H100-hours for an 8B model (paper
   Table pruning_time), and neither JAX nor MPAX is available here. The SAME strictly posed QP (with the pruned coordinates substituted out, paper App.
   "unconstrained") is solved with Jacobi-preconditioned conjugate gradient on the free coordinates of all rows at once, from D_free = 0. Stop rule:
   per-row residual ||(D Q)_free|| <= PCG_EPS * initial, PCG_EPS = 1e-3, at most PCG_ITERS = 1000. PCG_EPS is ours and purely relative. MPAX's
   test has an absolute part: dual residual <= eps_abs + eps_rel * max(|c|, |D Q|) on the token-mean Q (iteration_stats_utils.py), so the official 1e-2 run can
   stop rows with small residuals early; the port is closer to the paper's tight-tolerance columns than to its 1e-2 default. The paper's tolerance ablation
   (1e-2 -> 1e-3 / 1e-4, Table tolerance, 1B models) moves WikiText-2 by at most 1.1 % with Wanda masks (18.84 -> 18.63 / 18.64; 28.90 -> 28.86 / 29.07). CG is monotone in the QP objective, so early-stopped rows are still valid.
2. The 1e-4 slack on the pruned coordinates (u = -w + 1e-4; pruned entries zeroed afterwards) exists only to keep the rAPDHG box non-degenerate; here D_i = -w_i.
3. The 95 %-converged fallback (replace by the masked weights) belongs to rAPDHG and is dropped; the error-based acceptance test is kept (paper App. "Fallback frequency": the fallback
   triggers for 0 % of the matrices with Wanda masks), computed from the
   covariance (sum of D Q D', the same quantity as the mean MSE over the calibration windows up to a constant factor).
4. Mask selector: the paper reports Wanda, SparseGPT and Thanos masks; scripts/run.sh (unstructured 50 %, all linears) uses Wanda, so Wanda is used. At LLaMA-3.1-8B 50 %
   the paper has 9.37 (Wanda), 9.33 (SparseGPT), 9.35 (Thanos) after OPTIMA.
5. The official model, covariance products and write-back are bfloat16; here the covariance is fp32 (harness gram) and the write-back is the model dtype (fp16).
6. The official calibration tokenizer is use_fast=False (main.py:301); the port receives the harness calibration windows (benchmark-wide choice).
"""
NAME, NEEDS, VRAM, TIMEOUT = "optima", ("gram",), "24G", "6h"
PCG_EPS, PCG_ITERS = 1e-3, 1000
LOG = []


@torch.no_grad()
def solve_qp(W, mask, Q, eps, iters):
    """D (rows x cols) minimising each row's D Q D' with D = -W on mask (True = pruned). Batched Jacobi-PCG on ~mask."""
    free = ~mask
    D = torch.where(mask, -W, torch.zeros_like(W))
    M = 1 / torch.diag(Q).clamp_min(1e-12)
    R = -(D @ Q) * free
    r0 = R.norm(dim=1)
    Z = R * M
    P, rz = Z.clone(), (R * Z).sum(1)
    done, it = torch.zeros_like(r0, dtype=torch.bool), 0
    for it in range(1, iters + 1):
        AP = (P @ Q) * free
        den = (P * AP).sum(1)
        a = torch.where(done | (den <= 0), torch.zeros_like(den), rz / den.clamp_min(1e-30))
        D += a[:, None] * P
        R -= a[:, None] * AP
        if it % 50 == 0:                                  # true residual (fp32 drift)
            R = -(D @ Q) * free
        done |= R.norm(dim=1) <= eps * r0
        if bool(done.all()):
            break
        Z = R * M
        rz1 = (R * Z).sum(1)
        P = Z + torch.where(rz > 0, rz1 / rz.clamp_min(1e-30), torch.zeros_like(rz))[:, None] * P
        rz = rz1
    return D, it, done.float().mean().item()


@torch.no_grad()
def prune(lin, stats, ctx):
    if ctx["prune_n"]:
        raise NotImplementedError("unstructured only")
    torch.backends.cuda.matmul.allow_tf32 = False
    W0 = lin.weight.data
    W = W0.float()
    s = stats["sqnorm"]
    s = s + torch.where(s == 0, torch.ones_like(s), s).min()            # shift_zeros (slim/utils.py): smallest positive scaler, added to every column
    metric = W0.abs() * torch.sqrt(s.reshape((1, -1)))
    mask = torch.zeros_like(W, dtype=torch.bool)
    mask.scatter_(1, torch.sort(metric, dim=-1, stable=True)[1][:, :int(W.shape[1] * ctx["sparsity"])], True)
    Q = stats["gram"] * (stats["windows"] / stats["tokens"])            # token-mean covariance
    err = lambda d: float(((d @ Q) * d).sum(dtype=torch.float64)) / d.shape[0]    # noqa: E731
    init = err(torch.where(mask, -W, torch.zeros_like(W)))
    D, it, conv = solve_qp(W, mask, Q, PCG_EPS, PCG_ITERS)
    cand = (W + D).masked_fill(mask, 0).to(W0.dtype)
    final = err(cand.float() - W)
    ok = final < init and bool(torch.isfinite(cand).all())
    W0.copy_(cand if ok else W0.masked_fill(mask, 0))
    LOG.append((ctx.get("layer"), ctx.get("name"), it, conv, init, final, ok))
    print(f"optima layer {ctx.get('layer')} {ctx.get('name')}: pcg {it} it, converged rows {conv:.3f}, err {init:.4g} -> {final:.4g}, accepted {ok}", flush=True)
