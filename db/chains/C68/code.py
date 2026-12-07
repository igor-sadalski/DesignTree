"""RALPS: Row-wise Alternating Directions and Projected Least Squares.

Extends ALPS (Meng et al., NeurIPS 2024) by replacing global matrix thresholding
with strict row-wise sparsity projection during both ADMM support search and final
support fixing. Surviving weights are refined via support-masked conjugate gradients,
evaluating convergence on output row residuals.
"""
import math
import numpy as np
import torch

NAME = "ralps"
GROUP = "row"
NEEDS = ("gram",)

RHO0 = 0.1
MAX_ITER = 120
UPDATE_ITER = 3
SWITCH_ITER = 25
DAMP = 0.01
PCG_ITERS = 10
PCG_RTOL = 1e-4


def _project_row(M, n_zero, nm_keep, nm_m):
    """Row-wise projection on the transposed variable M (cin x cout).

    Each column of M corresponds to one output row of W. We zero the n_zero
    smallest magnitude entries in each column independently.
    """
    cin, cout = M.shape
    if nm_m == 0:
        if n_zero <= 0:
            return M.clone()
        if n_zero >= cin:
            return torch.zeros_like(M)
        _, idx = torch.topk(-M.abs(), n_zero, dim=0)
        D = M.clone()
        zeros = torch.zeros((n_zero, cout), device=M.device, dtype=M.dtype)
        D.scatter_(0, idx, zeros)
        return D
    else:
        G = M.t().reshape(cout * (cin // nm_m), nm_m)
        _, idx = torch.topk(-G.abs(), nm_m - nm_keep, dim=1)
        zeros = torch.zeros((G.shape[0], nm_m - nm_keep), device=M.device, dtype=M.dtype)
        G = G.clone().scatter_(1, idx, zeros)
        return G.reshape(cout, cin).t()


def _zero_set(D):
    return (D == 0).to(torch.float32)


def _cg_batch(A, B, A_supp, X0, rtol, maxiter):
    """Support-projected conjugate gradient for A X = B across all columns.

    Evaluates stopping criteria across output rows i (columns of B and R_k).
    """
    X_k = X0.clone()
    R_k = (B - A @ X_k) * A_supp
    Z_k = R_k
    P_k = torch.zeros_like(Z_k)
    R_k1 = R_k
    X_k1 = X0.clone()
    Z_k1 = Z_k
    B_norm = torch.norm(B, dim=0)
    stop = rtol * B_norm

    for k in range(1, maxiter + 1):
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

        if (torch.norm(R_k, dim=0) <= stop).all():
            break

    return X_k


@torch.no_grad()
def ralps_solve(W, XtX, sp, nm_n=0, nm_m=0):
    """Row-wise ALPS ADMM solver with PCG refinement."""
    dev = W.device
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    XtX = XtX.to(dev, torch.float32).clone()
    cin = XtX.shape[0]
    diag = torch.arange(cin, device=dev)
    XtX[diag, diag] += DAMP * torch.mean(torch.diag(XtX)).item()

    X_norm = torch.diag(XtX).sqrt() + 1e-8
    XtX = XtX / X_norm
    XtX = (XtX.T / X_norm).T

    YtX = torch.matmul(W * X_norm, XtX)
    B = (W * X_norm).t().clone()
    B_orig = B.clone()
    totp, num_cout = B.shape

    L, Q = torch.linalg.eigh(XtX.double())

    def inv(r):
        return (Q @ ((1.0 / (L + r)) * Q).T).float()

    XTX_inv = inv(RHO0)
    init_rho = False

    if nm_m == 0:
        k_row = int(round((1.0 - sp) * cin))
        n_zero = cin - k_row
        k_spar = totp * num_cout - n_zero * num_cout
    else:
        k_row = int(round(cin * nm_n / nm_m))
        n_zero = cin - k_row
        k_spar = totp * num_cout * nm_n // nm_m

    D = _project_row(B, n_zero, nm_n, nm_m)
    D_suppp = _zero_set(D)
    D_init = D.clone()
    V = torch.zeros_like(B)
    YtXT = YtX.T

    rho = RHO0
    for it in range(MAX_ITER):
        B = XTX_inv @ (YtXT - V + rho * D)
        D = _project_row((V + rho * B) / rho, n_zero, nm_n, nm_m)
        V = V + rho * (B - D)

        if (it + 1) % UPDATE_ITER == 0:
            D_supp = _zero_set(D)
            supp_change = torch.sum((D_supp - D_suppp) ** 2).item()

            if supp_change / max(k_spar, 1) > 0.1:
                init_rho = True
                rho *= 1.3
            elif supp_change / max(k_spar, 1) > 0.005:
                init_rho = True
                rho *= 1.2
            elif supp_change > 0.5:
                if init_rho:
                    rho *= 1.1
                else:
                    rho /= 5.0
                    B = B_orig.clone()
                    D = D_init.clone()
                    V = torch.zeros_like(B)
            else:
                if init_rho:
                    break
                rho /= 5.0

            D_suppp = D_supp.clone()
            if rho > 1e6:
                rho = 1e6
            XTX_inv = inv(rho)

            if it >= SWITCH_ITER and (supp_change / max(k_spar, 1) < 0.0003):
                break

    B = _project_row(B, n_zero, nm_n, nm_m)
    del V, D, D_init, XTX_inv

    # PCG refinement on fixed support
    B = _cg_batch(XtX, YtXT, (B != 0).to(torch.float32), B, PCG_RTOL, PCG_ITERS)

    W_out = (B.t() / X_norm).to(W.dtype)
    return W_out


@torch.no_grad()
def prune(lin, stats, ctx):
    """In-place row-wise pruning and adjustment of a decoder nn.Linear."""
    windows = stats.get("windows", 1)
    XtX = stats["gram"] * windows
    pn = ctx.get("prune_n", 0)
    pm = ctx.get("prune_m", 0)
    sparsity = ctx.get("sparsity", 0.5)

    nm_n = (pm - pn) if pn else 0
    nm_m = pm if pn else 0

    W = lin.weight.data
    W_pruned = ralps_solve(W.float(), XtX, sparsity, nm_n=nm_n, nm_m=nm_m)
    W.copy_(W_pruned)
