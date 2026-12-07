"""OBS-Thanos: block-wise OBS pruning with dynamic global OBS residual mask and joint row updates.

Derived from Thanos (chain C59): replaces the diagonal Gram approximation (|W| * sqrt(sqnorm)) in the dynamic global
residual mask with the exact single-weight OBS elimination root error (|W| / sqrt(diag(Hinv))) computed directly from
the suffix inverse sub-Hessian Hinv = ((H)_{A_m A_m})^{-1}.
"""
import math
import torch

NAME = "obs_thanos"
GROUP = "row"
NEEDS = ()
BLOCKSIZE = 512
V_BLOCKSIZE = 256
PERCDAMP = 0.01


# ---- "hessian" accumulator: SparseGPT / Thanos running mean of 2/N * X^T X (fp32) ----
def hessian_init(cols, device):
    return (torch.zeros((cols, cols), device=device), 0)


def hessian_update(state, x2d):
    H, nsamples = state
    tmp = 1
    H *= nsamples / (nsamples + tmp)
    nsamples += tmp
    inp = math.sqrt(2 / nsamples) * x2d.reshape((-1, x2d.shape[-1])).t().float()
    H += inp.matmul(inp.t())
    return (H, nsamples)


def hessian_finish(state, tokens, windows):
    H, nsamples = state
    if nsamples != windows:
        raise RuntimeError(f"hessian accumulator saw {nsamples} windows, harness counted {windows}")
    return H


EXTRA = {"hessian": (hessian_init, hessian_update, hessian_finish)}


def structured_n_m_sparsity_mask(tmp, prune_n, prune_m):
    rows, cols = tmp.shape
    num_chunks = cols // prune_m
    reshaped = tmp.reshape(rows, num_chunks, prune_m)
    _, indices = torch.topk(reshaped, prune_n, dim=2, largest=False)
    chunk_mask = torch.zeros_like(reshaped, dtype=torch.bool)
    chunk_mask.scatter_(2, indices, True)
    return chunk_mask.reshape(rows, num_chunks * prune_m)


def _solve_rows(W, Hinv, i1, idx, b, n_valid, v_blocksize):
    rows, s_max = idx.shape
    dev = W.device
    v_blocksize = min(rows, v_blocksize)
    for r1 in range(0, rows, v_blocksize):
        r2 = min(r1 + v_blocksize, rows)
        vb = r2 - r1
        R = Hinv[idx[r1:r2]].transpose(1, 2)
        batch_indices = torch.arange(vb, device=dev).view(-1, 1).expand(-1, s_max)
        R_hat = R[batch_indices, idx[r1:r2]]
        if n_valid is not None:
            nl = n_valid[r1:r2].unsqueeze(1).unsqueeze(2)
            row_indices = torch.arange(s_max, device=dev).unsqueeze(1).unsqueeze(0).expand(vb, s_max, s_max)
            col_indices = torch.arange(s_max, device=dev).unsqueeze(0).unsqueeze(1).expand(vb, s_max, s_max)
            identity_mask = (row_indices >= nl) & (row_indices == col_indices)
            zero_mask = (row_indices >= nl) | (col_indices >= nl)
            R_hat[zero_mask] = 0
            R_hat[identity_mask] = 1
        lambdas = torch.linalg.solve(R_hat, b[r1:r2]).unsqueeze(2)
        W[r1:r2, i1:] -= torch.bmm(R, lambdas).squeeze(2)


def _unstructured(W, Hinv, i1, i2, zeros, sparsity, v_blocksize):
    rows, cols = W.shape
    dev = W.device
    W1 = W[:, i1:i2]
    blocksize = i2 - i1
    local_W = W[:, i1:]

    # OBS single-weight elimination root error: |w_{ij}| / sqrt([(H_{A_m A_m})^{-1}]_{jj})
    inv_diag = torch.diag(Hinv).clamp_min(1e-12)
    glob_tmp = torch.abs(local_W) / torch.sqrt(inv_diag).reshape((1, -1))

    estimate_zeros = int(sparsity * rows * cols - zeros)
    _, indices = torch.topk(glob_tmp.flatten(), estimate_zeros, largest=False)
    glob_mask = torch.zeros_like(local_W, dtype=torch.bool)
    glob_mask.view(-1)[indices] = True
    mask = glob_mask[:, :blocksize]
    new_zeros = int(mask.sum().item())
    num_lambdas = mask.sum(dim=1)
    max_non_zeros = int(num_lambdas.max().item())
    if max_non_zeros == 0:
        return new_zeros

    cols_indices = torch.nonzero(mask, as_tuple=False)[:, 1]
    padded = torch.full((rows, max_non_zeros), -1, dtype=torch.int64, device=dev)
    range_tensor = torch.arange(max_non_zeros, device=dev).expand(rows, max_non_zeros)
    valid_entries = range_tensor < num_lambdas.unsqueeze(1)
    padded.masked_scatter_(valid_entries, cols_indices)
    valid = padded >= 0
    b = torch.zeros((rows, max_non_zeros), dtype=W1.dtype, device=dev)
    b[valid] = W1[torch.arange(rows, device=dev).unsqueeze(1), padded][valid]
    _solve_rows(W, Hinv, i1, padded, b, num_lambdas, v_blocksize)
    W1[mask] = 0
    return new_zeros


def _structured_n_m(W, Hinv, i1, i2, prune_n, prune_m, v_blocksize):
    rows = W.shape[0]
    W1 = W[:, i1:i2]
    blocksize = i2 - i1
    inv_diag = torch.diag(Hinv)[:blocksize].clamp_min(1e-12)
    tmp = torch.abs(W1) / torch.sqrt(inv_diag).reshape((1, -1))
    mask = structured_n_m_sparsity_mask(tmp, prune_n, prune_m)
    indices = torch.arange(0, blocksize, device=W.device).unsqueeze(0).repeat(rows, 1)
    indices_to_remove = indices[mask].reshape(rows, -1)
    b = W1[mask].reshape(rows, -1)
    _solve_rows(W, Hinv, i1, indices_to_remove, b, None, v_blocksize)
    W1[mask] = 0


@torch.no_grad()
def obs_thanos_snap(W, H, sparsity, prune_n=0, prune_m=0, blocksize=BLOCKSIZE, v_blocksize=V_BLOCKSIZE,
                    percdamp=PERCDAMP):
    rows, cols = W.shape
    dev = W.device
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=dev)
    H[diag, diag] += damp
    Hinv = torch.linalg.inv(H)
    zeros = 0
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        if prune_n == 0:
            zeros += _unstructured(W, Hinv, i1, i2, zeros, sparsity, v_blocksize)
        else:
            if (i2 - i1) % prune_m:
                raise ValueError(f"block of {i2 - i1} columns is not a multiple of prune_m = {prune_m}")
            _structured_n_m(W, Hinv, i1, i2, prune_n, prune_m, v_blocksize)
        if i2 < cols:
            Hinv = torch.linalg.inv(H[i2:, i2:])
    return W


def score(W, stats, ctx):
    return W.abs()


@torch.no_grad()
def prune(lin, stats, ctx):
    W = lin.weight.data
    if W.is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32, "OBS-Thanos ran fp32 matmuls without TF32"
    Wf = W.clone().float()
    H = stats["hessian"]
    obs_thanos_snap(
        Wf,
        H,
        ctx["sparsity"],
        prune_n=ctx.get("prune_n", 0),
        prune_m=ctx.get("prune_m", 0),
        blocksize=BLOCKSIZE,
        v_blocksize=V_BLOCKSIZE,
        percdamp=PERCDAMP
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    W.copy_(Wf.reshape(W.shape).to(W.dtype))
    stats["hessian"] = None
    del H, Wf
