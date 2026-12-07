"""DenoiseRotator + SparseGPT: learn one orthogonal matrix per layer (plus one per value head) that lowers the entropy of the importance scores,
then prune the rotated weights with SparseGPT.

Paper : Gu et al., "DenoiseRotator: Enhance Pruning Robustness for LLMs via Importance Concentration", NeurIPS 2025, arXiv 2505.23049
        (LLaMA-1-7B, 50 %, SparseGPT + DenoiseRotator: WikiText-2 6.379, C4 8.317; Wanda + DenoiseRotator 6.553 / 8.599)
Code  : github.com/Axel-gu/DenoiseRotator @ 934f4ef59c80, llama_prune.py llama_sequential (38-297), llama_utils.py (fuse RMS 32-40,
        row_entropy_sum 43-60, RotatorOptimizer 62-211, RotatorOptimizer_sparsegpt 287-366, llama_fuse_rotation_single_layer),
        sparsegpt.py sparsegpt_prune; command of README.md / llama_prune.sh

Exact rule, layer by layer (calibration inputs of the already pruned layers):
  fuse    q,k,v *= input_layernorm.weight, up,gate *= post_attention_layernorm.weight (columns); both RMSNorm weights = 1 (so it commutes with R)
  H       SparseGPT Hessian of every linear of the dense layer (2/N running mean), 1 % damped, inverted (fp32), stored in bf16
  loss    R = qf(A) (hidden x hidden), R2_h = qf(B_h) (one per key-value head); saliences (rotated weight)^2 / diag(rotated H^-1):
          q,k,up,gate: W R;  v: R2^T W R;  o: R^T W R2;  down: R^T W.  Entropy of each row-normalised salience row (q,k,up,gate), each column
          (down), rows and columns (v, o); sum over the linears, all in bf16 except QR (llama_utils.py:121-211)
  train   A = B_h = I; 2000 Adam steps, lr 0.01, gradient clipping 1.0; keep the R with the lowest loss (llama_prune.py:143-190)
  prune   rotated layer (hidden states enter as R^T x and leave as R x; R2 is internal), SparseGPT 50 % per group (k,v,q), (o), (up,gate),
          (down) with fresh Hessians (--true-sequential), blocksize 128, percdamp 0.01
  write   the rotated pruned matrix rotated back (q,k,up,gate: W_rp R^T; v: R2 W_rp R^T; o: R W_rp R2^T; down: R W_rp): the same function as the
          official RotatedLlamaDecoderLayer, with no module change. Stored = 50 % + one hidden x hidden matrix per layer (paper Sec. 4:
          neighbouring rotations merge) = about 58.3 % for LLaMA-7B.
"""
import torch

DEVIATIONS = """
1. Effective dense weights in the original basis instead of a rotated decoder layer (mathematically the same; rotations in fp32, only the final
   weight is rounded to fp16). The official run instead rounds R1 to fp16 (llama_prune.py:199) and the learned R2 to bf16 and then fp16
   (llama_utils.py:107, llama_prune.py:203; about 0.2 % relative rounding error, so its R2 is slightly non-orthogonal), multiplies hidden states by
   fp16 R and R^T in every layer, rounds the fused rotated weights to fp16 before SparseGPT (llama_utils.py:375-381) and collects the group Hessians
   from fp16 rotated hidden states. The port prunes fp32 rotated weights with the fp32-rotated Hessian r^T H r.
2. qf(A): fp64 Cholesky-QR with a closed-form backward instead of torch.linalg.qr in fp32 (about 4x faster). The factor differs at most by
   column signs, and the loss is invariant to them. Falls back to torch.linalg.qr when the Cholesky factorization fails.
3. diag(R^T Hinv R) computed as sum(R * (Hinv R)); q,k,v (and up,gate) share one Hessian product, because their Hessians are equal.
4. GradScaler replaced by "skip the step when a gradient is not finite" (loss scaling is a power of two in bf16 and cancels).
5. Reproduced quirk (the code decides): RotatorOptimizer_sparsegpt.inverse_hessian executes H[diag] += damp once more AFTER inverting
   (llama_utils.py:349, inside the while loop), so the salience denominator is diag(rotated H^-1) + damp, not diag(rotated H^-1) as in the paper.
6. torch.compile of row_entropy_sum and of the saliences dropped: eager PyTorch rounds to bf16 after every operation, whereas Inductor's GPU kernels
   evaluate fused bf16 element-wise operations in fp32, so the loss differs by bf16 rounding (effect not measured).
   Model fp16 for LLaMA-1 as with torch_dtype='auto'."""
NAME = "denoiserotator-sparsegpt"
KIND = "rotated"
VRAM = "45G"
TIMEOUT = "14h"
EPOCHS, LR, PERCDAMP, BLOCK = 2000, 0.01, 0.01, 128
GROUPS = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"], ["self_attn.o_proj"], ["mlp.up_proj", "mlp.gate_proj"], ["mlp.down_proj"]]
BF = torch.bfloat16


class QF(torch.autograd.Function):
    """Orthogonal factor of A (batch of square matrices) with the standard QR backward for R_bar = 0."""
    @staticmethod
    def forward(ctx, A):
        Ad = A.double()
        L, info = torch.linalg.cholesky_ex(Ad.mT @ Ad)
        if (info == 0).all():
            R = L.mT
            Q = torch.linalg.solve_triangular(R, Ad, upper=True, left=False)
        else:
            Q, R = torch.linalg.qr(Ad)
        ctx.save_for_backward(Q, R)
        return Q.to(A.dtype)

    @staticmethod
    def backward(ctx, g):
        Q, R = ctx.saved_tensors
        gd = g.double()
        M = -(gd.mT @ Q)
        M = M.tril() + M.tril(-1).mT
        return torch.linalg.solve_triangular(R.mT, gd + Q @ M, upper=False, left=False).to(g.dtype)


def row_entropy_sum(m):
    s = torch.nan_to_num(m, nan=0.0, posinf=1e5, neginf=0)
    tot = s.sum(dim=1, keepdim=True)
    tot = torch.where(tot == 0, torch.ones_like(tot), tot)
    p = torch.nan_to_num(s / tot, nan=0.0, posinf=1e5, neginf=0)
    p = torch.where(p > 0, p, 1)
    lp = torch.nan_to_num(torch.log(p), nan=0.0, posinf=1e5, neginf=0)
    res = (-(p * lp).sum(dim=1)).sum()
    return torch.nan_to_num(res, nan=0.0, posinf=0, neginf=0)


def head_mul(M, R2):
    """M (m, d_v) times block_diag of R2 (heads, h, h) on the last dimension."""
    H, h = R2.shape[0], R2.shape[1]
    return torch.bmm(M.reshape(M.shape[0], H, h).transpose(0, 1), R2).transpose(0, 1).reshape(M.shape)


def learn_rotation(W, Hess, hidden, kv, hd, T):
    dev = W["self_attn.q_proj"].device
    Wb = {n: w.to(BF) for n, w in W.items()}

    def hinv(H):
        H = H.to(BF).float()
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        damp = PERCDAMP * torch.diag(H).mean()
        d = torch.arange(H.shape[0], device=dev)
        H[d, d] += damp
        H = torch.inverse(H)
        H[d, d] += damp                                      # official quirk, see DEVIATIONS 5
        return H.to(BF)

    Hi = {g: hinv(Hess[g]) for g in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")}
    ddown = torch.diag(Hi["mlp.down_proj"]).abs()
    rep = Wb["self_attn.o_proj"].shape[1] // (kv * hd)       # shared value heads (1 for LLaMA-7B)
    nq = Wb["self_attn.o_proj"].shape[1] // hd
    Ho = torch.stack([Hi["self_attn.o_proj"][a * hd:(a + 1) * hd, a * hd:(a + 1) * hd] for a in range(nq)])
    A = torch.eye(hidden, device=dev).requires_grad_()
    B = torch.eye(hd, device=dev).repeat(kv, 1, 1).requires_grad_()

    def loss_fn(Q, R2f):
        R, R2 = Q.to(BF), R2f.to(BF)
        R2o = R2.repeat_interleave(rep, dim=0)
        dattn = (R * (Hi["self_attn.q_proj"] @ R)).sum(0).abs()
        dmlp = (R * (Hi["mlp.gate_proj"] @ R)).sum(0).abs()
        dout = (R2o * torch.bmm(Ho, R2o)).sum(1).reshape(-1).abs()
        loss = row_entropy_sum((((R.T @ Wb["mlp.down_proj"]) ** 2) / ddown).T)
        for n, den in (("self_attn.q_proj", dattn), ("self_attn.k_proj", dattn), ("mlp.gate_proj", dmlp), ("mlp.up_proj", dmlp)):
            loss = loss + row_entropy_sum(((Wb[n] @ R) ** 2) / den)
        s = (head_mul((Wb["self_attn.v_proj"] @ R).T, R2).T ** 2) / dattn
        loss = loss + (row_entropy_sum(s) + row_entropy_sum(s.T))
        s = (head_mul(R.T @ Wb["self_attn.o_proj"], R2o) ** 2) / dout
        return loss + (row_entropy_sum(s) + row_entropy_sum(s.T))

    with torch.enable_grad():
        opt = torch.optim.Adam([A, B], lr=LR)
        best = None
        for epoch in range(EPOCHS):
            opt.zero_grad()
            Q, R2 = QF.apply(A), QF.apply(B)
            loss = loss_fn(Q, R2)
            if best is None or loss.detach() < best[0]:
                best = (loss.detach(), Q.detach().clone(), R2.detach().clone())
            if epoch == 0:
                first = loss.item()
            loss.backward()
            if torch.isfinite(A.grad).all() and torch.isfinite(B.grad).all():
                torch.nn.utils.clip_grad_norm_([A, B], 1.0)
                opt.step()
    T["log"](f"entropy loss {first:.4g} -> {best[0].item():.4g}")
    return best[1], best[2], best[2].repeat_interleave(rep, dim=0)


def sparsegpt(W, H, sparsity):
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    cols = W.shape[1]
    d = torch.arange(cols, device=W.device)
    H[d, d] += PERCDAMP * torch.diag(H).mean()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, cols, BLOCK):
        i2 = min(i1 + BLOCK, cols)
        W1 = W[:, i1:i2].clone()
        Q1, Err1, Hinv1 = torch.zeros_like(W1), torch.zeros_like(W1), Hinv[i1:i2, i1:i2]
        tmp = W1 ** 2 / torch.diag(Hinv1).reshape(1, -1) ** 2
        mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    return W


def hessians(core, layer, lins, names, inps, outs, kwd):
    acc = {n: [torch.zeros(lins[n].in_features, lins[n].in_features, device=lins[n].weight.device), 0] for n in names}

    def hook(n):
        def f(m, args, o):
            a = acc[n]
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            a[0] *= a[1] / (a[1] + 1)
            a[1] += 1
            x = (2 / a[1]) ** 0.5 * x
            a[0] += x.t() @ x
        return f

    hs = [lins[n].register_forward_hook(hook(n)) for n in names]
    core.run_layer(layer, inps, outs, kwd)
    for h in hs:
        h.remove()
    return {n: a[0] for n, a in acc.items()}


@torch.no_grad()
def prune_model(model, windows, T):
    core = T["core"]
    cfg = model.config
    hidden, kv = cfg.hidden_size, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or hidden // cfg.num_attention_heads
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs = core._like(inps)
    layers = model.model.layers
    total = nnz = 0
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        lins = core.find_linears(layer)
        for norm, names in ((layer.input_layernorm, ("q_proj", "k_proj", "v_proj")), (layer.post_attention_layernorm, ("up_proj", "gate_proj"))):
            for n, lin in lins.items():
                if n.split(".")[-1] in names:
                    lin.weight.data.mul_(norm.weight.data)
            norm.weight.data.fill_(1)
        W = {n: lin.weight.data.float() for n, lin in lins.items()}
        Hess = hessians(core, layer, lins, ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"], inps, outs, kwd)
        Q, R2, R2o = learn_rotation(W, Hess, hidden, kv, hd, T)
        del Hess
        B2, B2o = torch.block_diag(*R2), torch.block_diag(*R2o)
        left = {"self_attn.v_proj": B2, "self_attn.o_proj": Q, "mlp.down_proj": Q}       # rotated W = left^T W right
        right = {n: Q for n in lins}
        right["self_attn.o_proj"], right["mlp.down_proj"] = B2o, None
        for names in GROUPS:
            H = hessians(core, layer, lins, names[:1], inps, outs, kwd)[names[0]]
            r = right[names[0]]
            H = H if r is None else r.T @ H @ r
            for n in names:
                w = W[n] if r is None else W[n] @ r
                w = left[n].T @ w if n in left else w
                w = sparsegpt(w.clone(), H, T["sparsity"])
                nnz, total = nnz + int((w != 0).sum()), total + w.numel()
                w = left[n] @ w if n in left else w
                w = w if r is None else w @ r.T
                lins[n].weight.data.copy_(w.to(lins[n].weight.dtype))
        core.run_layer(layer, inps, outs, kwd)
        inps, outs = outs, inps
        if T["progress"]:
            T["progress"](i + 1, len(layers))
        T["log"](f"denoiserotator layer {i} done")
    return {"param_ratio": (nnz + len(layers) * hidden ** 2) / total}
