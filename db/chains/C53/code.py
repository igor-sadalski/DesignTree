"""HASSLE-free: sparse + low-rank decomposition W ~ S + B A by alternating minimisation with the full Hessian.

Paper : Makni, Behdin, Xu, Mazumder, Meng, "HASSLE-free: A unified Framework for Sparse plus Low-Rank Matrix
        Decomposition for LLMs", arXiv 2502.00899 (arXiv only). Eq. (matrix-decomposition):
        min_{S sparse, L rank <= r} || X W^T - X (S + L)^T ||_F^2, i.e. tr((W - S - L) H (W - S - L)^T), H = X^T X,
        solved by alternating minimisation (Alg. 1): S <- Prune(W - L) with the full Hessian (SparseGPT), L = B A <-
        gradient descent (Adam) on the Hessian-weighted residual in SCALED coordinates (Sec. "scaling-low-rank").
        Setting "Unstructured sparsity + fixed rank ratio" (App. B, OATS protocol): compression ratio rho, rank ratio
        kappa: r = floor(kappa (1 - rho) N_out N_in / (N_out + N_in)), nnz k = floor((1 - kappa)(1 - rho) N_out N_in).
Code  : github.com/mazumder-lab/HASSLE-free @ 07456dd1c37d (code_manifest.csv): src/run_llama.py (sparsity args 239-290,
        setting 698-754), src/new_llama.py llama_compressor_gd (31-138), src/compress.py LLM_AM_Compressor
        (add_batch 484-498, scale_sparsegpt_gd 501-562, sparsegpt_prune 72-139, low_rank_adam 41-69),
        src/models/lora_utils.py prepare_model_for_lora (396-454). Run config: src/scripts/*_scale_sparsegpt_sparsity_
        fixed_rank_ratio/llama3-sparsegpt.sbatch: --lora_config scale-sparsegpt-gd --compression_ratio rho --rank_ratio 0.3
        --prunen 0 --prunem 0 --seqlen 2048 --nsamples 128 --am_iters 80 --percdamp 0.005 --hess_diag True
        --hess_percdamp 0.005 --gd_lr_init 1e-2 --gd_iters 50 --seed 42 --bf16 True --tf32 True --lora_alpha default 16.

Exact official rule (unstructured, scale-sparsegpt-gd), sequentially over the decoder layers with the 128 random
2048-token C4-train windows (seed 0, get_c4 of new_llama.py = the Wanda/SparseGPT loader) pushed through the already
compressed layers (llama_compressor_gd 77-136; the LoRA layers hold base = S and lora_B lora_A * scaling = L):
  sparsity of the sparse part  s = rho + kappa - rho kappa              (run_llama.py 738-739; rho 0.5, kappa 0.3 -> 0.65)
  rank per linear              r = floor(kappa (1 - rho) d_out d_in / (d_out + d_in))      (lora_utils.py 434)
  Hessian                      H = 2/n sum_windows X^T X, fp32 running mean (add_batch, SparseGPT form)
  LoRA init (peft)             A = kaiming_uniform(a=sqrt 5) (r x d_in) = U(-1/sqrt(d_in), 1/sqrt(d_in)); B = 0 (d_out x r);
                               scaling = lora_alpha / r = 16 / r; the solver works on A sqrt(scaling), B sqrt(scaling)
  scale_sparsegpt_gd:
    dead = diag(H) == 0; H[dead, dead] = 1
    damp = hess_percdamp * diag(H) + percdamp * mean(diag(H));  H += diag(damp)   (hess_diag True; in place -> self.H)
    XtX = H (damped);  Hinv = cholesky(cholesky_inverse(cholesky(H)), upper=True)   (once per linear)
    X_norm = sqrt(diag XtX);  scaled_XtX = XtX / X_norm / X_norm^T
    for it in range(am_iters = 80):
        S = sparsegpt_prune(H, Hinv, W - B A, sparsity = s, blocksize 128)    OBS column loop with Hinv, the block
            threshold tmp <= sort(tmp)[int(numel_block * s)] on tmp = W1^2 / diag(Hinv1)^2 (compress.py 92-133);
            compress.py 139 casts to layer.weight.data.dtype, which is fp32 in the official run (see dtype below)
        A, B = low_rank_adam(scaled_XtX, (W - S) * X_norm, A * X_norm, B, lr = 1e-2 / (it + 10), 50 Adam steps):
            loss = 1/2 tr(D scaled_XtX D^T), D = (W - S) X_norm - B A;  restart with lr / 10 on nan/inf
        A = A / X_norm
        true_loss = 1/2 tr(M H M^T), M = W - S - B A  (H damped); keep the (S, A, B) with the smallest true_loss
    write back base = S*, lora = (A*, B*) / sqrt(scaling)      -> effective weight S* + B* A*
  randomized_svd (compress.py 21-38) is defined but unused on this path; the ALPS variant (scale-alps-gd) is not ported.
  dtype: the sbatch passes no --torch_dtype, so run_llama.py 556-569 loads the model with torch_dtype=None = fp32
  (--bf16 True only configures the unused HF Trainer; nothing casts the model): weights, LoRA factors, the calibration
  stream and the evaluation are fp32 in the official run, with TF32 matmuls (--tf32 True).

Harness mapping: prune_model(model, windows, T) runs T["seq_loop"](needs=("gram",)); gram = (sum_tokens x x^T) / windows
so H = 2 * gram exactly (same accumulation as the official running mean up to fp32 rounding); the fp32 solver above runs
per linear and writes the dense effective weight S + B A into lin.weight (fp16). KIND = "sparse+lowrank";
cost["param_ratio"] = sum(nnz(S) + r (d_in + d_out)) / sum(numel) ~= 0.5 = the method's own 50 % compression setting.

DEVIATIONS (each with its reason):
  1. Stored form: the official model keeps S and the LoRA factors as separate fp32 modules and evaluates
     S x + (B A x) scaling; here the dense sum S + B A is stored in one fp16 matrix (the harness holds one weight per
     linear; cost["param_ratio"] reports the real storage of the decomposition).
  2. Model dtype fp16 (harness) instead of fp32: W is fp16-rounded before the fp32 solver, the calibration stream through
     the compressed layers and the stored result are fp16 (the official run is fp32 end to end). TF32 matmuls: the
     official job sets --tf32 True (TrainingArguments.__post_init__ turns torch.backends.cuda.matmul.allow_tf32 on after
     compress.py had turned it off at import). This file enables TF32 for the duration of prune_model and restores the
     previous flags, so the Adam loss/gradient matmuls run in the official precision (and 8x faster than fp32).
  3. 1/2 tr(D X D^T) is evaluated as 1/2 sum((D @ X) * D) (same value and gradient for symmetric X; avoids the
     d_out x d_out product). Same for true_loss.
  4. LoRA A init: the official draws A from torch's global RNG after set_seed(42) and the model load; here a
     torch.Generator seeded SEED + layer index per decoder layer (same distribution, different draw).
  5. Calibration windows identical in protocol (128 x 2048 C4-train, seed 0); the official LLaMA-3 tokeniser/documents
     differ from LLaMA-1's, which is the benchmark's model anyway. Printouts of per-iteration losses are reduced to one
     log line per linear.
  6. No N:M path (the benchmark cell is unstructured; the official N:M setting uses a different rank formula).
Paper value: none for LLaMA-7B (LLaMA-1); the unstructured + kappa = 0.3 setting is reported for Llama3-8B / Llama3.2-3B
at rho = 0.6/0.7/0.8 only (WikiText-2 15.66 / 49.13 / 265.28 for Llama3-8B, Table supp-slr-unstructured).
"""
import math
import time

import torch

NAME = "hassle_free"
KIND = "sparse+lowrank"
VRAM = "30G"
TIMEOUT = "12h"

RANK_RATIO = 0.3                  # --rank_ratio 0.3 (kappa; OATS default for Llama3-8B)
AM_ITERS = 80                     # --am_iters 80 (T_AM, paper App. "default value in OATS")
GD_ITERS = 50                     # --gd_iters 50 (T_LR)
GD_LR = 1e-2                      # --gd_lr_init 1e-2 (eta), used as lr / (it + 10)
PERCDAMP = 0.005                  # --percdamp 0.005
HESS_DIAG = True                  # --hess_diag True
HESS_PERCDAMP = 0.005             # --hess_percdamp 0.005
LORA_ALPHA = 16                   # lora_utils.prepare_model_for_lora default
BLOCKSIZE = 128                   # sparsegpt_prune default
SEED = 42                         # --seed 42
LOG = []


def sparsegpt_prune(H, Hinv, W_diff, sparsity, blocksize=BLOCKSIZE):
    """compress.py 72-139, unstructured branch (prunen = prunem = 0), fp32; returns the pruned fp32 matrix."""
    W = W_diff.clone().float()
    rows, columns = W.shape
    dead = torch.diag(H) == 0
    W[:, dead] = 0
    Losses = torch.zeros(rows, device=W.device)
    mask = None
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Losses1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        if mask is not None:
            mask1 = mask[:, i1:i2]
        else:
            tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
            thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
            mask1 = tmp <= thresh
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            Losses1[:, i] = (w - q) ** 2 / d ** 2
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        Losses += torch.sum(Losses1, 1) / 2
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    return W


def low_rank_adam(rescaled_XTX, rescaled_W_diff, init_A, init_B, max_iter=GD_ITERS, lr_init=1e-4):
    """compress.py 41-69: Adam on 1/2 tr(D XtX D^T), D = W_diff - B A (deviation 3: trace via elementwise sum)."""
    with torch.enable_grad():
        A = init_A.clone().requires_grad_(True)
        B = init_B.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([A, B], lr=lr_init)
        for it in range(max_iter):
            optimizer.zero_grad()
            W_diff = rescaled_W_diff - B @ A
            loss = 0.5 * torch.sum((W_diff @ rescaled_XTX) * W_diff)
            if torch.isnan(loss) or torch.isinf(loss):
                lr_init /= 10
                A = init_A.clone().requires_grad_(True)
                B = init_B.clone().requires_grad_(True)
                optimizer = torch.optim.Adam([A, B], lr=lr_init)
                continue
            loss.backward()
            optimizer.step()
        return A.detach(), B.detach()


@torch.no_grad()
def scale_sparsegpt_gd(W_old, H, rank, sparsity, gen, n_iters=AM_ITERS, max_iter=GD_ITERS, lr_init=GD_LR,
                       percdamp=PERCDAMP, hess_diag=HESS_DIAG, hess_percdamp=HESS_PERCDAMP, lora_alpha=LORA_ALPHA):
    """compress.py 501-562 on one fp32 weight W_old (d_out x d_in) with H = 2/n sum X^T X (fp32, modified in place).
    Returns (S, A, B, info) with the effective weight S + B @ A."""
    d_out, d_in = W_old.shape
    dev = W_old.device
    scale_sqrt = math.sqrt(lora_alpha / rank)                                       # peft scaling = alpha / r
    A = (torch.rand(rank, d_in, generator=gen) * 2 - 1).to(dev) / math.sqrt(d_in) * scale_sqrt   # kaiming_uniform(a=sqrt5)
    B = torch.zeros(d_out, rank, device=dev)                                        # lora_B zeros
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    if not hess_diag:
        damp = percdamp * torch.mean(torch.diag(H))
    else:
        damp = hess_percdamp * torch.diag(H) + percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(d_in, device=dev)
    H[diag, diag] += damp
    XtX = H.clone()
    Hc = torch.linalg.cholesky(H)
    Hc = torch.cholesky_inverse(Hc)
    Hinv = torch.linalg.cholesky(Hc, upper=True)
    del Hc
    X_norm = torch.diag(XtX).sqrt()
    scaled_XtX = XtX / X_norm
    scaled_XtX = (scaled_XtX.T / X_norm).T
    best = {"loss": float("inf")}
    for it in range(n_iters):
        S = sparsegpt_prune(H, Hinv, W_old - B @ A, sparsity)        # fp32 (official model dtype is fp32 too)
        A, B = low_rank_adam(scaled_XtX, (W_old - S) * X_norm, A * X_norm, B, lr_init=lr_init / (it + 10),
                             max_iter=max_iter)
        A = A / X_norm
        M = W_old - S - B @ A
        true_loss = (0.5 * torch.sum((M @ H) * M)).item()
        if true_loss < best["loss"]:
            best = {"loss": true_loss, "S": S.clone(), "A": A.clone(), "B": B.clone(), "it": it}
    info = {"best_it": best["it"], "best_loss": best["loss"], "rank": rank,
            "nnz": int((best["S"] != 0).sum().item())}
    return best["S"], best["A"], best["B"], info


def prune_model(model, windows, T):
    if T["prune_n"]:
        raise NotImplementedError("HASSLE-free port covers the unstructured + fixed-rank-ratio setting only")
    rho, kappa = T["sparsity"], RANK_RATIO
    sparsity = rho + kappa - rho * kappa                       # run_llama.py 739
    log = T["log"]
    LOG.clear()
    tot = {"numel": 0, "nnz": 0, "lowrank": 0}
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = True               # --tf32 True (deviation 2)
    torch.backends.cudnn.allow_tf32 = True

    def layer_fn(i, layer, L):
        gen = torch.Generator().manual_seed(SEED + i)
        for name, lin in L["linears"].items():
            t0 = time.perf_counter()
            W = lin.weight.data
            d_out, d_in = W.shape
            rank = math.floor(kappa * (1 - rho) * (d_out * d_in) / (d_out + d_in))     # lora_utils.py 434
            H = (L["stats"][name]["gram"] * 2).to(W.device, torch.float32)              # 2/n sum X^T X
            L["stats"][name]["gram"] = None
            S, A, B, info = scale_sparsegpt_gd(W.float(), H, rank, sparsity, gen)
            W.copy_((S + B @ A).to(W.dtype))
            tot["numel"] += d_out * d_in
            tot["nnz"] += info["nnz"]
            tot["lowrank"] += rank * (d_in + d_out)
            info.update(layer=i, name=name, seconds=time.perf_counter() - t0,
                        sparse_sparsity=1 - info["nnz"] / (d_out * d_in))
            LOG.append(info)
            log(f"hassle layer {i} {name}: rank {rank}, S sparsity {info['sparse_sparsity']:.4f}, best AM it "
                f"{info['best_it']}, loss {info['best_loss']:.4g}, {info['seconds']:.0f}s")
            del H, S, A, B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        T["seq_loop"](model, windows, layer_fn, needs=("gram",))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    ratio = (tot["nnz"] + tot["lowrank"]) / tot["numel"]
    log(f"hassle done: stored-parameter ratio {ratio:.4f} (sparse {tot['nnz'] / tot['numel']:.4f} + "
        f"low-rank {tot['lowrank'] / tot['numel']:.4f})")
    return {"param_ratio": ratio, "sparse_part_sparsity": 1 - tot["nnz"] / tot["numel"],
            "lowrank_param_ratio": tot["lowrank"] / tot["numel"], "rank_ratio": kappa, "am_iters": AM_ITERS}
