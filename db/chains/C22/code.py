"""DSF (Double Sparse Factorization): W ~ A B with two sparse factors, found by alternating ADMM; the output-side (left) factor is then refitted on
the calibration Hessian.

Paper : Boza & Macko, "Two Sparse Matrices are Better than One: Sparsifying Neural Networks with Double Sparse Factorization", ICLR 2025,
        arXiv 2409.18850 (Tab. tab:llm: LLaMA-1-7B 50 % density WikiText-2 6.12, without finalization 6.17)
Code  : github.com/usamec/double_sparse @ 81826889b2b5, doublesparse.py (find_other2 14-66, factorizeT 76-109, factorizef 112-153,
        finalize 155-179, factorize 182-197) driven by llama.py llama_sequential with default flags (python llama.py <model> c4 --sparsity 0.5)

Exact rule, per decoder linear, sequentially over the layers (one group with all linears: --true-sequential off):
  H       SparseGPT Hessian 2/N sum X^T X (add_batch 215-229)
  scale   W_n = W * (sqrt(diag H) + 1e-8) (input-norm scaled), small side = n; the rectangular/square case is transposed when rows >= cols
  budget  asp = 0.16 (square) / 0.25 (rectangular) (factorize 183-186; paper Sec. 5.1); nnz(A) = int(n^2 asp);
          nnz(B) = int(numel * (1 - sparsity) - nnz(A))
  init    A = I; B = magnitude pruning of W_n to nnz(B)/2 nonzeros
  40 outer iterations (default of factorizef): rho_start = min(1, itt / 37)^3; A step then B step (code order; the paper's Algorithm 1
          solves B first), each find_other2: normalise the columns of
          the fixed factor, ADMM (5 iterations, rho = 1, ridge 1e-2 * mean diag, global magnitude mask refreshed in the first 2 iterations)
  final   finalize (155-179): y = A_b (B_b x). 20 ADMM iterations (rho = 1) on the output-side (left) factor A_b with its mask fixed and B_b held,
          minimising tr((W - A_b B_b) H (W - A_b B_b)^T). A_b is the small square factor A when rows < cols; when rows >= cols (square included)
          it is the larger factor B^T, so the 16 % / 25 % factor A (rescaled, transposed) is the one held fixed.
          W <- A_c B_b (dense product written to lin.weight). Stored = nnz(A_c) + nnz(B_b) = 50 % (values only: the second sparsity mask is not
          counted, as in the paper's density; the paper gives 7.7 GiB for DSF vs 7.3 GiB for one mask on Llama-2-7B at 50 %, Sec. 4.4).
"""
import torch

DEVIATIONS = """
1. Harness gram (sum / windows) * 2 instead of the running 2/N average of add_batch (same Hessian up to rounding).
2. prune-time prints and entropy statistics dropped; torch.cuda.synchronize dropped. The arithmetic (fp32, torch.inverse, full sorts) is the
   official code's. Product written in fp16 (as official: .to(layer dtype)).
3. The mask thresholds use `> sorted[k]` exactly as the code, so nnz can differ from the target by ties.
4. The --fix-mask, --no-final and --true-sequential branches of llama.py (all off in the official command, so this is the default DSF row, 6.12)
   and --percdamp (never used by the official DSF code) are dropped.
5. Harness-wide: transformers 5 with sdpa attention (README: transformers 4.35.2, no sdpa for LLaMA) and --act_device cpu: fp16 rounding only. C4 windows
   tokenized with the default (fast) AutoTokenizer (official datautils.get_tokenizer: LlamaTokenizer, use_fast=False): some windows may differ.
6. Harness-wide: sparsity_actual and storage in result.json describe the dense product A_c B_b; only prune_cost.param_ratio is the DSF density."""
NAME = "dsf"
KIND = "factorized"
VRAM = "32G"
TIMEOUT = "10h"


def find_other2(A, W, nnz, Z, U, reg, rho_start, iters=5, prune_iters=2):
    XX = A.T.matmul(A)
    norm2 = torch.diag(XX).sqrt() + 1e-8
    An = A / norm2
    XX = An.T.matmul(An)
    XX += torch.diag(torch.ones_like(XX.diag())) * XX.diag().mean() * reg
    rho = 1
    XY = An.T.matmul(W)
    eye = torch.eye(XX.shape[1], device=XX.device)
    XXinv = torch.inverse(XX + eye * rho)
    XXinv2 = torch.inverse(XX + eye * rho_start)
    U = U * norm2.unsqueeze(1)
    Z = Z * norm2.unsqueeze(1)
    B = XXinv2.matmul(XY + rho_start * (Z - U))
    bsparsity = min(0.99, 1 - nnz / B.numel())
    for itt in range(iters):
        if itt < prune_iters:
            thres = (B + U).abs().flatten().sort()[0][int(B.numel() * bsparsity)]
            mask = (B + U).abs() > thres
        Z = (B + U) * mask
        U = U + (B - Z)
        B = XXinv.matmul(XY + rho * (Z - U))
    return Z / norm2.unsqueeze(1), U / norm2.unsqueeze(1)


def mag_prune(W, sp):
    thres = W.abs().flatten().sort()[0][int(W.numel() * sp)]
    return W * (W.abs() > thres)


def alternate(Wn, nza, nzb, iters=40):
    Az = torch.eye(Wn.shape[0], device=Wn.device)
    Au = torch.zeros_like(Az)
    Bz = mag_prune(Wn, 1 - nzb / 2 / Wn.numel())
    Bu = torch.zeros_like(Bz)
    for itt in range(iters):
        rho_start = min(1.0, itt / (iters - 3)) ** 3
        Az, Au = (x.T for x in find_other2(Bz.T, Wn.T, nza, Az.T, Au.T, reg=1e-2, rho_start=rho_start))
        Bz, Bu = find_other2(Az, Wn, nzb, Bz, Bu, reg=1e-2, rho_start=rho_start)
    return Az, Bz


def finalize(XXb, W, Ab, Bb):
    mask = (Ab != 0).T
    XX = Bb.matmul(XXb).matmul(Bb.T)
    XY = Bb.matmul(XXb).matmul(W.T)
    norm2 = torch.diag(XX).sqrt() + 1e-8
    XX = XX / norm2 / norm2.unsqueeze(1)
    XY = XY / norm2.unsqueeze(1)
    Ax = (Ab * norm2).T.clone()
    rho = 1
    XXinv = torch.inverse(XX + torch.eye(XX.shape[1], device=XX.device) * rho)
    U = torch.zeros_like(Ax)
    for _ in range(20):
        Z = (Ax + U) * mask
        U = U + (Ax - Z)
        Ax = XXinv.matmul(XY + rho * (Z - U))
    return Z.T / norm2


def factorize(W, H, sparsity):
    asp = 0.16 if W.shape[0] == W.shape[1] else 0.25
    n = min(W.shape)
    nza = int(n ** 2 * asp)
    nzb = int(W.numel() * (1 - sparsity) - nza)
    norm = H.diag().sqrt() + 1e-8
    if W.shape[0] >= W.shape[1]:                 # factorizeT on W^T: left factor A is on the input side
        Az, Bz = alternate(W.T * norm.unsqueeze(1), nza, nzb)
        Ab, Bb = Bz.T, (Az / norm.unsqueeze(1)).T
    else:
        Az, Bz = alternate(W * norm, nza, nzb)
        Ab, Bb = Az, Bz / norm
    Ac = finalize(H, W, Ab, Bb)
    return Ac.matmul(Bb), int((Ac != 0).sum() + (Bb != 0).sum())


@torch.no_grad()
def prune_model(model, windows, T):
    torch.backends.cuda.matmul.allow_tf32 = False
    stored = total = 0

    def layer_fn(i, layer, L):
        nonlocal stored, total
        for name, lin in L["linears"].items():
            W = lin.weight.data
            W2, nnz = factorize(W.float(), 2 * L["stats"][name].pop("gram"), T["sparsity"])
            W.copy_(W2.to(W.dtype))
            stored, total = stored + nnz, total + W.numel()

    T["seq_loop"](model, windows, layer_fn, needs=("sqnorm", "gram"))
    return {"param_ratio": stored / total}
