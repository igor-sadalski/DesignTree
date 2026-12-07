"""NoWag-P: Wanda-style importance W_ij^2 ||X_j||_2^2 on the ROW- and COLUMN-NORMALIZED weight, lowest of the whole matrix pruned.

Paper : Liu, Chakrabarti, Li, Wang, Zhao, Yang, "NoWag: A Unified Framework for Shape Preserving Compression of Large
        Language Models", COLM 2025, arXiv 2504.14569. Algorithm 1 (normalization), Eq. (3) (normalized weighted
        Frobenius objective), Sec. 4 "Unstructured/Semi-Structured Pruning (NoWag-P)", Algorithm 5 (NoWag-P, App. "Additional
        Algorithms"), Table 5 (tab:pruning_ppl).
Code  : github.com/LawrenceRLiu/NoWag @ ab859d6a330c (papers/NoWag/code): NoWag.py (compress=prune), config/compress.yaml,
        config/compress/prune.yaml, scripts/prune.bash, scripts/generate_hessians.{bash,py}, src/sparse_compress.py,
        src/utils/{normalizer,sparse,compress}.py.

Exact official rule (one linear layer, dense fp32 weight W of shape d_out x d_in, NoWag.py:81):
  1. Normalization (Algorithm 1 = src/utils/normalizer.py normalize_init 92-141 with prune.yaml:9-15 norm_order [0, 1],
     zero [false, false], p 2; eps = 1e-5 is the signature default at normalizer.py:96, added to every norm at :118):
         r1_j = ||W[:, j]||_2 + eps            W' = W / r1          (dim 0 first = column norms, :118/:123)
         r2_i = ||W'[i, :]||_2 + eps           Wn = W' / r2         (then row norms OF THE COLUMN-NORMALIZED matrix)
     The paper's Algorithm 1 and Eq. (3) give the same order (columns, then rows of W').
  2. Importance (sparse_compress.py:149-151, criterion "wanda" of prune.yaml:7; Algorithm 5 line 2):
         S_ij = Wn_ij^2 * H_j,   H = the layer's "hessianDiag" (fp32, length d_in).
     H comes from scripts/generate_hessians.py on the UNCOMPRESSED model: every nn.Linear is wrapped in a CompressedLinear
     whose forward is the original weight (compression_parent.py:247-248) with the pre-hook hessianDiag_mean_logging
     (src/utils/compress.py:36-47), a running mean over all calibration tokens: H_j = (2 / n_tokens) * sum_t x_tj^2.
     Each decoder block sees the outputs of the DENSE previous blocks (generate_hessians.py:169-177, :231); no block is pruned
     during that pass, and every linear is then compressed independently (NoWag.py compression_worker, fig. 1 caption).
  3. Mask (src/utils/sparse.py; frac_sparse 0.5 of prune.yaml:3 is the KEPT fraction: n_sparse = int(0.5 * d_out * d_in)
     entries are kept, sparse.py:245, 272, 339; NoWag.py:275 reports n_nonzero / n_params):
         unstructured : argsort of the FLATTENED S, the int(0.5 * numel) largest kept (generate_mask 266-273) -> one
                        comparison group per weight matrix (Algorithm 5 lines 4-5: "s-th percentile of all elements").
                        The default sparse_group = -1 (sparse_compress.py:65) and stochastic False (prune.yaml:16) select
                        this branch (sparse.py:320-329).
         N:M          : S.reshape(-1, m) over the row-major matrix = m consecutive inputs of a row; the pattern [n, m] of
                        prune.bash:26 KEEPS the n largest of every m (generate_mask_pattern 296-312; Algorithm 5 lines 7-12).
  4. Result: the kept NORMALIZED weights are stored and denormalized at load (sparse.py:339, sparse_compress.py:264-265,
     normalizer.py:45-53; NoWag.py:345 cache_reconstruct(denormalize=True), :348 .to(float16)), i.e. W * M up to fp32
     rounding (Algorithm 5 line 14, W (.) M): a plain masked fp16 matrix, KIND "sparse".
Calibration of the official run: 128 RedPajama-1T windows at the model's native length (4096 for Llama-2, 8192 for Llama-3),
seed 0 (compress.yaml:15, generate_hessians.bash:3-4,12; paper Sec. 5 "Calibration dataset"); no other hyperparameter
(add_bias False, compress.yaml:20). The scale of H is irrelevant to the ranking inside one matrix (the harness's sqnorm =
sum_t x_tj^2 / n_windows = H_j * n_tokens / (2 n_windows): the same constant for every j of a layer).

Harness mapping: prune_model() with T["seq_loop"](dense_stream=True). For every decoder block the dense model's inputs
(L["dense_inps"]) are run through the still-dense block with core.Stats hooks, which gives sqnorm_j = ||X_j||_2^2 / windows on
the DENSE stream, exactly the statistic generate_hessians.py accumulated (up to the constant). The rule above is then applied
per linear (fp32 normalization + importance) and core.select_mask(S, s, "layer", prune_n, prune_m) zeroes the int(numel * s)
lowest S (unstructured) or the prune_n lowest of every prune_m consecutive inputs of a row (N:M) in the fp16 weight in place.
Paper numbers (Table 5, native 4096 context): Llama-2-7B 50 % WikiText-2 6.37 / C4 8.27 (Wanda 6.46 / 8.39); 4:8 8.04; 2:4
11.14. The paper has NO LLaMA-1-7B number (Llama-2 7B/13B/70B and Llama-3 8B/70B only).
"""
import torch

NAME = "nowag_p"
NEEDS = ("sqnorm",)
PATTERN = "unstructured"
KIND = "sparse"
VRAM = "24G"
TIMEOUT = "6h"

EPS = 1e-5          # normalizer.py:96 (normalize_init default eps), added to both norms (normalizer.py:118)
NORM_P = 2          # prune.yaml:15 (p: 2)

DEVIATIONS = """
1. Calibration data: the harness's 128 C4-train windows of 2048 tokens (seed 0) instead of 128 RedPajama-1T windows at the
   native 4096-token context (compress.yaml:15, paper Sec. 5). Rule 3 of PORTING.md; the paper's calibration ablation (App.,
   NoWag-VQ) reports C4 vs RedPajama differences of about 0.1-0.5 ppl.
2. Evaluation context: the benchmark's 2048-token perplexity, the paper's Table 5 uses 4096 (Llama-2); the paper's numbers are
   for Llama-2-7B, the benchmark model is LLaMA-1-7B.
3. Sparsity count: the harness zeroes int(numel * 0.5) weights, the official code keeps int(numel * 0.5) (identical for the
   even LLaMA shapes). Ties are broken by a stable ascending sort here and by an unstable descending argsort there.
4. N:M: the harness convention prunes prune_n of every prune_m consecutive inputs; the official pattern [n, m] keeps n of m.
   For the benchmark's 2:4 and 4:8 both read the same. Unstructured is the default here (PATTERN).
5. Statistics: ||X_j||_2^2 is accumulated by the harness's fp32 running mean over windows (Wanda's scaler_row) instead of the
   official fp32 running mean over tokens (compress.py:36-47); both equal c * sum_t x_tj^2 with one constant per layer.
6. The official code compresses every layer from saved dense weights and dense-model Hessian diagonals in parallel worker
   processes; here the same dense-stream statistics are produced inside the harness's sequential loop (the pruned stream that
   the loop also carries is not used). The weights of block b are pruned after its statistics are taken, as in the official run.
"""


def normalize(W):
    """Algorithm 1 / normalizer.normalize_init(norm_order=[0, 1], zero=[False, False], p=2): columns, then rows of W'."""
    r1 = torch.norm(W, dim=0, p=NORM_P) + EPS            # column norms, length d_in            (normalizer.py:118, dim 0)
    Wc = W / r1.unsqueeze(0)                             # (normalizer.py:123)
    r2 = torch.norm(Wc, dim=1, p=NORM_P) + EPS           # row norms of the column-normalized W' (normalizer.py:118, dim 1)
    return Wc / r2.unsqueeze(1)


def importance(W, hdiag):
    """sparse_compress.py:151: normalized_weight ** 2 * hessianDiag.unsqueeze(0), fp32; hdiag ~ ||X_j||_2^2."""
    return normalize(W.float()) ** 2 * hdiag.float().reshape(1, -1)


def dense_sqnorm(core, layer, linears, L):
    """||X_j||_2^2 / windows of every linear of the still-dense block on the DENSE model's inputs (generate_hessians.py)."""
    col = {n: core.Stats(m, ("sqnorm",)) for n, m in linears.items()}
    hs = [m.register_forward_hook((lambda n: lambda _, inp, out: col[n].add(inp[0].data, out.data))(n))
          for n, m in linears.items()]
    try:
        L["run"](layer, L["dense_inps"])
    finally:
        for h in hs:
            h.remove()
    return {n: col[n].finish()["sqnorm"] for n in linears}


def prune_model(model, windows, T):
    core, s, pn, pm = T["core"], T["sparsity"], T["prune_n"], T["prune_m"]

    def layer_fn(i, layer, L):
        hd = dense_sqnorm(core, layer, L["linears"], L)
        for name, lin in L["linears"].items():
            W = lin.weight.data
            S = importance(W, hd[name].to(W.device))
            mask = core.select_mask(S, s, "layer", pn, pm)          # True = prune: lowest S of the whole matrix / per m-group
            W[mask] = 0

    T["seq_loop"](model, windows, layer_fn, dense_stream=True, needs=NEEDS)
    return {}
