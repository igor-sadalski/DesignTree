"""JSQ: Joint Sparsification and Quantization. Per block: SAR-metric pruning (Wanda term + rho * activation-range term) of every linear,
then SmoothQuant smoothing (alpha 0.5) and W8A8 fake quantization (per-channel weights, per-token activations).

Paper : Jinyang Guo, Jianyu Wu, Zining Wang, Jiaheng Liu, Ge Yang, Yifu Ding, Ruihao Gong, Haotong Qin, Xianglong Liu, "Compressing Large
        Language Models by Joint Sparsification and Quantization", ICML 2024, PMLR 235:16945-16957 (no arXiv version). Eqs. (3)-(5),
        Algorithm 1, Tables 1-3.
Code  : github.com/uanu2002/JSQ @ ed50ece38c51 (code_manifest.csv): main.py, jsq/prune.py joint_pq (9-126), jsq/utils.py clip_matrix (7-47)
        and generate_ss (129-141), jsq/layerwrapper.py WrappedGPT (148-182 of the concatenated listing = add_batch), jsq/smooth.py
        smooth_ln_fcs / smooth_layer, jsq/quantize.py quantize_layer, jsq/fake_quant.py W8A8Linear.

Exact official rule (joint_pq), sequentially over the decoder blocks, 128 C4-train windows of 2048 tokens pushed through the pruned blocks:
  hooks (prune.py:60-65): the input X of every linear of the block is first clipped, clip_matrix(X, abs=True, 0, clip_h=0.01): over the whole
      window tensor, t = the int(0.01 * numel)-th largest |x|, X <- clamp(X, -t, t) (utils.py:24-47). The clipped X feeds
      WrappedGPT: scaler_row = mean over windows of sum over tokens of x_j^2 (Wanda), inp_sum = sum over windows of X (tokens x cols),
      inp_num = number of windows;  and act_scales[name] = max over tokens of |X| per column (stat_tensor 50-58).
      The layer output itself is computed from the UNclipped input (the hook only sees a copy).
  metric (prune.py:84-89): S = |W| * sqrt(scaler_row) + rho * A, with A = generate_ss(inp_sum / inp_num, W) (utils.py:129-141):
      Xbar = mean input (tokens x cols); for every input column i, Y^(i) = Xbar (W with column i zeroed)^T and A[j, i] = max_t Y^(i)_tj
      - min_t Y^(i)_tj (= Eq. 3: the range of output j when the single weight W_ji is removed); inf -> 100. Computed in the model dtype.
  prune (98-104): in every row the int(cols * 0.5) lowest S are zeroed (stable sort). sparsity_type is NOT passed: main.py:10 calls
      joint_pq(args, model, tokenizer) without prune_n / prune_m, so the official code always runs unstructured (prune.py:9 defaults 0, 0).
  next-block inputs (106-113): recomputed with the PRUNED, not yet smoothed / quantized block.
  smooth (117, smooth.py smooth_layer / smooth_ln_fcs): s = (act_scale^0.5 / max_rows|W|^0.5).clamp(1e-5) over [q, k, v] (scales of the
      q_proj input) and over [gate, up] (gate_proj input); input_layernorm / post_attention_layernorm weight /= s, those linears' W *= s.
  quantize (120, quantize.py quantize_layer, fake_quant.py): every linear -> W8A8Linear: W <- round(W / d) d with d = max_j |W_ij| / 127 per
      output row; at inference the input of every linear is fake-quantized per token (absmax, 8 bits) and the outputs of q, k, v too.
Hyperparameters (main.py): nsamples 128 (24), seqlen 2048 (25), sparsity_ratio 0.5 (26), clip_l 0.0 (32; prune.py:62 passes 0 anyway),
  clip_h 0.01 (33), abs True (34, store_false), rho 2.1 (35), nbits 8 (36); alpha 0.5 (prune.py:117); per_channel weights, per_token
  activations, quantize_bmm_input True (quantize.py:325). Paper setting ported: Table 2 "Unstructured" row for LLaMA-7B = 50 % unstructured
  + 8 bits (model size 3.2 G = 12.6 G x 0.5 x 8/16), WikiText 11.45 under the paper's own evaluation (dense LLaMA-7B 9.42 there, not 5.68).

Harness mapping: prune_model + T["seq_loop"] (stats pass on the pruned stream, then layer_fn, then the loop re-runs the block). Smoothing and
quantization of block i are applied at the start of layer_fn(i + 1) (and for the last block after the loop), i.e. after block i's outputs
were recomputed, exactly the official order. lin.weight holds the smoothed, pruned, fake-quantized weight; the RMSNorm weights are divided by
s; the activation / output fake quantization is a forward pre-hook / forward hook that STAYS on the model, so the harness evaluates W8A8.
"""
import torch

DEVIATIONS = """
1. KIND "sparse+quantized" (PORTING.md rule 4): 50 % unstructured zeros (plus the weights that 8-bit rounding sends to 0) in an 8-bit fake-quantized
   matrix, W8A8 at inference (activation hooks stay registered, like DuoGPT). Not comparable with fp16 sparse rows. cost["param_ratio"] =
   nonzero weights / weights (~0.5, kept at 8 bits); cost["bits_vs_fp16"] = (nnz * 8 + 16 per row scale) / (16 * weights) (~0.25, no index
   overhead). The RMSNorm weights are changed by the smoothing (part of the method).
2. Model dtype: official loads bf16 (main.py:8); the benchmark runs fp16. Everything the official code does in the model dtype is done in fp16
   here: smoothing, weight / activation fake quantization, the rho * A term. Clipping thresholds and clamps are exact in either dtype.
3. A (generate_ss) is computed as Y - Xbar_:,i W_:,i^T from one fp32 product Y = Xbar W^T, column chunks at a time, instead of one deepcopy
   and one full matmul per input column (utils.py:132-139; same quantity, ~10^3x less work). The per-column outputs are then rounded to the
   model dtype and max - min is taken in that dtype, as the official bf16 matmul output and subtraction do (SAR_FP32 = True keeps fp32).
   Official inp_sum is accumulated in bf16 over 128 windows; here in fp32 and rounded to fp16 once (Xbar).
   Activation fake quantization is out of place (hooks); W8A8Linear quantizes its input in place (fake_quant.py:384-391), so k/v (up) see
   the input already quantized by q (gate); re-quantizing a quantized tensor is the identity up to fp rounding.
   Verified: with an fp32 tiny LLaMA and SAR_FP32 = True the port is bit-identical (masks, weights, norms, logits) to a literal
   transcription of joint_pq + smooth_layer + quantize_layer (W8A8Linear modules).
4. act_scales: the official stat_tensor tests `name in act_scales` while storing under `model.layers.i.<name>`, so the test is always false
   and act_scales holds the max |x| of the LAST calibration window only, not of all 128 (prune.py:50-58). Kept as released (code decides);
   ACT_SCALES_ALL_WINDOWS = True gives the SmoothQuant max over all windows.
5. Paper against code, the code is followed: (a) rho = 2.1 (main.py:35), paper lambda = 2 (Sec. 3.2, Table 6). (b) The paper's search-based
   activation editor (Eq. 5, editing strength r in {0, 4e-5, ..., 7e-5} chosen per layer by simulated annealing, T 300 -> 10, Algorithm 1)
   is not in the repository; the code clips the top 1 % |x| of every window (clip_h 0.01) and only for the statistics (metric, smoothing
   scales), not at inference. (c) No sparsity / bit-width search per layer: uniform 50 % and 8 bits, as main.py.
6. As released, joint_pq reads model.seqlen, which main.py never sets (AttributeError on a plain HF LLaMA); 2048 = main.py --seqlen default
   and the paper's input length. main.py uses device_map "auto" over --ngpu 8; one GPU here, same arithmetic.
7. Harness-wide (PORTING rule 3): the benchmark's 128 C4-train windows (Wanda loader, seed 0); official get_c4 reads the same shard
   c4-train.00000-of-01024 with random.seed(0) and the same > seqlen rule. Evaluation: harness WikiText-2 test / C4 perplexity at 2048
   tokens; the paper reports lm-eval-harness WikiText (dense LLaMA-7B 9.42), so the paper's 11.45 is not on the harness scale."""
NAME = "jsq-w8a8"
KIND = "sparse+quantized"
VRAM = "30G"
TIMEOUT = "3h"
CLIP_H, RHO, NBITS, ALPHA = 0.01, 2.1, 8, 0.5       # main.py:33, 35, 36; prune.py:117
SAR_FP32 = False                                   # deviation 3: False = model-dtype rounding of the per-column outputs, as released
ACT_SCALES_ALL_WINDOWS = False                     # deviation 4: False = last window only, as released
CHUNK_ELEMS = 2 ** 27                              # memory budget of one (tokens x columns x rows) block of generate_ss


# ------------------------------------------------------------------- statistics on the clipped inputs (hook of prune.py:60-65)
def clip(x):
    """clip_matrix(x, abs=True, clip_l=0, clip_h=CLIP_H) on one window's input (utils.py:24-47)."""
    k = int(CLIP_H * x.numel())
    if k == 0:
        return x
    t = torch.topk(x.abs().flatten(), k).values[-1]
    return torch.clamp(x, -t, t)


def _init(cols, device):
    return {"sum": None, "sq": torch.zeros(cols, device=device), "n": 0, "amax": None}


def _update(st, x):
    x = clip(x)
    st["sum"] = x.clone() if st["sum"] is None else st["sum"].add_(x)                 # inp_sum, inp_num (layerwrapper add_batch)
    st["sq"] *= st["n"] / (st["n"] + 1)
    st["n"] += 1
    st["sq"] += torch.norm(x.t(), p=2, dim=1) ** 2 / st["n"]                            # scaler_row
    m = x.abs().amax(0)
    st["amax"] = m if st["amax"] is None or not ACT_SCALES_ALL_WINDOWS else torch.maximum(st["amax"], m)
    return st


def _finish(st, tokens, windows):
    return {"mean_inp": st["sum"] / st["n"], "scaler_row": st["sq"], "act_scale": st["amax"]}


EXTRA = {"jsq": (_init, _update, _finish)}


# ------------------------------------------------------------------- SAR metric (prune.py:84-89, utils.generate_ss)
@torch.no_grad()
def generate_ss(xbar, W, dtype):
    """A[j, i] = range over tokens of (Xbar W_i0^T)_:,j with W_i0 = W with column i zeroed; in the model dtype unless SAR_FP32."""
    xbar = xbar.to(dtype).float()                       # official activation tensor is in the model dtype
    Wf = W.float()
    Y = xbar @ Wf.t()                                   # tokens x rows
    T, rows = Y.shape
    ss = torch.empty_like(Wf)
    step = max(1, CHUNK_ELEMS // (T * rows))
    for c0 in range(0, Wf.shape[1], step):
        c1 = min(c0 + step, Wf.shape[1])
        Z = Y.unsqueeze(1) - xbar[:, c0:c1].unsqueeze(2) * Wf[:, c0:c1].t().unsqueeze(0)   # tokens x cols x rows
        if not SAR_FP32:
            Z = Z.to(dtype)
        ss[:, c0:c1] = (Z.amax(0) - Z.amin(0)).float().t()
    ss = torch.where(torch.isinf(ss), torch.full_like(ss, 100.0), ss)
    return ss if SAR_FP32 else ss.to(dtype)


# ------------------------------------------------------------------- smoothing + W8A8 fake quantization (smooth.py, fake_quant.py)
@torch.no_grad()
def smooth_ln_fcs(ln, fcs, act_scales):
    dtype = fcs[0].weight.dtype
    act_scales = act_scales.to(device=fcs[0].weight.device, dtype=dtype)
    weight_scales = torch.cat([fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0).max(dim=0)[0].clamp(min=1e-5)
    scales = (act_scales.pow(ALPHA) / weight_scales.pow(1 - ALPHA)).clamp(min=1e-5).to(dtype)
    ln.weight.div_(scales)
    if getattr(ln, "bias", None) is not None:
        ln.bias.div_(scales)
    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))


def absmax_quant(t, dim=-1):
    """quantize_weight_per_channel_absmax / quantize_activation_per_token_absmax (same formula), out of place."""
    scales = t.abs().amax(dim=dim, keepdim=True).clamp(min=1e-5) / (2 ** (NBITS - 1) - 1)
    return (t / scales).round() * scales


def _act_pre(m, args):
    return (absmax_quant(args[0]),) + tuple(args[1:])


def _out_q(m, args, out):
    return absmax_quant(out)


@torch.no_grad()
def finalize(layer, lins, scales):
    """smooth_layer(layer, act_scales, 0.5) then quantize_layer(layer, nbits) for one LLaMA decoder block."""
    a, mlp = layer.self_attn, layer.mlp
    smooth_ln_fcs(layer.input_layernorm, [a.q_proj, a.k_proj, a.v_proj], scales["self_attn.q_proj"])
    smooth_ln_fcs(layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj], scales["mlp.gate_proj"])
    for name, lin in lins.items():
        lin.weight.data.copy_(absmax_quant(lin.weight.data))                            # per output channel
        lin.register_forward_pre_hook(_act_pre)                                         # per-token input quantization
        if name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            lin.register_forward_hook(_out_q)                                           # quantize_output (bmm inputs)


@torch.no_grad()
def prune_model(model, windows, T):
    pending = []

    def layer_fn(i, layer, L):
        while pending:
            finalize(*pending.pop())                                                    # block i-1: its outputs are already computed
        for name, lin in L["linears"].items():
            st = L["stats"][name]["jsq"]
            W = lin.weight.data
            metric = W.abs() * torch.sqrt(st["scaler_row"].reshape(1, -1)) + (RHO * generate_ss(st["mean_inp"], W, W.dtype)).float()
            idx = torch.sort(metric, dim=-1, stable=True)[1][:, :int(W.shape[1] * T["sparsity"])]
            W[torch.zeros_like(metric, dtype=torch.bool).scatter_(1, idx, True)] = 0
        pending.append((layer, dict(L["linears"]), {n: L["stats"][n]["jsq"]["act_scale"] for n in ("self_attn.q_proj", "mlp.gate_proj")}))

    T["seq_loop"](model, windows, layer_fn, extra=EXTRA)
    while pending:
        finalize(*pending.pop())
    nnz = total = bits = 0
    for layer in model.model.layers:
        for lin in T["core"].find_linears(layer).values():
            nz = int((lin.weight.data != 0).sum())
            nnz, total, bits = nnz + nz, total + lin.weight.numel(), bits + nz * NBITS + 16 * lin.weight.shape[0]
    return {"param_ratio": nnz / total, "bits_vs_fp16": bits / (16 * total), "weight_bits": NBITS, "act_bits": NBITS}
