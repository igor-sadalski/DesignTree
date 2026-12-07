"""OBR (Optimal Brain Restoration), pruning-only: Wanda mask + closed-form restoration of the kept weights, row by row.

Paper : Guo, Li, Benini, "Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs", ICLR 2026 (arXiv 2509.11177);
        Sec. "OBR for pruning" (w_R += H_RR^-1 H_RE w_E) and the discussion "OBR for Pruning Only" (WANDA+OBR, figure only)
Code  : github.com/csguoh/OBR @ 960913ce40e6, QuaRot/obr_utils.py OBR_Wrapper.add_batch (82-93), optimal_brain_restoration (186-257),
        driver obr_fwrd (270-384), QuaRot/prune_utils.py wanda_pruning (6-24)

Exact rule, per decoder linear, sequentially over the layers and, within a layer, over the groups (k,v,q), (o), (up,gate), (down) with fresh
statistics after every group (obr_utils.py:317-322):
  H       2/N sum over windows X^T X (running average); scaler_row = sum over windows w = 1..N of ||x_j||^2 / w
          (obr_utils.py:91: the code never multiplies by (w-1)/w, so this is NOT Wanda's mean; reproduced, see DEVIATIONS 5)
  damp    dead inputs: H_jj = 1, W_:j = 0; H += 0.01 * mean(diag H) * I (191-198)
  mask    per row prune the int(di * 0.5) lowest |W| sqrt(scaler_row) (stable sort)  (199, prune_utils.py)
  restore per row with kept set I, pruned set Z: w_I += H_II^{-1} H_IZ w_Z (Cholesky)  (207-223)
  With w_bits = 16 the quantizer is the identity (quant_utils.py: ready() is False), so quantize_one_row returns its input, the second
  compensation (225-238) is zero, and both the RTN and the GPTQ branch (244-250) return W unchanged: the result is W_bar + Delta.
"""
import torch

DEVIATIONS = """
1. Pruning-only. The official driver only calls OBR when w_bits < 16 (QuaRot/main.py:50), so there is no command line for this setting; we run
   the same function with the identity quantizer it already supports, which is the paper's "OBR for Pruning Only" experiment (its code is not
   released, only a figure). No 4-bit fake quantization of weights, activations or KV cache.
2. No Hadamard rotation (main.py, the else branch without --rotate; the rotation serves quantization, and the pruning-only paragraph extends plain
   WANDA). The paper does not state explicitly whether WANDA+OBR was rotated, but the plain WANDA curve of its
   Figures/discussion_wanda_ours.pdf (read off the plot: about 6.5 at 50 %, 10 at 60 %, 73 at 70 %) is at unrotated-Wanda levels. Result: a
   plain 50 % sparse matrix.
3. The per-row solves are batched Cholesky factorizations (every row keeps the same number of weights); the never-used GPTQ factorization of H
   is skipped. Rows whose fp32 Cholesky fails are retried in fp64.
4. Calibration: harness C4 windows; official default is 128 WikiText-2 train windows (QuaRot/utils.py:124). Model: LLaMA-7B; the official default
   is Llama-2-7b (QuaRot/utils.py:77).
5. The three official copies disagree on scaler_row: QuaRot/obr_utils.py:91 and FlatQuant/flatquant/obr_utils.py:97 do not decay it (followed
   here), SpinQuant/eval_utils/obr_utils.py:100 multiplies it by n/(n+1) first, which is Wanda's mean. QuaRot is the copy that needs no downloaded
   rotation; the paper's unreleased pruning-only run may have used either, and the choice can change the mask."""
NAME = "obr-pruning-only"
KIND = "sparse"
VRAM = "30G"
TIMEOUT = "10h"
PERCDAMP, BATCH_BYTES = 0.01, 1.5e9
GROUPS = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"], ["self_attn.o_proj"], ["mlp.up_proj", "mlp.gate_proj"], ["mlp.down_proj"]]


class Acc:
    def __init__(self, cols, dev):
        self.H, self.s, self.n = torch.zeros(cols, cols, device=dev), torch.zeros(cols, device=dev), 0

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        self.H *= self.n / (self.n + 1)
        self.n += 1
        self.s += (x ** 2).sum(0) / self.n
        x = (2 / self.n) ** 0.5 * x
        self.H += x.t() @ x


def restore(W, H, s, sp):
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += PERCDAMP * torch.diag(H).mean() * torch.eye(H.shape[0], device=H.device)
    rows, cols = W.shape
    idx = torch.sort(W.abs() * torch.sqrt(s).reshape(1, -1), dim=-1, stable=True)[1][:, :int(cols * sp)]
    keep = torch.ones_like(W, dtype=torch.bool).scatter_(1, idx, False)
    k = cols - idx.shape[1]
    I = keep.nonzero()[:, 1].reshape(rows, k)
    Wbar = W * keep
    b = ((W * ~keep) @ H).gather(1, I)                                  # row c: H_IZ w_Z
    B = max(1, int(BATCH_BYTES / (4 * k * k)))
    for c in range(0, rows, B):
        i = I[c:c + B]
        HII = H[i.unsqueeze(2), i.unsqueeze(1)]
        rhs = b[c:c + B].unsqueeze(-1)
        L, info = torch.linalg.cholesky_ex(HII)
        delta = torch.cholesky_solve(rhs, L).squeeze(-1)
        for q in info.nonzero().flatten().tolist():
            delta[q] = torch.linalg.solve(HII[q].double(), rhs[q].double()).squeeze(-1).float()
        Wbar[c:c + B].scatter_add_(1, i, delta)
    return Wbar


@torch.no_grad()
def prune_model(model, windows, T):
    core = T["core"]
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs = core._like(inps)
    layers = model.model.layers
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        lins = core.find_linears(layer)
        for names in GROUPS:                        # the members of a group have the same input: one accumulator
            lead = lins[names[0]]
            acc = Acc(lead.in_features, lead.weight.device)
            h = lead.register_forward_hook(lambda m, a, o: acc.add(a[0].data))
            core.run_layer(layer, inps, outs, kwd)
            h.remove()
            for n in names:
                W = lins[n].weight.data
                W.copy_(restore(W.float(), acc.H, acc.s, T["sparsity"]).to(W.dtype))
        core.run_layer(layer, inps, outs, kwd)
        inps, outs = outs, inps
        if T["progress"]:
            T["progress"](i + 1, len(layers))
        T["log"](f"obr layer {i} done")
    return {"param_ratio": 0.5}
