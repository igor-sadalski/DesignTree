"""SparseGPT: one-shot OBS-style pruning with weight reconstruction, blocked, per nn.Linear.

Paper : Frantar & Alistarh, "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot", ICML 2023,
        arXiv 2301.00774 (Algorithm 1; Hessian H = 2 X X^T / N, damping 1 % of mean diag, blocksize 128, adaptive
        mask selection per block of 128 columns, unstructured and N:M).
Code  : github.com/IST-DASLab/sparsegpt @ f5c25005a61f96a0933ca2f95705a963585aafaa, sparsegpt.py class SparseGPT,
        as vendored (unchanged) in github.com/locuslab/wanda @ 8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6 lib/sparsegpt.py
        (experiments/wanda_sparsegpt_llama7b/repos/wanda/lib/sparsegpt.py) and run by lib/prune.py prune_sparsegpt.
        The experiment harness ran that class through prune_lib.prune_calibrated(method="sparsegpt"): one SparseGPT
        object per decoder nn.Linear, add_batch per calibration window, fasterprune(sparsity, prune_n, prune_m,
        percdamp=0.01, blocksize=128), free().

Exact official rule (prune_sparsegpt / fasterprune), sequentially over the decoder layers with the 128 random
2048-token C4 windows (seed 0) captured at decoder layer 0 and pushed through the already pruned layers:
  Hessian (add_batch, one window = one call, tmp = 1):
      H *= nsamples / (nsamples + 1);  nsamples += 1
      inp = sqrt(2 / nsamples) * X^T   (X = the window's tokens x C_in input, reshaped (-1, C_in), transposed, fp32)
      H += inp @ inp^T                 (fp32 C_in x C_in; = 2/N sum_windows X^T X, mean over windows)
  Solver (fasterprune), on the fp32 copy of the fp16 weight W (rows x C_in):
      dead = diag(H) == 0;  H[dead, dead] = 1;  W[:, dead] = 0
      H += 0.01 * mean(diag(H)) * I;  Hinv = cholesky(cholesky_inverse(cholesky(H)), upper=True)
      for every block of 128 columns [i1, i2):
          unstructured: tmp = W1^2 / diag(Hinv1)^2;  mask1 = tmp <= sort(tmp.flatten())[int(tmp.numel() * sparsity)]
                        (the block's own threshold, chosen from the block's current, already-updated weights)
          N:M: every prune_m columns, the prune_n lowest W1^2 / diag(Hinv1)^2 of the group (topk, largest=False)
          column by column: q = w with the masked entries zeroed; err = (w - q) / Hinv1[i, i];
                            W1[:, i:] -= err (x) Hinv1[i, i:]   (OBS update of the remaining columns of the block)
          W[:, i1:i2] = Q1;  W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]   (lazy batch update of the later columns)
      weight <- W cast back to the layer dtype (fp16)
  Constants: percdamp 0.01, blocksize 128 (prune_sparsegpt's call), fp32 solver, float sort for the threshold.
  torch.backends.cuda.matmul.allow_tf32 = False and torch.backends.cudnn.allow_tf32 = False (set by sparsegpt.py).

Harness mapping (this file): NAME "sparsegpt", GROUP "layer" (unused: prune() is defined), NEEDS = (),
EXTRA = {"hessian": (init, update, finish)}: the harness's Stats feeds update() with the (tokens x C_in) fp32 input
of every calibration window (x2d = inp.reshape(-1, C_in).float() of the forward-hook input, one window per call),
and prune(lin, stats, ctx) builds the SparseGPT object, sets H = stats["hessian"], nsamples = stats["windows"] and
runs fasterprune(ctx["sparsity"], prune_n=ctx["prune_n"], prune_m=ctx["prune_m"], percdamp=0.01, blocksize=128),
then free(). No part of the harness special-cases this method any more.

Where the arithmetic could differ from the original class, and why it does not:
  1. Hessian accumulation (hessian_update vs SparseGPT.add_batch). The original received the fp16 hook input of
     shape (1, tokens, C_in), did inp.reshape((-1, C_in)).t() and then math.sqrt(2 / nsamples) * inp.float(); here
     the harness passes x2d = inp.reshape(-1, C_in).float() and update() does math.sqrt(2 / nsamples) *
     x2d.reshape(-1, C_in).t().float(). fp16 -> fp32 is exact, so transposing before or after the cast gives the same
     fp32 values; .float() on an already-fp32 tensor is the identity. Memory layout: both operands of the final
     matmul are the (C_in x tokens) transposed view of a contiguous (tokens x C_in) tensor (torch's .float() and the
     scalar multiply preserve the strides of a dense non-overlapping input), so inp.matmul(inp.t()) sees the same
     strides in both cases and dispatches to the same GEMM with the same operand layouts. The scalar is the same
     Python float, the running-average factors nsamples / (nsamples + 1) are the same, H starts as the same fp32
     zeros (torch.zeros((C_in, C_in)) in the default dtype), and one window = one call = tmp 1 exactly as the
     original hook (inp.shape[0] == 1). Verified bit-exact (torch.equal of H) against the vendored add_batch on a
     CPU test with fp16 and fp32 inputs, and the pruned weights are torch.equal to prune_calibrated(method="sparsegpt").
  2. fasterprune is copied verbatim, with one change: torch.cuda.synchronize() (timing only, after the solver loop;
     it does not touch any tensor) is guarded by torch.cuda.is_available() so the CPU test can run it.
  3. The Conv2d / Conv1D branches of the class are kept verbatim (never taken for nn.Linear; transformers is an
     allowed import), so the nn.Linear arithmetic is the original's line for line.
  4. TF32 flags. The original sets torch.backends.cuda.matmul.allow_tf32 = False and torch.backends.cudnn.allow_tf32
     = False at IMPORT of lib/sparsegpt.py, and the experiment harness imported it at import of prune_lib, i.e.
     before any computation of every run (also of the non-SparseGPT cells). The contract forbids import-time side
     effects, so this file sets the same two flags in _set_matmul_flags(), called from the "hessian" accumulator's
     init() (which the harness runs when it builds the Stats of a layer, before the first calibration forward and
     the first H += inp @ inp^T of that layer) and again from prune(). Every fp32 matmul of this method (the Hessian
     accumulation and the solver) therefore runs under the same flags as before. The only computation that can run
     before the first init() is the capture of the layer-0 inputs: fp16 matmuls, which TF32 never affects; and
     torch's own default for matmul.allow_tf32 is already False (cudnn.allow_tf32 only concerns convolutions).
  5. The harness also keeps Wanda's scaler_row (sqnorm) for every layer; it is never read by this file.

Self-contained copy: class SparseGPT is experiments/wanda_sparsegpt_llama7b/repos/wanda/lib/sparsegpt.py (the
vendored IST-DASLab/sparsegpt class), copied verbatim except for the synchronize guard (2.) and the module-level TF32
assignments moved into _set_matmul_flags (4.); the "hessian" accumulator re-implements add_batch (1.). This file is
loaded with importlib by `submission/llm weight prunning/harness/prune_bench.py`; it imports math, time, torch and
transformers only.
"""
import math
import time

import torch
import torch.nn as nn
import transformers

NAME = "sparsegpt"
GROUP = "layer"
NEEDS = ()


def _set_matmul_flags():
    """The two module-level assignments of lib/sparsegpt.py (see docstring, item 4)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ---- copied from repos/wanda/lib/sparsegpt.py: class SparseGPT (torch.cuda.synchronize guarded, see docstring) ----
## SparseGPT: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
class SparseGPT:

    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def fasterprune(
        self, sparsity, prune_n=0, prune_m=0, blocksize=128, percdamp=.01
    ):
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        tick = time.time()

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        Losses = torch.zeros(self.rows, device=self.dev)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        mask = None

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prune_n == 0: 
                if mask is not None:
                    mask1 = mask[:, i1:i2]
                else:
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                    mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prune_n != 0 and i % prune_m == 0:
                    tmp = W1[:, i:(i + prune_m)] ** 2 / (torch.diag(Hinv1)[i:(i + prune_m)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)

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

        if torch.cuda.is_available():     # original: unconditional torch.cuda.synchronize() (timing only)
            torch.cuda.synchronize()
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

    def free(self):
        self.H = None
        torch.cuda.empty_cache()
# ---- end of the copy ----


# "hessian" accumulator: SparseGPT.add_batch, one calibration window per call (tmp = 1), state = (H fp32, nsamples).
def hessian_init(cols, device):
    _set_matmul_flags()
    return (torch.zeros((cols, cols), device=device), 0)


def hessian_update(state, x2d):
    H, nsamples = state
    tmp = 1                                   # one window = one hook call of shape (1, tokens, cols) in the original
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


def prune(lin, stats, ctx):
    """SparseGPT.fasterprune on one nn.Linear with the accumulated Hessian (percdamp 0.01, blocksize 128)."""
    _set_matmul_flags()
    g = SparseGPT(lin)
    g.H = stats["hessian"]
    g.nsamples = stats["windows"]
    g.fasterprune(ctx["sparsity"], prune_n=ctx["prune_n"], prune_m=ctx["prune_m"], percdamp=0.01, blocksize=128)
    g.free()
    stats["hessian"] = None
