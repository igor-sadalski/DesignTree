"""E-Sparse score: entropy-weighted Wanda metric  xi_ij = |W_ij| * (IR_j + alpha * AM_j).

Paper : Li, Niu, Zhang, Liu, Zhu, Kang, "E-Sparse: Boosting the Large Language Model Inference through Entropy-based
        N:M Sparsity", arXiv 2310.15929 (v2, 22 Mar 2024) -> papers/esparse_2310.15929.pdf
Code  : NO OFFICIAL CODE. The paper links no repository; GitHub repo/code search, Papers-with-Code, Hugging Face papers
        and the arXiv page (Oct 28 2026) show none; the arXiv LaTeX source (e-print v2) holds no code either. This module
        is implemented from the paper (Sec. 3.2, Eq. 1-3) plus one constant the v2 PDF dropped:
          alpha = 70: stated in the arXiv v1 PDF (2310.15929v1, Sec. 5.1 "Setup": "In general, we fix the
          hyperparameters alpha in Eq.(3) to 70 to keep the value of information entropy and feature norm in the
          entire model at the same magnitude."); in v2 the sentence survives only as a commented-out line of the
          LaTeX source (sec/5_experiment.tex:20). The v2 PDF never states alpha. [verifier, Oct 28: v1 checked]
        Source kept in repos/esparse_arxiv_src/ (README_PROVENANCE.txt).

Exact rule (paper Sec. 3.2):
  Eq. 1  IR_c = - sum_{k=1..K} p_ck log p_ck,  K = 100 bins ("We set K to 100 empirically"), p_ck = fraction of the
         elements of input channel c of the hidden feature X (o tokens x C channels) that fall into bin k.
  Eq. 2  AM_c = ||X_c||_2, "we follow (Sun et al., 2023)", i.e. Wanda's statistic: here sqrt(stats["sqnorm"]) =
         sqrt(WrappedGPT.scaler_row), exactly what Wanda (and the "Norm" baseline row of Table 4, 11.53 = Wanda) uses.
  Eq. 3  xi_cj = |w_cj| * (IR_c + alpha * AM_c)   (c = input channel, j = output row; higher = keep)
  Selection: as Wanda (the paper's base): N:M = the N lowest xi of every M consecutive inputs of each output row
  (prune_lib.select_mask prune_n/prune_m == Wanda lib/prune.py topk per block); unstructured (not in the paper, which
  only reports 2:4 / 4:8) = Wanda's per-output-row comparison group, GROUP "row".
  Channel shuffle (Sec. 3.3) is NOT in this module: it is published/esparse_shuffle.py (prune() hook). This module is
  row 2 of the paper's Table 4 ablation (Norm + Entropy, no GNS/LBS): LLaMA-7B 2:4 = 11.42.

Choices the paper leaves open (no code to settle them), defaults here:
  * Histogram range: each channel's own [min, max] over the calibration tokens, K equal-width bins, max value in the
    last bin -- the torch.histc(x, bins=100) default (min=max=0 -> data range). Bin index =
    int((x - min) * K / (max - min)) clamped to K-1, the formula of torch.histc's kernels, in fp32.
  * Log base: natural log (torch.log); entropy in nats, IR_c in [0, ln 100 = 4.605].
  * Pooling of tokens (ENTROPY_MODE):
      "window" (default) -- histogram + entropy per calibration window (2048 tokens, per-window [min, max]), IR_c =
               mean over windows, the way a Wanda-style WrappedGPT.add_batch accumulates (like scaler_row): Eq. 1's
               X (o x C) is "the hidden feature of a fully connected layer", i.e. one sample in Wanda's add_batch.
               Chosen by the verifier from the paper's own Fig. 2 (LLaMA-13B, v2 images/observation4.pdf): down_proj
               entropies there are ~2-4 nats (mean ~3.3; layer 20, norm ranks 3700-3800, up to ~4.0). On our
               LLaMA-13B (CPU, 8 C4 windows) per-window IR at those ranks is 2.57-3.89 (L10) / 2.66-3.55 (L20), median
               3.1 / 3.0, while pooled IR is 1.36-3.56 / 1.56-2.98, median 2.5 / 2.4, and pooled entropy only drops
               further with 128 windows (wider [min, max]). Light on memory.
      "pooled" -- one histogram per channel over ALL calibration tokens (128 windows x 2048 = 262,144 tokens),
               the other literal reading of Eq. 1 (o = all calibration tokens). The harness sees
               each window once, so the EXTRA accumulator keeps every window's input (fp16 when lossless, which it is
               for the fp16 model: ~18.7 GB extra GPU memory per LLaMA-7B decoder layer, freed linear by linear in
               finish(); env ESPARSE_STORE=cpu keeps it in host RAM instead) and bins it at finish(). Select with
               env ESPARSE_ENTROPY=pooled. (The first LLaMA-7B runs, Oct 28 runs/esparse*__seed0, used pooled.)
  * Statistics in fp32 (inputs are the fp16 activations cast to fp32 by prune_lib.Stats), counts int64, p and IR in
    fp64, then fp32.
Calibration (paper Sec. 5.1): "Following the one-shot sparsity setting of Wanda, we sample the same 128 sequences from
C4 training data" -> harness default (128 C4 windows x 2048, seed 0, sequential layer-by-layer like Wanda).
Evaluation split: the paper says "WikiText validation", but its dense LLaMA-7B 5.68 and every baseline (Magnitude
42.53 / 16.83, SparseGPT 11.00 / 8.61, Wanda 11.53 / 8.56) are the Wanda paper's (arXiv v1) WikiText-2 TEST numbers, and
our dense TEST ppl is 5.677; the numbers are therefore comparable with the harness's WikiText-2 test perplexity.
Scale check (CPU, real LLaMA-7B layers 0-1, 8 C4 windows): IR_c is 0.1-4.4 nats while 70*AM_c is 0.5-22,800 (median
IR / (70 AM) = 0.02-0.16 per linear), so the entropy term is a small perturbation of Wanda: 0.4 % (q_proj) and 2.3 %
(down_proj) of the layer-0 2:4 mask entries differ from Wanda -- consistent with the paper's small Table 4 gain
(11.53 -> 11.42).
AM scale check (verifier, CPU, LLaMA-13B, 8 C4 windows): Fig. 2 plots "Norm value" 2.133-2.143 (layer 10 down_proj,
sorted ranks 3900-4000) and 3.740-3.754 (layer 20, ranks 3700-3800) in fp16 steps; Wanda's sqrt(scaler_row) gives
2.52 / 4.83 there, ||X_c||_2 over all tokens 2.8x (8 windows) to 11x (128 windows) larger and the per-token RMS ~45x
smaller. So AM = sqrt(scaler_row) (per-2048-token-window norm) is the right scale, and alpha * AM >> IR (median
IR / (70 AM) 0.004-0.012 on 13B) despite the "same magnitude" remark.

Env overrides: ESPARSE_ALPHA (70), ESPARSE_BINS (100), ESPARSE_ENTROPY (window|pooled), ESPARSE_STORE (cpu|<empty>,
pooled only).

Self-contained copy: this file is published/esparse.py of the experiment folder, unchanged (no sibling or harness
imports were needed; the referenced esparse_shuffle.py is the sibling folder other runs/esparse_shuffle/code.py).
The file is loaded by
`submission/llm weight prunning/harness/prune_bench.py` (importlib from its path; the harness supplies the Stats dict,
select_mask and the layer-by-layer loop of the original experiments/wanda_sparsegpt_llama7b/harness/prune_lib.py).
"""
import os

import torch

NAME = "esparse"
GROUP = "row"
NEEDS = ("sqnorm",)

ALPHA = float(os.environ.get("ESPARSE_ALPHA", "70"))
K_BINS = int(os.environ.get("ESPARSE_BINS", "100"))
ENTROPY_MODE = os.environ.get("ESPARSE_ENTROPY", "window")
STORE = os.environ.get("ESPARSE_STORE", "")          # "" = keep the stored windows on the input's device; "cpu"
CHUNK_ELEMS = 1 << 26                               # elements binned per bincount call in finish()
assert ENTROPY_MODE in ("pooled", "window"), ENTROPY_MODE

DEVIATIONS = """
0. No official code exists; everything below is a reading of the paper, not a port.
1. alpha = 70 is stated in the arXiv v1 PDF (Sec. 5.1); v2 keeps it only in a commented-out LaTeX line.
2. Histogram range, log base and token pooling are unspecified in the paper; defaults: per-channel [min, max] of each
   2048-token calibration window (torch.histc semantics), natural log, IR averaged over the 128 windows (chosen to fit
   the entropy levels of the paper's Fig. 2). ENTROPY_MODE=pooled (one histogram over all 262,144 tokens) is the
   alternative.
3. AM_c = sqrt(Wanda scaler_row) (mean over windows of the per-window squared norm), i.e. ||X_c||_2 / sqrt(128) of the
   full 262,144-token matrix; the constant factor only rescales alpha. The paper says "follow Sun et al.".
4. Unstructured sparsity is not in the paper; the per-output-row group of Wanda is used.
"""


def histc_bins(x, mn, mx, k):
    """torch.histc bin index of every element of x (tokens x C) for per-channel ranges mn, mx (C,) (fp32 math)."""
    span = mx - mn
    idx = ((x - mn) * k / span).long()
    return idx.clamp_(0, k - 1)


def channel_ranges(mn, mx):
    """torch.histc: if min == max the range becomes [min - 1, max + 1]."""
    same = mn == mx
    return torch.where(same, mn - 1, mn), torch.where(same, mx + 1, mx)


def entropy_from_counts(counts):
    """counts (C, K) -> -sum_k p log p per channel (natural log), fp64."""
    tot = counts.sum(1, keepdim=True).double()
    p = counts.double() / tot
    return -torch.where(p > 0, p * torch.log(p), torch.zeros_like(p)).sum(1)


def bin_counts(x, mn, mx, k, counts):
    """Add the per-channel histogram of x (tokens x C, fp32) into counts (C, K) int64."""
    c = x.shape[1]
    off = torch.arange(c, device=x.device) * k
    step = max(1, CHUNK_ELEMS // max(c, 1))
    for s in range(0, x.shape[0], step):
        idx = histc_bins(x[s:s + step], mn, mx, k) + off
        counts += torch.bincount(idx.flatten(), minlength=c * k).reshape(c, k)
    return counts


# ---------------- EXTRA accumulator: IR_c per input channel ----------------
def _init(cols, dev):
    if ENTROPY_MODE == "window":
        return {"sum": torch.zeros(cols, device=dev, dtype=torch.float64), "n": 0}
    return {"chunks": [], "mn": torch.full((cols,), float("inf"), device=dev),
            "mx": torch.full((cols,), float("-inf"), device=dev)}


def _update(st, x):
    if ENTROPY_MODE == "window":
        mn, mx = channel_ranges(x.amin(0), x.amax(0))
        counts = bin_counts(x, mn, mx, K_BINS, torch.zeros((x.shape[1], K_BINS), dtype=torch.long, device=x.device))
        st["sum"] += entropy_from_counts(counts)
        st["n"] += 1
        return st
    st["mn"] = torch.minimum(st["mn"], x.amin(0))
    st["mx"] = torch.maximum(st["mx"], x.amax(0))
    xh = x.half()
    keep = xh if torch.equal(xh.float(), x) else x.clone()      # fp16 storage is exact for the fp16 model
    st["chunks"].append(keep.to(STORE) if STORE else keep)
    return st


def _finish(st, tokens, windows):
    if ENTROPY_MODE == "window":
        return (st["sum"] / st["n"]).float()
    mn, mx = channel_ranges(st["mn"], st["mx"])
    counts = torch.zeros((mn.numel(), K_BINS), dtype=torch.long, device=mn.device)
    while st["chunks"]:                                          # free each window as soon as it is binned
        x = st["chunks"].pop(0).to(mn.device).float()
        bin_counts(x, mn, mx, K_BINS, counts)
        del x
    assert int(counts.sum(1)[0]) == tokens, (int(counts.sum(1)[0]), tokens)
    return entropy_from_counts(counts).float()


EXTRA = {"esparse_entropy": (_init, _update, _finish)}


def score(W, stats, ctx):
    """Eq. 3: |W_ij| * (IR_j + alpha * ||X_j||_2), j = input channel."""
    ir = stats["esparse_entropy"].to(W.device).float()
    am = torch.sqrt(stats["sqnorm"].float())
    return W.abs() * (ir + ALPHA * am).reshape(1, -1)
