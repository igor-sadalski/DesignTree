"""The Sparsity Whisperer (Whisper): SparseGPT with a difference-informed Hessian on the MLP up/gate projections.

Paper : Kong, Subramanian, Adler, Alistarh, Gutfreund, Shavit, "The Sparsity Whisperer", arXiv 2608.06630, NeurIPS 2026.
Code  : github.com/Shavit-Lab/Whisper @ f8265f5eda96 (code_manifest.csv) -> papers/Sparsity-Whisperer/code.
Variant: Whisper (with weight update). The paper has three methods (Wisp / Wisp+ without update, Whisper with update) and
    ALPS-Whisper. Whisper has the best perplexity in the main table (tab:llama_main) at every setting and names the repository;
    ALPS and ALPS-Whisper (main-text composability table tab:composability; 5.88 / 5.89 against 6.04, Llama 2 7B, 50 %) are lower
    and not ported here.

Rule (main.py --prune_method whisper --sparsity_ratio 0.5, lib/prune.py prune_whisper -> prune_reconstruct):
    sequential over decoder layers, statistics of all 7 linears from one forward of the not-yet-pruned layer, 128 windows.
    k,q,v,o,down_proj : plain SparseGPT (main.py:18-19 DEFAULT_FALLBACK)
    up,gate_proj      : H_t = gamma H + (1 - gamma) (mean diag H / mean diag H_d) H_d            (Sec. 3.3, lib/whisper.py:50-59)
        H   = 2/N sum_w X_w X_w^T                                                                (lib/sparsegpt.py:27-38)
        H_d = 2/N sum_w 2 (X_w - mean_tokens X_w)(X_w - mean_tokens X_w)^T, the window's own mean (lib/metrics.py diff_gram,
              pairing "centered" = expectation of random token pairs, App. "centering")
    then SparseGPT's solver on H / H_t: damping 1 % of mean diag (extra damping if the Cholesky fails), blocks of 128 columns,
    per-block threshold on W^2 / diag(Hinv-Cholesky)^2, OBS update (lib/sparsegpt.py:40-134). Score (paper): W_ij^2 / [(H_t + lambda I)^-1]_jj.
Defaults: gamma 0.01 (main.py:79), pairing centered (main.py:68), percdamp 0.01, blocksize 128 (lib/prune.py:317-318).
"""
import math

import torch

NAME = "whisper"
GROUP = "layer"
NEEDS = ()
VRAM = "24G"
TIMEOUT = "3h"
GAMMA, PERCDAMP, BLOCK = 0.01, 0.01, 128
DIFF_LAYERS = ("mlp.up_proj", "mlp.gate_proj")          # complement of DEFAULT_FALLBACK (main.py:18-19)

DEVIATIONS = """
1. Calibration: 128 C4-train windows of 2048 tokens (harness) instead of 128 WikiText-2-train sequences of min(max positions, 4096)
   tokens (lib/data.py:19-38, main.py:41): 4096 for Llama 2 / 3.1, but also 2048 on LLaMA-1, so here only the dataset differs. The official runs therefore calibrate on the test corpus, ours do not.
2. dtype: fp16 model (harness); official torch_dtype="auto" (fp16 for LLaMA-1/2).
3. The repository loads any causal LM (main.py:35), but the paper reports no LLaMA-1 (Llama 2, Llama 3.1, Mistral 7B v0.3, Qwen3,
   Granite 4.1), so there is no published value for this model.
4. Accumulated from the harness's per-window fp32 inputs; H_d is kept for every linear but used only for up/gate_proj.
5. The fallback when H_d is empty prints nothing. TF32 is off as in lib/sparsegpt.py (the PyTorch default for matmul).
6. Cholesky of the inverse uses fresh tensors instead of out= aliases (same numbers). The damping retry catches only
   torch.linalg.LinAlgError, not every Exception (lib/sparsegpt.py:74), so that e.g. out-of-memory errors are not retried; the
   damping schedule and the number of tries are the same.
7. Paper and code disagree on the pairing: the paper's primary experiments use random token pairs (App., after tab:centering), the
   released default is "centered", their deterministic expectation (main.py:68). The port follows the code; tab:centering gives 6.04
   for both on Llama 2 7B at 50 %.
8. Runs in the harness environment (its torch / transformers versions and attention implementation), not the reference torch 2.6.0 /
   transformers 4.51.3 with device_map="auto" (requirements.txt, main.py:35-40); the method's arithmetic is unchanged.
"""


def _run(update_x):
    def init(cols, dev):
        return [torch.zeros((cols, cols), device=dev), 0]

    def update(st, x):
        H, n = st
        H *= n / (n + 1)
        n += 1
        H += update_x(math.sqrt(2 / n) * x.t())
        return [H, n]
    return init, update, (lambda st, t, w: st[0])


def _diff(z):
    c = z - z.mean(dim=1, keepdim=True)
    return 2 * c.matmul(c.t())


EXTRA = {"H": _run(lambda z: z.matmul(z.t())), "H_diff": _run(_diff)}


def fasterprune(W, H, sparsity, prune_n, prune_m):
    """SparseGPT.fasterprune (lib/sparsegpt.py:40-134) on fp32 W (rows x cols)."""
    cols, dev = W.shape[1], W.device
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = PERCDAMP * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=dev)
    H[diag, diag] += damp
    for t in range(11):
        try:
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
            break
        except torch.linalg.LinAlgError:
            if t == 10:
                raise
            H[diag, diag] += damp
            damp = damp * 2
    for i1 in range(0, cols, BLOCK):
        i2 = min(i1 + BLOCK, cols)
        W1 = W[:, i1:i2].clone()
        Q1, Err1, Hinv1 = torch.zeros_like(W1), torch.zeros_like(W1), Hinv[i1:i2, i1:i2]
        if prune_n == 0:
            tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
            mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        else:
            mask1 = torch.zeros_like(W1) == 1
        for i in range(i2 - i1):
            w, d = W1[:, i], Hinv1[i, i]
            if prune_n != 0 and i % prune_m == 0:
                tmp = W1[:, i:(i + prune_m)] ** 2 / (torch.diag(Hinv1)[i:(i + prune_m)].reshape((1, -1))) ** 2
                mask1.scatter_(1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    return W


@torch.no_grad()
def prune(lin, stats, ctx):
    H = stats["H"]
    if ctx["name"] in DIFF_LAYERS:
        Hd = stats["H_diff"]
        scale = torch.mean(torch.diag(Hd))
        ratio = torch.mean(torch.diag(H)) / scale
        if scale > 0 and torch.isfinite(ratio):
            H = GAMMA * H + (1 - GAMMA) * Hd * ratio
    W = fasterprune(lin.weight.data.clone().float(), H, ctx["sparsity"], ctx["prune_n"], ctx["prune_m"])
    lin.weight.data = W.reshape(lin.weight.shape).to(lin.weight.data.dtype)
