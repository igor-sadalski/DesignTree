"""D2Prune: SparseGPT whose mask adds a first-order activation term, with one of q / k / v pruned by D2-Wanda without a weight update.

Paper : "D^2Prune: Sparsifying Large Language Models via Dual Taylor Expansion and Attention Distribution Awareness", AAAI 2026, arXiv 2601.09176
        (pruning metric eq. 10; Algorithm "D2Prune"; q/k/v update search, App. "Q, K, V Weights Update Configurations Search").
Code  : github.com/cquxl/D2Prune @ 3a280aa3fc70, prune/d2prune_utils.py (D2SparseGPT, D2Wanda; line numbers below), prune/prune_llama.py D2Prune_LLAMA,
        scripts/llama-2-7b.sh (--s 1500 --r1 1 --r2 0 --d2_wanda --d2_sparsegpt --target_layer_names ['self_attn.v_proj']; no dsm, no kmeans).

Exact rule, one SparseGPT-style sequential pass, one add_batch call per window n = 1..128:
  D2SparseGPT (all linears except the target, d2prune_utils.py:45-165): inp = sqrt(2/n) X;  H <- H (n-1)/n + inp inp'  (= SparseGPT);
     y <- y (n-1)/n + ||out_col||_2 / s  (out fp16 as produced);  dx <- dx (n-1)/n + ||inp_row||_2 / s  (rescaled inputs, no 1/n: both grow with n).
     Per block of 128 columns: tmp = W1^2 / diag(Hinv1)^2 + r1 * y_row * |W1| * dx_col - r2 * W1^2 * dx_col^2; prune tmp <= sort[int(numel * sparsity)];
     then SparseGPT weight update (percdamp 0.01, blocksize 128).
  D2Wanda (the target, d2prune_utils.py:199-274): scaler <- scaler (n-1)/n + ||x||^2 / n (Wanda); y, dx as above with the unscaled x.
     Metric |W|^2 scaler + r1 y |W| dx - r2 |W|^2 dx^2; the int(cols * sparsity) lowest of each output row -> 0 (weights fp16, no update).
Defaults: s 1500, r1 1, r2 0 (cfg/model.yaml, scripts/llama-2-7b.sh), percdamp 0.01 and blocksize 128 (d2prune_utils.py:90), nsamples 128 (cfg/model.yaml).
"""
import math

import torch
import torch.nn.functional as F

DEVIATIONS = """
1. Target layer (which of q / k / v is pruned without update): the paper selects it per model by WikiText-2 perplexity of three full runs (App. qkv search) and the
   scripts hard-code v for LLaMA-2-7B and LLaMA-3-8B, k for LLaMA-2-13B; nothing is given for LLaMA-7B (v1). Rule 3 forbids WikiText, so TARGET_SEARCH = True
   runs the three configurations from the dense weights and keeps the one with the lowest mean loss on the 128 C4 calibration windows (the pruning set
   itself: in-sample, unlike the paper). TARGET_SEARCH = False uses DEFAULT_TARGET, the LLaMA-2-7B script value.
2. Search cost: three passes over the model. The search is not a module of the released code (only the final configs are in scripts/), so the search loop
   is ours; every pass uses the official pruning code. cost["d2_search"] names the winner, cost["d2_loss"] is its loss,
   cost["d2_losses"] holds the q / k / v losses in the order of CANDIDATES (also in run.log).
3. Equivalent one-pass SparseGPT: per-window accumulation is the official one, bit-for-bit up to the harness forward (H, y, dx, scaler); the fp16 out.norm is kept.
4. s = 1500, r1 = 1, r2 = 0 fixed (scripts); the paper tunes lambda per task, no per-task tuning here. Unstructured only.
5. Calibration windows: the harness's 128 C4-train windows (the official loader uses its own C4 windows).
6. Search space: the three uniform configurations {q}, {k}, {v} not updated (App. "Uniform Layer-wise ... Search"). The paper's non-uniform per-layer variant
   is not in the released code (one global --target_layer_names list) and is not ported. For LLaMA-2-70B the appendix says k, scripts/llama-2-70b.sh says v.
7. Code against paper (code followed): the paper's S_W has a factor 1/2 (its Algorithm drops it in the D2-Wanda branch) and divides by (H^-1)_qq; the
   code has no 1/2, so S_W weighs twice as much against the lambda_1 term, and divides by diag(chol(H^-1))^2 as SparseGPT does. lambda_2 enters with a
   minus sign in the code (stated in the paper's appendix); r2 = 0 makes that term vanish.
8. Harness versions: torch 2.14.1 / transformers 5.2.0 instead of torch 2.4.0 / transformers 4.37.0 (requirements.txt); fp16 rounding may differ.
"""
NAME, VRAM, TIMEOUT = "d2prune", "24G", "6h"
S, R1, R2, BLOCKSIZE, PERCDAMP = 1500.0, 1.0, 0.0, 128, 0.01
TARGET_SEARCH, DEFAULT_TARGET = True, "self_attn.v_proj"
CANDIDATES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")


class D2Stats:
    """add_batch of D2SparseGPT (target=False) / D2Wanda (target=True), one window per call."""
    def __init__(self, lin, target):
        dev = lin.weight.device
        self.n, self.target, cols, rows = 0, target, lin.in_features, lin.out_features
        self.H = None if target else torch.zeros((cols, cols), device=dev)
        self.scaler = torch.zeros(cols, device=dev)
        self.y, self.dx = torch.zeros(rows, device=dev), torch.zeros(cols, device=dev)

    def add(self, inp, out):
        x, f = inp.reshape(-1, inp.shape[-1]).t(), self.n / (self.n + 1)
        self.y *= f
        self.dx *= f
        self.n += 1
        if self.target:
            self.scaler *= f
            x = x.float()
            self.scaler += torch.norm(x, p=2, dim=1) ** 2 / self.n
        else:
            self.H *= f
            x = math.sqrt(2 / self.n) * x.float()
            self.H += x.matmul(x.t())
        self.y += torch.norm(out.reshape(-1, out.shape[-1]), p=2, dim=0) / S
        self.dx += torch.norm(x, p=2, dim=1) / S

    def prune_wanda(self, lin, sparsity):
        W = lin.weight.data
        m = (W.abs() ** 2) * self.scaler.reshape((1, -1))
        m = m + R1 * self.y.reshape((-1, 1)) * W.abs() * self.dx.reshape((1, -1)) - R2 * W.abs() ** 2 * self.dx.reshape((1, -1)) ** 2
        mask = torch.zeros_like(m, dtype=torch.bool)
        mask.scatter_(1, torch.sort(m, dim=-1, stable=True)[1][:, :int(m.shape[1] * sparsity)], True)
        W[mask] = 0

    def prune_sparsegpt(self, lin, sparsity):
        W, H, y, dx = lin.weight.data.clone().float(), self.H, self.y, self.dx
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        diag = torch.arange(W.shape[1], device=W.device)
        H[diag, diag] += PERCDAMP * torch.mean(torch.diag(H))
        Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        for i1 in range(0, W.shape[1], BLOCKSIZE):
            i2 = min(i1 + BLOCKSIZE, W.shape[1])
            W1, Hinv1 = W[:, i1:i2].clone(), Hi[i1:i2, i1:i2]
            Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
            tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
            tmp += R1 * (y.reshape((-1, 1)) * W1.abs() * dx[i1:i2].reshape((1, -1)))
            tmp += -R2 * W1 ** 2 * dx[i1:i2].reshape((1, -1)) ** 2
            mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
            for i in range(i2 - i1):
                w, d = W1[:, i], Hinv1[i, i]
                q = w.clone()
                q[mask1[:, i]] = 0
                Q1[:, i] = q
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
            W[:, i1:i2] = Q1
            W[:, i2:] -= Err1.matmul(Hi[i1:i2, i2:])
        lin.weight.data = W.to(lin.weight.dtype)


@torch.no_grad()
def run_config(model, windows, T, target, stage):
    """One official pruning pass with `target` un-updated; returns the mean loss on the calibration windows."""
    core, sparsity = T["core"], T["sparsity"]
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs, layers = core._like(inps), model.model.layers
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        sub = core.find_linears(layer)
        st = {n: D2Stats(l, n == target) for n, l in sub.items()}
        hs = [l.register_forward_hook((lambda n: lambda _, inp, out: st[n].add(inp[0].data, out.data))(n)) for n, l in sub.items()]
        core.run_layer(layer, inps, outs, kwd)
        for h in hs:
            h.remove()
        for n, lin in sub.items():
            (st[n].prune_wanda if st[n].target else st[n].prune_sparsegpt)(lin, sparsity)
        st.clear()
        core.run_layer(layer, inps, outs, kwd)
        inps, outs = outs, inps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if T["progress"]:
            T["progress"](i + 1, len(layers))
        if i % 8 == 0 or i == len(layers) - 1:
            T["log"](f"d2prune {stage} target {target}: layer {i} done")
    dev, loss = model.lm_head.weight.device, 0.0
    for j, w in enumerate(windows):
        h = model.model.norm(inps[j].unsqueeze(0).to(dev))
        logits = model.lm_head(h)[0, :-1].float()
        loss += F.cross_entropy(logits, w.to(dev)[0, 1:]).item() / len(windows)
    return loss


@torch.no_grad()
def prune_model(model, windows, T):
    torch.backends.cuda.matmul.allow_tf32 = False
    model.config.use_cache = False
    linears = [l for layer in model.model.layers for l in T["core"].find_linears(layer).values()]
    if not TARGET_SEARCH:
        return {"d2_search": f"fixed {DEFAULT_TARGET}", "d2_loss": run_config(model, windows, T, DEFAULT_TARGET, "fixed")}
    dense = [l.weight.data.cpu().clone() for l in linears]
    best, losses = None, []
    for target in CANDIDATES:
        for l, w in zip(linears, dense):
            l.weight.data = w.to(l.weight.device, copy=True)   # a copy also on the CPU: prune_wanda zeroes in place
        loss = run_config(model, windows, T, target, "search")
        losses.append(loss)
        T["log"](f"d2prune {target} not updated: mean calibration loss {loss:.5f}")
        if best is None or loss < best[0]:
            best = (loss, target, [l.weight.data.cpu().clone() for l in linears])
    for l, w in zip(linears, best[2]):
        l.weight.data = w.to(l.weight.device)
    return {"d2_search": f"{best[1]} not updated", "d2_loss": best[0], "d2_losses": losses}
