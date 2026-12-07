"""DuoGPT: dual sparsity = 50 % unstructured weight sparsity (SparseGPT with dense-model output residuals) + 50 % activation sparsity.

Paper : Yin, Li, Lee, Panda, "DuoGPT: Training-free Dual Sparsity through Activation-aware Pruning in LLMs", NeurIPS 2025, arXiv 2506.20194
        (Tab. tab_main, W 50 % + X 50 %; LLaMA-2-7B WikiText-2 8.58; no LLaMA-1-7B row)
Code  : github.com/Intelligent-Computing-Lab-Panda/DuoGPT @ 8aaaec8e04ef, fake_prune/duogpt_utils.py (DuoGPT 17-184, duogpt_fwrd 225-417),
        fake_prune/quant_utils.py prune / ActPruner / ActPruneWrapper (9-81), fake_prune/main.py add_ap (15-19, 33-38, 62-71), run_example.sh

Activation sparsity (inference-time part of the method): the INPUT of every decoder linear is thresholded per token: entries with
|x| < sorted(|x|)[int(d * 0.5)] are set to 0 (quant_utils.py:9-22). Implemented as a forward pre-hook on each decoder nn.Linear, which is
the same computation as ActPruneWrapper. The hooks are active during calibration (--enable_ap_calibration) and STAY REGISTERED, so the harness,
which evaluates this very model object in the same process, measures the dual-sparse model, as the paper does.
Weight rule, sequentially over the layers, groups (k,v,q), (o), (up,gate), (down), statistics from the first member of each group:
  X dense-model input of the linear (dense stream fp_inps, no activation sparsity), Xs = sparsified input in the compressed stream;
  per window (one call): H = 1/N sum Xs^T Xs, C = 1/N sum (X - Xs)^T Xs (dXXT), a = 1/N sum diag((X - Xs)^T (X - Xs)) (dXdXT)  (add_batch 31-52)
  --act_order: columns sorted by decreasing diag H; H += 0.01 mean diag; U = upper Cholesky factor of H^-1 (SparseGPT)
  D = C U^T; P = alpha (D strictly upper) U; c2 = row sums of (D strictly upper)^2; c4 = 2 diag(D)/diag(U)   (97-109)
  per block of 128 columns: prune w^2/U_pp^2 + w^2 (a - c2 + c4) alpha <= the block's int(numel*0.5)-th value; column by column SparseGPT
  update plus the residual term  W_:,j += w P_ij ; lazy update of the later columns  (114-166)
Hyperparameters: sparsity 0.5, a_sparsity 0.5, act_order on, percdamp 0.01, blocksize 128, alpha 0.125 (run_example.sh; utils.py defaults).
"""
import math

import torch

DEVIATIONS = """
1. KIND "sparse+act-sparse": lin.weight holds a plain 50 % sparse matrix, but the perplexity is measured WITH 50 % activation sparsity (hooks),
   the paper's setting. It is not comparable with weight-only rows, and saving / reloading only the weights would drop the activation part.
   "param_ratio" counts weights only (0.5).
2. Activation pre-hooks instead of a wrapper module (same tensors, fp16 sort per token); lm_head is not touched (as official add_ap).
3. Dense inputs are cached on the CPU per window instead of on the GPU; k, v, q (and up, gate) share one cached tensor because it is identical.
4. Model fp16 both; official evaluates WikiText-2 with batches of 32 windows, harness with 1.
5. Paper against code, the code is followed: (a) the paper's setup appendix (arxiv_text.tex:760) sets the Hessian dampening to 0.1; the code default
   is percdamp 0.01 (utils.py:97) and run_example.sh does not override it. (b) The paper's score (eq. efficient:duo) and Algorithm 1 have no factor
   alpha; the code scales the residual terms of the score and of the update by scale_alpha 0.125 (utils.py:144, duogpt_utils.py:106, 136).
6. Harness-wide (PORTING rule 3): C4-train windows tokenized with the default (fast) AutoTokenizer, official use_fast=False; documents with
   > 2048 tokens, official >= (a document of exactly 2048 would make the official randint(0, -1) raise). Model LLaMA-7B, official LLaMA-2-7B."""
NAME = "duogpt-w50-a50"
KIND = "sparse+act-sparse"
VRAM = "32G"
TIMEOUT = "4h"
A_SPARSITY, PERCDAMP, BLOCK, ALPHA = 0.5, 0.01, 128, 0.125
GROUPS = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"], ["self_attn.o_proj"], ["mlp.up_proj", "mlp.gate_proj"], ["mlp.down_proj"]]
STATE = {"on": True}


def act_prune(x):
    thresh = torch.sort(x.abs(), dim=-1)[0][..., int(x.shape[-1] * A_SPARSITY)].unsqueeze(-1)
    return x * (x.abs() >= thresh)


def pre_hook(module, args):
    return (act_prune(args[0]),) + args[1:] if STATE["on"] else None


class Acc:
    def __init__(self, cols, dev, fp):
        self.H, self.C = torch.zeros(cols, cols, device=dev), torch.zeros(cols, cols, device=dev)
        self.a, self.n, self.fp = torch.zeros(cols, device=dev), 0, fp

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        for t in (self.H, self.C, self.a):
            t *= self.n / (self.n + 1)
        fp = self.fp[self.n].to(x.device).float()
        self.n += 1
        c = math.sqrt(1 / self.n)
        x = c * x
        dX = c * fp - x
        self.H += x.t() @ x
        self.C += dX.t() @ x
        self.a += (dX ** 2).sum(0)


def duo_prune(W, H, C, a, sparsity):
    dead = torch.diag(H) == 0
    H[dead, dead] = 1                                                   # in place: H is shared by the group (as official 70, 381), so only
    W[:, dead] = 0                                                      # the first member zeroes the dead columns
    perm = torch.argsort(torch.diag(H), descending=True)                # --act_order
    W, H, C, a = W[:, perm], H[perm][:, perm], C[perm][:, perm], a[perm]
    Q = torch.zeros_like(W)
    cols = W.shape[1]
    d = torch.arange(cols, device=W.device)
    H[d, d] += PERCDAMP * torch.diag(H).mean()
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    D = C @ U.T
    P = ALPHA * D.triu(1) @ U
    score_add = (a - (D.triu(1) ** 2).sum(1) + 2 * torch.diag(D) / torch.diag(U)) * ALPHA
    for i1 in range(0, cols, BLOCK):
        i2 = min(i1 + BLOCK, cols)
        W1 = W[:, i1:i2].clone()
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        U1, P1 = U[i1:i2, i1:i2], P[i1:i2, i1:i2]
        tmp = W1 ** 2 / torch.diag(U1).reshape(1, -1) ** 2 + W1 ** 2 * score_add[i1:i2].unsqueeze(0)
        mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / U1[i, i]
            W1[:, i:] -= err1.unsqueeze(1).matmul(U1[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(U[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:])
    return Q[:, torch.argsort(perm)]


@torch.no_grad()
def prune_model(model, windows, T):
    core = T["core"]
    layers = model.model.layers
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs = core._like(inps)
    dense, dense_outs = inps.clone(), core._like(inps)
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        lins = core.find_linears(layer)
        cache = {g[0]: [] for g in GROUPS}
        hs = [lins[n].register_forward_hook((lambda n: lambda m, a, o: cache[n].append(a[0].reshape(-1, a[0].shape[-1]).cpu()))(n)) for n in cache]
        core.run_layer(layer, dense, dense_outs, kwd)                    # dense stream, no hooks on this layer yet
        for h in hs:
            h.remove()
        for lin in lins.values():
            lin.register_forward_pre_hook(pre_hook)                      # activation sparsity on from here on (calibration + inference)
        for names in GROUPS:
            lead = lins[names[0]]
            acc = Acc(lead.in_features, lead.weight.device, cache[names[0]])
            h = lead.register_forward_hook(lambda m, a, o: acc.add(a[0].data))
            core.run_layer(layer, inps, outs, kwd)
            h.remove()
            for n in names:
                W = lins[n].weight.data
                W.copy_(duo_prune(W.float(), acc.H, acc.C, acc.a, T["sparsity"]).to(W.dtype))
            if torch.isnan(lead.weight).any():
                raise ValueError("NaN in weights")
        core.run_layer(layer, inps, outs, kwd)
        inps, outs, dense, dense_outs = outs, inps, dense_outs, dense
        if T["progress"]:
            T["progress"](i + 1, len(layers))
        T["log"](f"duogpt layer {i} done")
    return {"param_ratio": 0.5, "activation_sparsity": A_SPARSITY}
