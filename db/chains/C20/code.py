"""BESA (row-wise): per-row sparsity learned block by block with a differentiable mask on the Wanda order.

Paper : Xu, Shao, Chen, Tang, Zhang, Gao, An, Qiao, Luo, "BESA: Pruning Large Language Models with Blockwise
        Parameter-Efficient Sparsity Allocation", arXiv 2402.16880, ICLR 2024.
Code  : github.com/OpenGVLab/LLMPrune-BESA @ 4158d7749cc8 (code_manifest.csv) -> papers/BESA/code.
Variant: row-wise, the paper's headline (WikiText-2 LLaMA-7B 50 %: 6.86; layer-wise 7.04, README table), command of main_exps.sh:
    --epochs 1 --d-coef 5 --sparsity-beta 5 --blocksize 1      (line 2, the first command, LLaMA-7B)

Rule, block by block on the pruned-model inputs X_l (main.py compress_model 197-339):
    target Y = f_l(X_l; W_l), the dense block on the pruned-stream inputs (no --prune-dense: refer_outs = outs, main.py:152)
    per row i of every linear: theta_i in R^101 = 0, beta_i = softmax(sigmoid(theta_i)) (sparse_layers.py update_sparsity), candidates
        p = 1.00, 0.99, ..., 0 (init_learn_sparsity), row sparsity alpha_i = beta_i . p                          (Eq. pruning-rate-repa)
    P(W_i,rank j) = keep-probability = 1 - sum_{d: j < int(C p_d)} beta_id, rank by Wanda |W| sqrt(scaler_row)    (Eq. pruning-prob)
    M = hard mask (row prunes its int(alpha_i C) lowest-Wanda weights), straight-through: M - P.detach() + P      (Eq. weight-mask)
    loss per window = sum ((Y - f_l(X; W o M)) / ||Y_channel||_2)^2 / d + 5 ((S - 0.5) / 0.5)^2                   (main.py:57-59, 99-107;
        S = numel-weighted mean of the linears' mean row sparsities, tools.get_sparsity)
    one epoch, one Prodigy step per window (batch 1, main.py --prune-batch-size 1), lr 1, betas (0.9, 0.999), beta3 sqrt(0.999), d0 1e-6,
        d_coef 5, no weight decay (optimizers/prodigy.py); GradScaler of timm's NativeScaler (init 65536).
    final: hard mask from the last theta (finish_learn_sparsity); the weights are never updated. The sparsity is held only by the
        penalty; nothing forces exactly 50 % (official behaviour; sparsity_actual in result.json tells).
"""
import math

import torch
from torch.func import functional_call

NAME = "besa"
NEEDS = ()
VRAM = "34G"
TIMEOUT = "6h"
EPOCHS, STEP, BETA, D_COEF, LR = 1, 0.01, 5.0, 5.0, 1.0        # main_exps.sh line 2; --sparsity-step 0.01, --prodigy-lr 1 (main.py)
L2_ALPHA, D0, EPS, INIT_SCALE = 1.0, 1e-6, 1e-8, 65536.0       # main.py --l2-alpha; prodigy.py; torch GradScaler default

DEVIATIONS = """
1. Inputs of block l+1 are recomputed with the final fp32-decided mask; officially they are the val_epoch outputs, made under fp16
   autocast, where alpha_i and alpha_i C are rounded in fp16 (near 50 %: spacing 1-2 for C = 4096, but 4 for C = 11008 of down_proj, where
   alpha_i itself has spacing 2^-12 to 2^-11; CPU simulation: up to 2 and about 5 weights per row). Given the same block inputs the final
   weights of a block are the same; later blocks see slightly different inputs.
2. Block forward: transformers 5.2 LlamaDecoderLayer (SDPA, harness) instead of the 4.31 eager attention. fp16 autocast on the GPU only in
   the training forward: the Wanda statistics, the targets Y and the pruned-stream outputs come from the harness in plain fp16, officially
   from autocast forwards (main.py:283-288, 78-79; the block's tensors are already fp16, so only rounding could differ). The backward runs
   outside autocast (officially inside, main.py:111). fp32 without autocast on the CPU test.
3. The row mask is a scatter by rank instead of the custom CUDA op mask_gen (same definition, test_mask_gen.py).
4. The sum over candidates P = 1 - beta @ prob_map is computed in the same matmul; gradients through autograd.grad on theta only.
5. Calibration: the harness's 128 C4-train windows (same shard and size as the official loader, same seed protocol as Wanda).
6. The loss scale only halves on non-finite gradients (its 2000-step growth cannot trigger: one scaler per block, 128 steps).
Paper and code disagree; the port follows the code:
a. Loss: the paper has ||Y - Y'||_F^2 + lambda (k(M)/T - alpha)^2 with k(M) the zero count (Eq. block-prune); the code divides every output
   channel by its L2 norm and the sum by d (main.py:81-82, 105-106), and penalises the soft level, beta ((S - 0.5) / 0.5)^2 with S the mean alpha.
b. Candidates: the paper has D = 100 and beta_D = 0; the code has 101 candidates 1.00 .. 0.00 and zeroes no beta (sparse_layers.py:117-118).
c. The code applies sigmoid before softmax (sigmoid_smooth, on by default, main.py:307); the published text only has beta in the simplex.
d. Mask: the paper prunes where P >= alpha (Eq. weight-mask); the code prunes the int(alpha C) lowest-Wanda weights (sparse_layers.py:193-195).
"""


class Prodigy:
    """optimizers/prodigy.py step() for one parameter group: lr 1, decouple, weight decay 0, no bias correction, no warm-up guard."""

    def __init__(self, params):
        self.p, self.b1, self.b2 = params, 0.9, 0.999
        self.b3 = math.sqrt(self.b2)
        self.d = self.dmax = D0
        self.num = 0.0
        self.st = [dict(s=torch.zeros_like(p), p0=p.detach().clone(), m=torch.zeros_like(p), v=torch.zeros_like(p)) for p in params]

    @torch.no_grad()
    def step(self, grads):
        d, dlr, den = self.d, self.d * LR, 0.0
        self_num = self.num * self.b3
        for p, g, s in zip(self.p, grads, self.st):
            self_num += (d / D0) * dlr * torch.dot(g.flatten(), (s["p0"] - p).flatten()).item()
            s["m"].mul_(self.b1).add_(g, alpha=d * (1 - self.b1))
            s["v"].mul_(self.b2).addcmul_(g, g, value=d * d * (1 - self.b2))
            s["s"].mul_(self.b3).add_(g, alpha=(d / D0) * dlr)
            den += s["s"].abs().sum().item()
        if den == 0:
            return
        self.num = self_num
        d_hat = D_COEF * self_num / den
        if d == D0:
            d = max(d, d_hat)
        self.dmax = max(self.dmax, d_hat)
        d = min(self.dmax, d * float("inf"))
        self.d = d
        for p, s in zip(self.p, self.st):
            p.addcdiv_(s["m"], s["v"].sqrt().add_(d * EPS), value=-dlr)


class Row:
    """SparseLinear with wise_dim "row", blocksize 1, metric Wanda (models/sparse_layers.py)."""

    def __init__(self, lin, sqnorm):
        self.W = lin.weight.data                                # model dtype (fp16)
        self.rows, self.cols = self.W.shape
        metric = self.W.abs() * torch.sqrt(sqnorm.reshape((1, -1)))
        self.order = torch.sort(metric, dim=-1, stable=True)[1]
        dev = self.W.device
        cand = torch.arange(1.0, -1 * STEP, -1 * STEP, device=dev)
        cand[-1] = 0.0
        self.cand = cand
        self.theta = torch.zeros((self.rows, len(cand)), device=dev, requires_grad=True)
        self.map = torch.zeros((len(cand), self.cols), device=dev)
        for k in range(len(cand)):
            self.map[k, :int(self.cols * cand[k].item())] = 1
        self.pos = torch.arange(self.cols, device=dev)

    def mask(self, st=True):
        """(hard mask with straight-through gradient, mean row sparsity)"""
        beta = self.theta.sigmoid().softmax(dim=-1)
        sp = beta @ self.cand                                   # fp16 under autocast, as officially
        n = (sp.detach() * self.cols).to(torch.long)
        hard = torch.ones((self.rows, self.cols), device=self.W.device)
        hard.scatter_(1, self.order, (self.pos.unsqueeze(0) >= n.unsqueeze(1)).float())
        if not st:
            return hard.to(self.W.dtype), sp.mean()
        prob = (1 - (beta @ self.map)).to(hard.dtype)
        P = torch.zeros_like(hard).scatter(1, self.order, prob)
        return (hard - P.detach() + P).to(self.W.dtype), sp.mean()


def prune_model(model, windows, T):
    dev = torch.device(T["device"])
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda")      # main.py inference_context
    target, rec = T["sparsity"], {"d": [], "S": [], "skipped": 0}

    def layer_fn(i, layer, L):
        rows = {n: Row(lin, L["stats"][n]["sqnorm"]) for n, lin in L["linears"].items()}
        total = sum(r.W.numel() for r in rows.values())
        thetas = [r.theta for r in rows.values()]
        opt, scale = Prodigy(thetas), INIT_SCALE
        fixed = {k: v.detach() for k, v in layer.named_parameters()}
        for _ in range(EPOCHS):
            for j in range(L["inps"].shape[0]):
                x, y = L["inps"][j:j + 1].to(dev), L["outs_densew"][j:j + 1].to(dev)
                with torch.enable_grad(), amp():
                    over, S = {}, 0
                    for n, r in rows.items():
                        M, sp = r.mask()
                        over[n + ".weight"] = torch.mul(r.W, M)
                        S = S + sp * (r.W.numel() / total)
                    out = functional_call(layer, {**fixed, **over}, (x,), L["kw"])
                    out = out[0] if isinstance(out, tuple) else out
                    sc = torch.norm(y.type(torch.float32).reshape((-1, y.shape[-1])).t(), p=2, dim=1)
                    l2 = (((y - out) / sc) ** 2).sum() / y.shape[-1]
                    loss = L2_ALPHA * l2 + BETA * ((S - target) / target) ** 2
                    scaled = loss * scale
                grads = torch.autograd.grad(scaled, thetas)
                if all(torch.isfinite(g).all() for g in grads):
                    opt.step([g / scale for g in grads])
                else:
                    scale *= 0.5
                    rec["skipped"] += 1
                del over, out, loss, scaled, grads, M, S
        with torch.no_grad():
            S = 0.0
            for n, r in rows.items():
                M, sp = r.mask(st=False)
                L["linears"][n].weight.data.mul_(M)
                S += sp.item() * r.W.numel() / total
        rec["S"].append(S)
        rec["d"].append(opt.d)
        T["log"](f"besa block {i}: sparsity {S:.4f}, prodigy d {opt.d:.3g}")

    T["seq_loop"](model, windows, layer_fn)
    return {"block_sparsity": rec["S"], "prodigy_d": rec["d"], "skipped_steps": rec["skipped"]}
