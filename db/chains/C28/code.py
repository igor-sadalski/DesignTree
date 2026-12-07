"""LoSA (w. Wanda): iterative Wanda pruning + LoRA fine-tuning whose low-rank update is masked to the sparse support.

Paper : Huang, Zhang, Zheng, Liu, Lin, Yao, Ji, "Dynamic Low-Rank Sparse Adaptation for Large Language Models", ICLR 2025,
        arXiv 2502.14816
Code  : github.com/wzhuang-xmu/LoSA @ 51b4e578f2c2 -> papers/LoSA/code
        main.py (126-208), lib/prune.py prune_wanda (196-449), allocate_ranks (13-42), CKA/cka.py, and the modified PEFT layer
        peft/tuners/lora/layer.py (213, 293-294, 329-345). run.sh: LLaMA-7B, --prune_method wanda, sparsity 0.5.

NOT A REPRODUCTION: the official fine-tuning text is 10,000 Alpaca-GPT4 samples; here the LM loss is taken on the 128 C4 windows
(DEVIATIONS 1). The pruning side (C4 calibration, allocation, masks, ranks, schedule) is the official one.

Exact rule. W = frozen base weight, B A = LoRA factors of rank r = 8, scaling alpha/r = 2; the effective weight of every decoder
linear is  W + 2 * (B[:, :rk] A[:rk]) * (W != 0)  with a per-decoder-layer rank rk (layer.py 293-294, 332-339).
for t = 1..5:
  1. merge the adapters into W (main.py 127).
  2. s_t = S - S (1 - t/5)^3                                                               (prune.py 200; cubic schedule)
  3. layer-wise rates: run the first 64 windows, F_i = flattened inputs of decoder layer i (64 x tokens*d), linear CKA between
     all pairs of layers (biased HSIC, 262-271; Eq. linear_HSIC); temp_i = sum_{j != i} CKA_ij, normalised to sum 1;
     importance_i = exp(-temp_i) (beta = 1 in the Wanda branch, 291-293); minimise sum_i x_i importance_i  s.t. mean x = s_t,
     |x_i - s_t| <= 0.01 (delta 0.02 / 0.03 for s_t > 0.5 / 0.6; 203-208, 303-333). A linear program, solved exactly here.
  4. Wanda, sequentially, with 128 windows on the merged weights: per row, the int(C_in * x_i) lowest |W_ij| sqrt(scaler_row_j)
     of every linear of decoder layer i are set to 0 (347-417).
  5. layer reconstruction error  L_i = sum ((D_i - O_i) / ||D_i||_col)^2 / d,  D_i = dense layer outputs (stored once at the
     start from the dense stream), O_i = outputs of the pruned layer on the pruned stream (419-430).
  6. unmerge (subtract the adapter on the new support), then rk_i = allocate_ranks(L, mean rank 5 + t): clip(round(L_i / sum L *
     mean * n_layers), 1, 16), corrected by +-1 to the exact total (13-42). The factors have r = 8, so a rank above 8 acts as 8.
  7. fine-tune the LoRA factors with the LM loss (157-198): AdamW lr 2e-4, weight decay 1e-3, linear schedule with 30 % warm-up,
     clip 0.3, batch 4 x 2 accumulation, dropout 0.1, fresh optimiser each round; 1,000 samples in rounds 1-4, 6,000 in round 5
     (split train[4000:10000], main.py 178-182).
Finally merge the adapters: W + 2 (B A) * (W != 0), a plain masked weight matrix (215).
Hyperparameters: main.py lines 68-83 (LoRA), 122-124 (5 rounds, first mean rank 6), 152-175 (training).
Paper Table ppl_results, LLaMA-1 7B at 50 %: WikiText-2 6.82 (Wanda 7.26, Wanda + LoRA 6.84, dense 5.68). The released
script hard-codes seqlen 4096 for the evaluation (main.py:219), but the table's LLaMA-1 column matches 2,048 tokens (its Wanda 7.26 =
7.259 of Wanda in this benchmark; the LLaMA-2 dense 5.12 of the same table is the 4,096-token value), so 6.82 is comparable with this
benchmark's protocol, apart from the replaced fine-tuning data.
"""
import contextlib
import math

import numpy as np
import torch

NAME = "losa_wanda"
VRAM = "34G"
TIMEOUT = "8h"
ROUNDS, FIRST_MEAN_RANK, R, ALPHA, DROPOUT = 5, 6, 8, 16, 0.1
SAMPLES = (1000, 1000, 1000, 1000, 6000)
BATCH, ACCUM, LR, WD, CLIP, WARMUP, SEED = 4, 2, 2e-4, 1e-3, 0.3, 0.3, 0
CKA_WINDOWS, BETA = 64, 1.0
CHUNK_DIV = 8               # every 2048-token window is cut into 8 sequences of 256 tokens for the fine-tuning (DEVIATIONS 1)

DEVIATIONS = """
1. FINE-TUNING DATA (not a reproduction): C4-train windows instead of Alpaca-GPT4 (not in the repository snapshot; rule: only the 128
   windows). The 128 windows are cut into 1,024 sequences of 256 tokens, drawn without replacement and reshuffled when used up; the
   number of samples (10,000), steps (4 x 125 + 750) and all optimiser settings are official. 256 tokens is our
   guess of a typical Alpaca-GPT4 sample length (official max 1,024, no packing); every C4 token is seen about 10 times, whereas
   the official run sees each sample about once. The official samples are tokenised with BOS and EOS (main.py 62-63), have variable
   length, are padded with EOS (main.py 66) and batched by similar length (group_by_length, main.py 172); here every sequence has the
   same 256 tokens, no BOS / EOS is added, and the batches are random. No instruction data means the zero-shot claims of the paper are out of scope.
2. The linear program of step 3 is solved exactly (largest importances get the lower bound); the official code calls scipy SLSQP on
   the same problem, which stops short of the vertex (scipy is not an allowed import): the importances differ by only about 0.002 and
   ftol is 1e-6, so SLSQP ends after 10-12 iterations with 9-14 of 32 layers strictly between the bounds. The mean rate is the same;
   the per-layer rates differ by about 0.002 on average and 0.01 at most (checked with 32 importances of that range; CPU).
3. Optimiser: torch AdamW in fp32 instead of bitsandbytes paged 8-bit AdamW.
4. dtype: base weights stay fp16 (official: bf16) and LoRA factors are fp32 (official: bf16 in that PEFT version); training runs under
   bf16 autocast, calibration in fp16. The merge / unmerge arithmetic is done in fp32 and stored in fp16.
5. The LoRA product is not wrapped in its own checkpoint (layer.py 341-345); whole decoder layers are checkpointed instead. Same gradients.
6. Seed 0 and the harness's windows (official seed 4, same C4 shard). CKA uses the Gram matrices (64 x 64) directly, so the layer
   inputs need not be stored; same numbers. Dense layer outputs are kept in host memory (about 69 GB for 7B).
7. Official quirk kept: a weight zeroed in an early round stays 0 even if its layer's rate is lower later, so the final sparsity can be
   slightly above 50 %. A later, higher-rate round never revives weights.
"""


class _Lora:
    """The modified PEFT Linear: holds A, B, the current rank, and patches lin.forward."""

    def __init__(self, lin, gen):
        self.lin, self.rank, self.merged, self.train = lin, R, False, False
        o, i = lin.weight.shape
        d = lin.weight.device
        bound = 1 / math.sqrt(i)                                                   # kaiming_uniform_(a = sqrt 5)
        self.A = torch.nn.Parameter((torch.rand(R, i, generator=gen) * 2 - 1).mul_(bound).to(d))
        self.B = torch.nn.Parameter(torch.zeros(o, R, device=d))
        lin.forward = self.forward

    def delta(self):
        k = self.rank
        return (self.B[:, :k] @ self.A[:k]) * (self.lin.weight != 0) * (ALPHA / R)

    def forward(self, x):
        out = torch.nn.functional.linear(x, self.lin.weight, self.lin.bias)
        if self.merged:
            return out
        xd = torch.nn.functional.dropout(x, DROPOUT, self.train)
        return out + torch.nn.functional.linear(xd, self.delta())

    @torch.no_grad()
    def merge(self, sign=1):
        w = self.lin.weight.data
        w.copy_(w.float() + sign * self.delta().float())
        self.merged = sign > 0


def allocate_ranks(loss, rank, lo=1, hi=16):                                        # prune.py 13-42
    loss = np.asarray(loss, dtype=np.float64)
    r = np.clip(np.round(loss / loss.sum() * rank * len(loss)), lo, hi).astype(int)
    diff = int(r.sum() - rank * len(loss))
    if diff > 0:
        idx = np.where(r > lo)[0]
        for i in idx[np.argsort(loss[idx])][:diff]:
            r[i] -= 1
    elif diff < 0:
        idx = np.where(r < hi)[0]
        for i in idx[np.argsort(-loss[idx])][:-diff]:
            r[i] += 1
    return r.tolist()


def layer_rates(importance, s):
    """argmin sum x_i c_i, mean x = s, s - d <= x_i <= s + d: start at the upper bounds and lower the largest c_i first."""
    d = 0.01 if s <= 0.5 else 0.02 if s <= 0.6 else 0.03
    x = np.full(len(importance), s + d)
    excess = d * len(importance)
    for i in np.argsort(-np.asarray(importance), kind="stable"):
        cut = min(2 * d, excess)
        x[i] -= cut
        excess -= cut
    return np.maximum(x, 0)


def cka_importance(grams):
    G = []
    for g in grams:
        mean = g.mean(0, dtype=torch.float64)
        mean = mean - mean.mean() / 2
        G.append((g.double() - mean[None] - mean[:, None]).float())
    n = len(G)
    sim = torch.tensor([[float((G[i] * G[j]).sum() / (G[i].norm() * G[j].norm())) for j in range(n)] for i in range(n)], dtype=torch.float64)
    temp = sim.sum(1) - sim.diagonal()
    return torch.exp(-BETA * temp / temp.sum()).numpy()


def prune_model(model, windows, T):
    core, log, S = T["core"], T["log"], T["sparsity"]
    if T["prune_m"]:
        raise ValueError("LoSA: unstructured only (the official N:M path is a mixed N:8 scheme)")
    layers = model.model.layers
    dev = model.get_input_embeddings().weight.device
    cuda = dev.type == "cuda"
    cast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)) if cuda else contextlib.nullcontext
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    gen = torch.Generator().manual_seed(SEED)
    subsets = [core.find_linears(l) for l in layers]
    loras = [[_Lora(m, gen) for m in sub.values()] for sub in subsets]
    flat = [l for ls in loras for l in ls]

    @torch.no_grad()
    def dense_pass():
        """Outputs of every dense layer (host memory) and their column norms over all tokens."""
        inps, kw = core.capture_inputs(model, windows, dev, "cpu")
        feats, norms = [], []
        for layer in layers:
            outs = torch.zeros_like(inps)
            core.run_layer(layer, inps, outs, kw)
            feats.append(outs)
            norms.append(sum(outs[j].to(dev).float().pow(2).sum(0) for j in range(len(outs))).sqrt())
            inps = outs
        return feats, norms

    @torch.no_grad()
    def cka_pass():
        inps, kw = core.capture_inputs(model, windows[:CKA_WINDOWS], dev, "cpu")
        grams, outs = [], torch.zeros_like(inps)
        for layer in layers:
            F = inps.to(dev).reshape(len(inps), -1).float()
            grams.append(F @ F.t())
            del F
            core.run_layer(layer, inps, outs, kw)
            inps, outs = outs, inps
        return cka_importance(grams)

    @torch.no_grad()
    def prune_pass(rates, feats, norms):
        inps, kw = core.capture_inputs(model, windows, dev, "cpu")
        outs, recon = torch.zeros_like(inps), []
        for i, layer in enumerate(layers):
            sq = {k: 0.0 for k in subsets[i]}
            hs = [m.register_forward_hook((lambda k: lambda _, inp, o: sq.__setitem__(k, sq[k] + inp[0].reshape(-1, inp[0].shape[-1]).float().pow(2).sum(0)))(k))
                  for k, m in subsets[i].items()]
            core.run_layer(layer, inps, outs, kw)
            for h in hs:
                h.remove()
            for k, m in subsets[i].items():
                W = m.weight.data
                metric = W.abs() * torch.sqrt(sq[k] / len(inps)).reshape(1, -1)
                idx = torch.sort(metric, dim=-1, stable=True)[1][:, : int(W.shape[1] * rates[i])]
                W[torch.zeros_like(metric, dtype=torch.bool).scatter_(1, idx, True)] = 0
            core.run_layer(layer, inps, outs, kw)
            sc = norms[i].clamp_min(1e-12)
            recon.append(sum((((feats[i][j].to(dev).float() - outs[j].to(dev).float()) / sc) ** 2).sum().item() for j in range(len(outs))) / outs.shape[-1])
            inps, outs = outs, inps
        return recon

    ids = torch.cat([w.reshape(1, -1) for w in windows])
    c = max(8, ids.shape[1] // CHUNK_DIV)
    pool = ids[:, : ids.shape[1] // c * c].reshape(-1, c)
    order = []

    def finetune(n_samples):
        params = [p for l in flat for p in (l.A, l.B)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        batches = math.ceil(n_samples / BATCH)
        total = max(1, batches // ACCUM)
        warm = math.ceil(WARMUP * total)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        for l in flat:
            l.train = True
        last = float("nan")
        for t in range(total):
            lr = LR * (t / max(1, warm) if t < warm else max(0.0, (total - t) / max(1, total - warm)))
            opt.param_groups[0]["lr"] = lr
            last = 0.0
            for _ in range(ACCUM):
                if len(order) < BATCH:
                    order.extend(torch.randperm(len(pool), generator=gen).tolist())
                x = pool[[order.pop(0) for _ in range(BATCH)]].to(dev)
                with torch.enable_grad():
                    with cast():
                        loss = model(input_ids=x, labels=x, use_cache=False).loss / ACCUM
                    loss.backward()
                last += loss.item()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
        for l in flat:
            l.train = False
        model.gradient_checkpointing_disable()
        model.eval()
        if cuda:
            torch.cuda.empty_cache()
        return last

    for l in flat:
        l.merge(1)                                                                 # B = 0: still the dense model (main.py 113)
    feats, norms = dense_pass()
    for l in flat:
        l.merge(-1)
    torch_seed = torch.random.get_rng_state()
    torch.manual_seed(SEED)                                                        # LoRA dropout
    losses = []
    for t in range(1, ROUNDS + 1):
        for l in flat:
            l.merge(1)
        s_t = S - S * (1 - t / ROUNDS) ** 3
        rates = layer_rates(cka_pass(), s_t)
        recon = prune_pass(rates, feats, norms)
        for l in flat:
            l.merge(-1)
        ranks = allocate_ranks(recon, FIRST_MEAN_RANK + t - 1)
        for ls, r in zip(loras, ranks):
            for l in ls:
                l.rank = min(r, R)
        losses.append(finetune(SAMPLES[t - 1]))
        log(f"LoSA round {t}: target {s_t:.4f}, rates {rates.min():.3f}-{rates.max():.3f}, ranks {min(ranks)}-{max(ranks)}, last loss {losses[-1]:.4f}")
        if T.get("progress"):
            T["progress"](t, ROUNDS)
    for l in flat:
        l.merge(1)
        del l.lin.forward
    torch.random.set_rng_state(torch_seed)
    for p in model.parameters():
        p.requires_grad_(True)
    return {"finetune_samples": int(sum(SAMPLES)), "last_losses": losses}
