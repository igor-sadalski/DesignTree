"""EBFT: Wanda mask, then block-wise fine-tuning of every weight of the decoder block on its reconstruction error.

Paper : Guo, Xu, Ouyang, "EBFT: Effective and Block-Wise Fine-Tuning for Sparse LLMs", arXiv 2402.12419 (arXiv only).
        Eq. (block-wise reconstruction error, Sec. 3 / Alg. 1): for block l with inputs X_l (from the already fine-tuned
        sparse blocks < l) minimise  L = || f_l(W_l * M_l; X_l) - f_l(W_l^0; X_l) ||_2^2  over W_l by back-propagation,
        M_l fixed; the target is the DENSE block applied to the same (sparse-stream) inputs.
Code  : github.com/sunggo/EBFT @ 76ded250dde8 (code_manifest.csv); README command for LlamaV1-7B:
        main.py --prune_method wanda --density 0.5 --sparsity_type unstructured --learning_rate 0.0002
        -> lib/prune_ft.py prune_wanda (162-261) with lib/finetune.py train (34-92) / val (17-32) /
        prepare_optimizer_and_scheduler (95-117), lib/linear_type.py LinearMasked (41-60), lib/layerwrapper.py WrappedGPT.

Exact official rule (prune_wanda), sequentially over the decoder blocks; inps = calibration activations of block l
(outputs of the already pruned AND fine-tuned blocks < l), kept on the CPU and moved per batch:
  1. outs = layer(inps) with the DENSE weights of block l (prune_rate 0), under torch.cuda.amp.autocast (197-198);
     WrappedGPT.add_batch hooks collect scaler_row_j = mean over windows of ||X_j||_2^2 (fp32) during that pass.
  2. Wanda mask per linear (204-232): W_metric = |W| * sqrt(scaler_row);  per output row keep the int(C_in * density)
     largest (torch.sort stable, descending); mask[row, idx] = 1; N:M: keep the prune_n largest of every prune_m inputs
     (the repo's N:M "prune_n" counts KEPT weights; here PATTERN is unstructured).
  3. train (finetune.py 34-92): LinearMasked.forward computes F.linear(x, mask * weight) (linear_type.py 52-55);
     every parameter of the block whose name does not contain "mask" is trained (q,k,v,o,gate,up,down AND the two
     RMSNorm weights; mark_only_weights_as_trainable, prepare_optimizer_and_scheduler 101-107):
       AdamW(lr=args.learning_rate, weight_decay=0.1, betas=(0.9, 0.95), eps 1e-8)      (options.py 15-19, finetune 109-113)
       get_linear_schedule_with_warmup(warmup 0, max_steps = epochs * (nsamples // batch_size))   (114-116; 10 * 256//8 = 320)
       loss = nn.MSELoss(reduction="mean")(layer(inputs)[0], outs)  per batch, forward under autocast (54-56)
       scaler = torch.cuda.amp.GradScaler() (module level, ONE scaler for all blocks, finetune.py 14):
         scaler.scale(loss).backward(); clip_grad_norm_(layer.parameters(), 1.0); scaler.step(optimizer);
         scaler.update(); lr_scheduler.step(); zero_grad                                       (60-67)
       NOTE the official order clips the SCALED gradients (no scaler.unscale_ before the clip): with the initial
       scale 2^16 the clip is always active, so the optimizer sees gradients of norm 1 / scale (~1.5e-5), far below
       AdamW's eps, i.e. the effective step is much smaller than lr. The code decides: this file reproduces that order
       and the GradScaler bookkeeping (init 65536, growth 2 every 2000 good steps, backoff 0.5 on inf/nan, step skipped).
     data: TensorData(inps, outs) shuffled, batch_size 8, epochs 10 (options.py 22, 25); no early stopping in the code
     (the paper mentions one, the code decides).
  4. weight.data = mask * weight.data (246-247), then outs = layer(inps) with the sparse fine-tuned block -> next inps.
Defaults of the official run: nsamples 256 windows x seqlen 1024 of C4 train, seed 0 (options.py 6, 26; paper Sec. 3),
learning_rate 2e-4 (README), density 0.5, batch 8, epochs 10, infer_batch_size 16, model loaded in fp32 (main.py 26-35)
with fp16 autocast forwards.

Harness mapping: prune_model(model, windows, T) runs T["seq_loop"](needs=("sqnorm",)); per block, L["stats"][n]["sqnorm"]
is WrappedGPT.scaler_row (identical accumulation, see Wanda/code.py), L["outs_densew"] is step 1's target, L["inps"] the
sparse-stream inputs, L["kw"] the block kwargs (position embeddings broadcast over the batch dimension). The block is
cast to fp32 for the optimisation (the official model IS fp32) and back to the model dtype afterwards; the forward of
every nn.Linear is replaced by F.linear(x, weight * mask) for the duration of the fine-tuning (LinearMasked).

DEVIATIONS (each with its reason):
  1. Calibration = the harness's 128 C4-train windows of 2048 tokens (seed 0) instead of 256 windows of 1024 tokens:
     same 262,144 tokens. BATCH = 4 windows (8,192 tokens per step, as the official 8 x 1024) keeps the official
     320 optimizer steps per block (10 epochs x 32 steps) and the same linear-decay schedule.
  2. Weights: the harness model is fp16; each block is converted to fp32 before and back to fp16 after its fine-tuning
     (the official run keeps the whole model in fp32 and evaluates a saved fp16 copy, main.py 105). The Wanda metric is
     taken on the fp16 weights (official: fp32 weights; |W| differs by the fp16 rounding of the checkpoint only).
  3. The targets `outs` come from the harness's fp16 forward of the dense block (L["outs_densew"]); the official computes
     them under fp16 autocast of an fp32 block (same fp16 matmuls, fp32 residual adds).
  4. Shuffling: the official DataLoader(shuffle=True) draws from torch's global RNG (seeded 0 at start-up); here a
     torch.Generator seeded 0 gives the per-epoch permutations (different but equally random order).
  5. On the CPU test (no CUDA) autocast is disabled (fp32 forwards); the loss scaling, the clip of the scaled gradients
     and the scaler bookkeeping run exactly as on the GPU, where the forwards use fp16 autocast as in the official run.
  6. The per-block loss curves / lr plots (matplotlib PNGs) and the CSV of init/final losses are not written; init and
     final reconstruction losses are logged instead.
Paper value, LlamaV1-7B 50 % unstructured, Wanda init + EBFT: WikiText-2 perplexity 6.81 (Table 1).
"""
import math
import time

import torch
import torch.nn.functional as F
import transformers

NAME = "ebft"
VRAM = "40G"
TIMEOUT = "3h"
AUTOGRAD_SCOPE = "local"          # gradients of one decoder block on its own calibration windows, no dense-model grads

LR = 2e-4                         # README --learning_rate 0.0002
WEIGHT_DECAY = 0.1                # options.py:17
BETAS = (0.9, 0.95)               # options.py:18-19
MAX_GRAD_NORM = 1.0               # options.py:20
WARMUP_STEPS = 0                  # options.py:21
EPOCHS = 10                       # options.py:25
BATCH = 4                         # official 8 windows x 1024 tokens = 8192 tokens per step (deviation 1)
INFER_BATCH = 16                  # options.py:28 (val / target passes)
SCALER_INIT, SCALER_GROWTH, SCALER_BACKOFF, SCALER_INTERVAL = 65536.0, 2.0, 0.5, 2000   # torch GradScaler defaults
SHUFFLE_SEED = 0                  # options.py:5 (args.seed, torch.random.manual_seed in main.py)
LOG = []


def wanda_keep_mask(W, sqnorm, density, prune_n, prune_m):
    """prune_ft.py 204-232: True = keep. Unstructured: per row the int(C_in * density) largest |W| sqrt(scaler_row)
    (stable descending sort); N:M: the (prune_m - prune_n) largest of every prune_m consecutive inputs (the repo keeps
    `prune_n` per group; the harness's prune_n counts pruned weights)."""
    metric = W.float().abs() * torch.sqrt(sqnorm.float().reshape(1, -1))
    keep = torch.zeros_like(metric, dtype=torch.bool)
    if prune_n:
        rows, cols = metric.shape
        idx = torch.topk(metric.reshape(rows, cols // prune_m, prune_m), prune_m - prune_n, dim=-1, largest=True)[1]
        return keep.reshape(rows, cols // prune_m, prune_m).scatter_(2, idx, True).reshape(rows, cols)
    idx = torch.sort(metric, dim=-1, stable=True, descending=True)[1][:, :int(metric.shape[1] * density)]
    return keep.scatter_(1, idx, True)


def _run(layer, x, kw):
    o = layer(x, **kw)
    return o[0] if isinstance(o, tuple) else o


def _val(layer, inps, outs, kw, device, autocast):
    """finetune.py val(): mean MSE over all windows, batches of INFER_BATCH, no grad."""
    tot = 0.0
    with torch.no_grad(), autocast:
        for j in range(0, inps.shape[0], INFER_BATCH):
            x = inps[j:j + INFER_BATCH].to(device, non_blocking=True)
            y = outs[j:j + INFER_BATCH].to(device, non_blocking=True)
            tot += F.mse_loss(_run(layer, x, kw).float(), y.float()).item() * x.shape[0]
    return tot / inps.shape[0]


def finetune_block(layer, linears, keep, inps, outs, kw, device, scaler, gen, log):
    """finetune.py train(): AdamW + linear decay on every parameter of the block, masked linears, MSE to `outs`."""
    dtype0 = next(layer.parameters()).dtype
    cuda = device.type == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.float16) if cuda else torch.autocast("cpu", enabled=False)
    layer.float()
    masks = {n: keep[n].to(device=linears[n].weight.device, dtype=torch.float32) for n in linears}
    for n, lin in linears.items():            # LinearMasked.forward: F.linear(x, mask * weight, bias)
        lin.forward = (lambda l, m: lambda x: F.linear(x, m * l.weight, l.bias))(lin, masks[n])
    init_loss = _val(layer, inps, outs, kw, device, autocast)
    n_batches = inps.shape[0] // BATCH
    max_steps = math.ceil(EPOCHS * max(n_batches, 1))
    params = [p for p in layer.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": params, "weight_decay": WEIGHT_DECAY, "lr": LR}], weight_decay=WEIGHT_DECAY,
                            betas=BETAS)
    sched = transformers.get_linear_schedule_with_warmup(opt, num_warmup_steps=WARMUP_STEPS, num_training_steps=max_steps)
    layer.train()
    t0 = time.perf_counter()
    losses, skipped = [], 0
    grad_ctx = torch.enable_grad()               # the harness's seq_loop runs under torch.no_grad()
    grad_ctx.__enter__()
    for _ in range(EPOCHS):
        perm = torch.randperm(inps.shape[0], generator=gen)
        for b in range(n_batches):              # 128 windows / 4 = 32 full batches (official 256 / 8 = 32)
            idx = perm[b * BATCH:(b + 1) * BATCH]
            x = inps[idx].to(device, non_blocking=True)
            y = outs[idx].to(device, non_blocking=True)
            with autocast:
                loss = F.mse_loss(_run(layer, x, kw).float(), y.float())
            (loss * scaler["scale"]).backward()                       # scaler.scale(loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)   # official: clip of the SCALED gradients
            if torch.isfinite(norm):                                  # scaler.step: unscale, step unless inf/nan
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(scaler["scale"])
                opt.step()
                scaler["good"] += 1
                if scaler["good"] >= SCALER_INTERVAL:                 # scaler.update(): growth
                    scaler["scale"] *= SCALER_GROWTH
                    scaler["good"] = 0
            else:
                scaler["scale"] *= SCALER_BACKOFF                     # scaler.update(): backoff, step skipped
                scaler["good"] = 0
                skipped += 1
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
    grad_ctx.__exit__(None, None, None)
    layer.eval()
    for p in params:
        p.requires_grad_(False)
    with torch.no_grad():                        # prune_ft.py 246-247: weight = mask * weight
        for n, lin in linears.items():
            lin.weight.mul_(masks[n])
            del lin.forward                      # back to nn.Linear.forward
    final_loss = _val(layer, inps, outs, kw, device, autocast)
    layer.to(dtype0)
    del opt, sched, masks
    return {"init_loss": init_loss, "final_loss": final_loss, "steps": len(losses), "skipped_steps": skipped,
            "last_loss": losses[-1] if losses else None, "seconds": time.perf_counter() - t0}


def prune_model(model, windows, T):
    device = torch.device(T["device"]) if not isinstance(T["device"], torch.device) else T["device"]
    density = 1.0 - T["sparsity"]
    pn, pm = T["prune_n"], T["prune_m"]
    scaler = {"scale": SCALER_INIT, "good": 0}        # finetune.py:14, one GradScaler for the whole run
    gen = torch.Generator().manual_seed(SHUFFLE_SEED)
    log = T["log"]
    LOG.clear()

    def layer_fn(i, layer, L):
        linears = L["linears"]
        with torch.no_grad():
            keep = {n: wanda_keep_mask(lin.weight.data, L["stats"][n]["sqnorm"], density, pn, pm)
                    for n, lin in linears.items()}
        dev = T["core"].layer_device(layer)
        info = finetune_block(layer, linears, keep, L["inps"], L["outs_densew"], L["kw"], dev, scaler, gen, log)
        info["layer"] = i
        LOG.append(info)
        log(f"ebft block {i}: loss {info['init_loss']:.4g} -> {info['final_loss']:.4g} ({info['steps']} steps, "
            f"{info['skipped_steps']} skipped, scale {scaler['scale']:.0f}, {info['seconds']:.0f}s)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    T["seq_loop"](model, windows, layer_fn, needs=("sqnorm",))
    return {"ebft_steps_per_block": LOG[0]["steps"] if LOG else 0, "ebft_final_scale": scaler["scale"],
            "ebft_mean_final_loss": sum(x["final_loss"] for x in LOG) / max(len(LOG), 1)}
