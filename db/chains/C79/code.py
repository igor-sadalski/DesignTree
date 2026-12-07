"""Free-Lunch: Wanda one-shot pruning, then local reconstruction of every decoder block (block size 1) towards the DENSE
model's block outputs, all weights of the block trained under the fixed mask (+ RMSNorm weights), AdamW + linear decay.

Paper : Wagner, Roux, Zimmer, Pokutta, "A Free Lunch in LLM Compression: Revisiting Retraining after Pruning",
        arXiv 2510.14444, NeurIPS 2026. Eq. (2) (functional / local reconstruction objective, Sec. 1), App. D
        ("Loss Function and Propagation Strategy": SP / MP / DP; MP + MSE = "mixed propagation (our default setting)",
        App. G), App. H Table 22 "Hyperparameter grids" (tab:hyperparameters).
Code  : github.com/ZIB-IOL/Free-Lunch-in-LLM-Compression @ f81dad9f608c (code_manifest.csv): main.py (defaults),
        runner.py (n_iterations, prune_model), prune_methods.py (PruneMethod.prune / reconstruct_weights),
        peft_methods.py (BlockOnlyFullFT), utilities.py (get_c4_for_calibration, prepare_calibration_input, WandaWrapper).

Configuration ported = the paper's main granularity result (PDF Table 3 = tab:allmodelsMP_reconstruction: "pruned to 50 %
unstructured ... The number of calibration samples for pruning is 1024 and the pruning method is Wanda", block size 1 =
B1, mixed propagation + MSE = the default of Sec. 3 / App. D). B1 is the best or tied-best granularity for both LLaMA
models at 50 % (LLaMA-3-8B 8.96 -> 7.72, LLaMA-2-13B 5.54 -> 5.25) and the granularity of Table 1 and Tables 2/4/18.

Exact official rule, sequentially over the decoder blocks l = 0..L-1 (prune_methods.py:149-347, block_size 1 =
pruning_block_size 1, so prune_every = reconstruct_every = 1):
  0. Calibration (utilities.py:360-401, reconstruct_with_max_information_data=True as in example_config.txt): N = 1024
     random C4-train crops of exactly L = min(L_model, 4096) tokens from documents longer than L. Batches of 2 samples
     are concatenated into one flat sequence with restarting position_ids (mask_pad_tokens=False,
     utilities.py:63-71), i.e. two independent causal sequences per step. Two streams are kept: X^ (inputs of block l
     produced by the already pruned AND reconstructed blocks < l) and X (the dense model's inputs of block l).
  1. Wanda statistics on X^ with the dense weights of block l (WandaWrapper.add_batch, utilities.py:916-946;
     propagate_sparse_activations_prune=True, main.py:66, prune_methods.py:316-325):
       scaler_row_j = (1/N) sum_n ||X^_{n,j}||^2;   S_ij = |W_ij| sqrt(scaler_row_j)              (prune_methods.py:234-236)
     mask: per output row the int(C_in s) smallest S_ij (torch.sort stable, prune_methods.py:268-272); N:M: the prune_n
     smallest of every prune_m inputs (utilities.py:21-28).  Target Y = f_l(X; W_l) (dense block on the DENSE inputs,
     use_dense_targets=True, prune_methods.py:77-78, 188-191, 292).
  2. Reconstruction (reconstruct_weights, prune_methods.py:368-530) of Eq. (2) with mixed propagation:
         min_{W^} (1/numel) || f_l(X^; M o W^) - f_l(X; W) ||_2^2        (nn.MSELoss(reduction="mean"), 431-432)
     trainable = every parameter of block l (BlockOnlyFullFT, peft_methods.py:50-82: the 7 linears through the
     prune.custom_from_mask reparametrisation W = W_orig o M, so pruned entries get zero gradient and stay zero, plus
     input_layernorm / post_attention_layernorm weights; constant_layer_norm=False, main.py:72), cast to fp32
     (408-411), forwards under torch.amp.autocast('cuda') = fp16 (471);
       optimizer  AdamW, lr = initial_lr, weight_decay 0 (414-419, 427), betas (0.9, 0.999), eps 1e-8 (torch defaults)
       schedule   get_linear_schedule_with_warmup(warmup int(0.1 n_it), n_it) (413, 428), stepped every iteration
       steps      n_it = n_epochs * ceil(N / batch_size) (runner.py:45-53), batch_size 2 (main.py:75, paper Sec. 3),
                  gradient_accumulation_steps 1 (main.py:83); the batches are visited in FIXED order, epoch after epoch
                  (no shuffling, 458-462)
       scaling    a fresh torch.amp.GradScaler per block (442): scale(loss).backward(); unscale_; step (skipped on
                  inf/nan); update (init 2^16, x2 after 2000 good steps, x0.5 on inf/nan); scheduler.step(); no clipping
     then the masks are made permanent (prune.remove, 526) and the block is cast back to fp16 (522-524).
  3. Next inputs: X^ <- f_l(X^; M o W^) (propagate_sparse_activations_reconstruct=True), X <- f_l(X; W) (dense).

Harness mapping: prune_model(model, windows, T) runs T["seq_loop"](dense_stream=True, needs=("sqnorm",)) on the
calibration windows: L["stats"][n]["sqnorm"] = scaler_row on the pruned-stream inputs (identical accumulation, see
Wanda/code.py), L["inps"] = X^, L["dense_outs"] = Y (dense block on the dense inputs), L["kw"] = block kwargs; seq_loop
then recomputes X^ with the final weights and advances the dense stream, i.e. steps 1-3 above.

Defaults (the paper does not print the selected lr / epochs, see DEVIATIONS 2):
  PRUNE_METHOD "wanda"   Table 3 / Tables 1, 2, 18 captions; example_config.txt prune_method wanda (main.py:42 = magnitude)
  BLOCK_SIZE 1           Table 3 (B1); main.py:76
  N_SAMPLES 1024         Table 3 caption; example_config.txt reconstruct_n_samples 1024 (main.py:63 = 128 debug value)
  BATCH 2                main.py:75; paper Sec. 3 "a batch size of 2"; tab:hyperparameters
  LR 5e-5                grid {1e-6, 5e-6, 1e-5, 5e-5, 1e-4} (Table 22); argmax for B1 in Fig. 4 (fig:qwen_lrs)
                         (arxiv_source/data/lr_ablation/qwen7granularities.txt: 1e-5 63.33, 5e-5 63.94, 1e-4 63.56 %)
  EPOCHS 5               grid {1, 5, 10} (Table 22); main.py:79 holds the debug value 3
  WARMUP_RATIO 0.1       prune_methods.py:413; paper Sec. 3
  WEIGHT_DECAY 0         prune_methods.py:417

Paper values (WikiText-2 perplexity, Wanda, 50 % unstructured, reconstruction block size 1):
  LLaMA-2-7B  6.05 -> 5.86 (PDF Table 18 = tab:all_llama2_per_matrix, 256 samples; dense printed as 4.86; magnitude
              12.77 -> 6.12, SparseGPT 6.13 -> 5.92); LLaMA-3-8B 8.96 -> 7.72 and LLaMA-2-13B 5.54 -> 5.25 (Table 3,
              1024 samples); LLaMA-3-8B 9.14 -> 7.68 with 2048 samples, 1.4 h on one H200 (Table 1).
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers

NAME = "free_lunch"
KIND = "sparse"
VRAM = "30G"                      # 13.5 GB fp16 model + one fp32 block with grads and AdamW state (~3.2 GB) + activations
TIMEOUT = "5h"
AUTOGRAD_SCOPE = "local"          # gradients of one decoder block on its own calibration windows, no dense-model grads

PRUNE_METHOD = "wanda"
BLOCK_SIZE = 1                    # one transformer block per reconstructed submodel
N_SAMPLES = 1024                  # calibration samples (windows of model.seqlen = 2048 tokens for LLaMA-1)
EXTRA_C4_FILE = "llama-7b_elsa_windows.npy"   # c4_data/prepare_c4.py: random crops of C4-train docs longer than 2048
BATCH = 2
EPOCHS = 5
LR = 5e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.0
BETAS, EPS = (0.9, 0.999), 1e-8   # torch AdamW defaults (prune_methods.py:427 passes only lr / weight_decay)
SCALER_INIT, SCALER_GROWTH, SCALER_BACKOFF, SCALER_INTERVAL = 65536.0, 2.0, 0.5, 2000   # torch.amp.GradScaler defaults
LOG = []

DEVIATIONS = """
1. Calibration data: 1024 windows of 2048 tokens = the harness's 128 C4-train windows followed by the first 896 windows of
   c4_data/llama-7b_elsa_windows.npy (WCT_C4_DIR, PORTING.md rule 3: the official run uses 8x the harness's data). Those are
   random 2048-token crops of C4-train shard-0 documents longer than 2048 tokens, the same filter as the official
   get_c4_for_calibration (utilities.py:360-401, reconstruct_with_max_information_data=True); the official draws its own
   1024 crops with a seeded torch.Generator. L = min(L_model, 4096) = 2048 for LLaMA-1. The same 1024 windows feed the
   Wanda statistics and the reconstruction, as in the official code (prune_methods.py:91-93).
2. Learning rate and epochs: the paper grid-searches lr in {1e-6, 5e-6, 1e-5, 5e-5, 1e-4} x epochs in {1, 5, 10} per
   setting and keeps the model with the best WikiText-2 perplexity (README: "The model with the best WikiText-2 perplexity
   is saved"; Table 22), which rule 3 forbids, and it does not print the selected values. LR 5e-5 = the best
   block-size-1 value of the paper's only published lr sweep (Fig. 4, Qwen-2.5-7B-Instruct 2:4, 1024 samples, zero-shot accuracy);
   EPOCHS 5 = the middle of the grid, consistent with the paper's timings (Fig. 2: LLaMA-3-8B, 1024 samples, B1, 49.5
   min on H100; one epoch of 1024 x 4096 tokens through 32 blocks is roughly 10 min of fwd+bwd). Not tuned on any data.
3. Propagation: mixed propagation (inputs from the pruned prefix, targets from the dense model), the paper's stated
   default (Sec. 3, App. D, App. G "mixed propagation (our default setting)") = propagate_sparse_activations_reconstruct
   True + use_dense_targets True in the code; the Wanda statistics use the pruned stream (main.py:66 default). The repo's
   example_config.txt sets both propagate flags False, which in this code is dense propagation (inputs and targets of the
   dense model); the paper's text decides.
4. Model: the harness's LLaMA-1-7B (fp16, sdpa attention, seqlen 2048) instead of LLaMA-2/3 (flash_attention_2, seqlen
   4096). A batch of 2 windows is a [2, 2048] batch with the causal mask instead of one flattened [1, 4096] sequence with
   restarting position_ids (flash-attn varlen): the same two independent causal sequences.
5. The mask is applied as F.linear(x, W o M) during training (official: torch.nn.utils.prune.custom_from_mask, same
   forward and the same zero gradient on pruned entries; masked entries keep their stale values until W <- W o M at the
   end, as prune.remove does). The GradScaler is written out by hand (same constants and step-skipping); on the CPU test
   (no CUDA) autocast is off and the scaling bookkeeping runs unchanged.
6. wandb logging, the optional validation loss (log_train_loss), frac_skip_rec and the multi-GPU device maps are not
   ported (all off in the paper's setting).
"""


def _windows(windows, T):
    """The harness's windows, topped up to N_SAMPLES with C4-train windows from WCT_C4_DIR (tiny test model: as given)."""
    wins = [w.reshape(1, -1).long() for w in windows]
    if T["fake"] or len(wins) >= N_SAMPLES:
        return wins
    extra = np.load(os.path.join(os.environ["WCT_C4_DIR"], EXTRA_C4_FILE), mmap_mode="r")
    seqlen = wins[0].shape[1]
    assert extra.shape[1] == seqlen, (extra.shape, seqlen)
    rows = np.asarray(extra[:N_SAMPLES - len(wins)], dtype=np.int64)
    return wins + [torch.from_numpy(r).reshape(1, -1) for r in rows]


def wanda_prune_mask(W, sqnorm, sparsity, prune_n, prune_m, core):
    """prune_methods.py:234-236, 265-275: S = |W| sqrt(scaler_row); True = prune (row-wise stable sort / N:M)."""
    score = W.float().abs() * torch.sqrt(sqnorm.float().reshape(1, -1))
    return core.select_mask(score, sparsity, "row", prune_n, prune_m)


def _run(layer, x, kw):
    o = layer(x, **kw)
    return o[0] if isinstance(o, tuple) else o


def reconstruct_block(layer, linears, keep, inps, targets, kw, device):
    """reconstruct_weights (prune_methods.py:368-530) for one block: MSE to the dense targets, AdamW + linear schedule."""
    cuda = device.type == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.float16) if cuda else torch.autocast("cpu", enabled=False)
    dtype0 = next(layer.parameters()).dtype
    layer.float()                                            # trainable parameters in fp32 (408-411)
    masks = {n: keep[n].to(device=lin.weight.device, dtype=torch.float32) for n, lin in linears.items()}
    for n, lin in linears.items():                           # W = W_orig o M (prune.custom_from_mask)
        lin.forward = (lambda l, m: lambda x: F.linear(x, l.weight * m, l.bias))(lin, masks[n])
    params = list(layer.parameters())                        # BlockOnlyFullFT: every parameter of the block
    for p in params:
        p.requires_grad_(True)
    n_batches = math.ceil(inps.shape[0] / BATCH)
    n_it = EPOCHS * n_batches                                # runner.py:45-53
    opt = torch.optim.AdamW([{"params": params, "lr": LR, "weight_decay": WEIGHT_DECAY}], betas=BETAS, eps=EPS)
    sched = transformers.get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO * n_it), n_it)
    scale, good, skipped = SCALER_INIT, 0, 0                 # fresh GradScaler per block (442)
    ep_loss, first, last = torch.zeros((), device=device), None, None
    layer.train()
    t0 = time.perf_counter()
    try:
        with torch.enable_grad():                            # the harness's seq_loop runs under torch.no_grad()
            for it in range(n_it):
                b = it % n_batches                           # fixed batch order, epoch after epoch (458-462)
                x = inps[b * BATCH:(b + 1) * BATCH].to(device, non_blocking=True)
                y = targets[b * BATCH:(b + 1) * BATCH].to(device, non_blocking=True)
                with autocast:
                    loss = F.mse_loss(_run(layer, x, kw).float(), y.float())
                (loss * scale).backward()                    # gradScaler.scale(loss).backward()
                grads = [p.grad for p in params if p.grad is not None]
                for g in grads:                              # gradScaler.unscale_(optimizer)
                    g.div_(scale)
                finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())   # one sync per step
                if finite:                                   # gradScaler.step / update
                    opt.step()
                    good += 1
                    if good >= SCALER_INTERVAL:
                        scale, good = scale * SCALER_GROWTH, 0
                else:
                    scale, good, skipped = scale * SCALER_BACKOFF, 0, skipped + 1
                sched.step()                                 # stepped every iteration (509)
                opt.zero_grad(set_to_none=True)
                ep_loss += loss.detach()
                if b == n_batches - 1:
                    v = ep_loss.item() / n_batches
                    first = v if first is None else first
                    last, ep_loss = v, torch.zeros((), device=device)
    finally:
        layer.eval()
        for p in params:
            p.requires_grad_(False)
            p.grad = None
        with torch.no_grad():                                # prune.remove: W <- W_orig o M
            for n, lin in linears.items():
                lin.weight.mul_(masks[n])
                lin.__dict__.pop("forward", None)            # back to nn.Linear.forward
        layer.to(dtype0)                                     # 522-524
    del opt, sched, masks
    return {"steps": n_it, "skipped": skipped, "loss_epoch1": first, "loss_last_epoch": last,
            "seconds": time.perf_counter() - t0}


def prune_model(model, windows, T):
    core, log = T["core"], T["log"]
    sparsity, pn, pm = T["sparsity"], T["prune_n"], T["prune_m"]
    wins = _windows(windows, T)
    log(f"free-lunch: {len(wins)} calibration windows ({len(windows)} harness + {len(wins) - len(windows)} from "
        f"{EXTRA_C4_FILE}), block size {BLOCK_SIZE}, {EPOCHS} epochs x {math.ceil(len(wins) / BATCH)} steps, lr {LR}")
    LOG.clear()

    def layer_fn(i, layer, L):
        linears = L["linears"]
        with torch.no_grad():                                # Wanda on the pruned stream, then zero the pruned weights
            keep = {}
            for n, lin in linears.items():
                mask = wanda_prune_mask(lin.weight.data, L["stats"][n]["sqnorm"], sparsity, pn, pm, core)
                lin.weight.data.masked_fill_(mask, 0)
                keep[n] = ~mask
        info = reconstruct_block(layer, linears, keep, L["inps"], L["dense_outs"], L["kw"], core.layer_device(layer))
        info["layer"] = i
        LOG.append(info)
        log(f"free-lunch block {i}: mse epoch 1 {info['loss_epoch1']:.4g} -> last {info['loss_last_epoch']:.4g} "
            f"({info['steps']} steps, {info['skipped']} skipped, {info['seconds']:.0f}s)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    T["seq_loop"](model, wins, layer_fn, dense_stream=True, needs=("sqnorm",))
    return {"freelunch_windows": len(wins), "freelunch_steps_per_block": LOG[0]["steps"] if LOG else 0,
            "freelunch_skipped_steps": sum(x["skipped"] for x in LOG),
            "freelunch_mean_last_loss": sum(x["loss_last_epoch"] for x in LOG) / max(len(LOG), 1),
            "freelunch_train_s": sum(x["seconds"] for x in LOG)}
