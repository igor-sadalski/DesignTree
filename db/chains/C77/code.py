"""PERP: one-shot magnitude pruning, then a short parameter-efficient retraining (MaskLoRA + norm scales + head) on C4.

Paper : Zimmer, Andoni, Spiegel, Pokutta, "PERP: Rethinking the Prune-Retrain Paradigm in the Era of LLMs", arXiv 2312.15230
        (arXiv only; v1 Dec 2023, v3 2024). Sec. 3.2 "Closing the gap: Low-Rank Adaptation" (MaskLoRA), Sec. 2.3 and App. A.2
        (training settings), App. B tables for LLaMA-2-7B.
Code  : github.com/ZIB-IOL/PERP @ 0d4554b512cb (code_manifest.csv): main.py (defaults), runner.py (Trainer), peft_methods.py
        (SelectivePEFT), customLayers.py (MaskLoRALayer), prune_methods.py (PruneMethod), utilities.py (SelectiveMethods).

Configuration ported = the paper's LLaMA-2-7B 50 % unstructured RETRAINING result (App. B, "LLaMA-2-7B/13B: Parameter-efficient
retraining approaches", and "LLaMA-2-7B/13B and Mixtral-8x7B: Perplexity comparison of all LoRA-variants"): MAGNITUDE pruning
(main.py:31 prune_method='magnitude'; every LLaMA retraining table of the paper is "retraining magnitude pruned models") followed by
training_mode 'retrain' with SelectivePEFT (main.py:35-36), lora_type 'mask_lora' (main.py:44). Wanda/SparseGPT appear in the
paper's LLaMA tables only in the layer-wise RECONSTRUCTION mode, which is not the headline method.

Exact official rule:
  1. Pruning (prune_methods.py:72-106, no calibration data for magnitude): for every nn.Linear of every decoder block,
       W_metric = |W|  (fp16);  thresh = sort(W_metric.flatten())[int(numel * s)];  W_mask = W_metric <= thresh;  W[W_mask] = 0
     (per MATRIX threshold, prune.custom_from_mask then prune.remove, i.e. the zeros are written into the weight). N:M
     (utilities.py:26-34): the prune_n smallest |W| of every prune_m consecutive inputs of a row (topk largest=False).
  2. PEFT (peft_methods.py SelectivePEFT 46-134, runner.py make_model_param_efficient 165-178): all parameters frozen, then
       - LoRA adapters (peft LoraConfig r=16, lora_alpha=32, dropout 0, bias "none"; main.py:41-43, peft_methods.py:104-113) on
         q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (peft_methods.py:79-90) replaced by MaskLoRALayer
         (customLayers.py:126-160):  forward  y = (W + scaling * M o (B A)) x + b,  M = (W != 0) recomputed every forward
         (fused_lora_masked_matmul 118-124), scaling = alpha / r = 2, peft init (A kaiming_uniform a=sqrt 5, B = 0; "same
         initialization as the original LoRA", 132-134); merge at the end W <- W + scaling * M o (B A) (set_effective_weights
         147-160): the mask is preserved exactly, the result is a plain masked weight.
       - lm_head (peft_use_lm_head=True, main.py:39; peft_methods.py:69-73): classical LoRA  y = W x + scaling * B (A x),
         merged as W <- W + scaling * B A (peft merge, peft_methods.py:175-178). The head is dense, so nothing is destroyed.
       - all biases (peft_use_bias, main.py:37; utilities.py:382-396; LLaMA has none) and all LayerNorm / RMSNorm parameters
         (peft_use_ln, main.py:38; utilities.py:399-416) are trainable. Trainable parameters are cast to fp32 (runner.py:173-176),
         the rest of the model stays fp16 (runner.py:66).
  3. Retraining (runner.py train_on_c4 208-258, HF Trainer): C4 train (en shard 00000, runner.py:136-147), each document one
     sample (tokenizer padding/truncation to model.seqlen = 4096 for LLaMA-2, runner.py:77-81, 143; pad = eos, runner.py:335;
     DataCollatorForLanguageModeling(mlm=False) -> labels -100 at pad positions, runner.py:255), Trainer RandomSampler.
       optimizer   adamw_torch (runner.py:234): AdamW betas (0.9, 0.999), eps 1e-8 (TrainingArguments defaults), weight_decay 0
                   (runner.py:224, main.py:53; paper App. A.2 "we set the weight decay to zero")
       schedule    linear decay to 0 with warmup_ratio 0.1 (runner.py:222-223), max_steps = n_iterations
       iterations  1000 (paper Sec. 3.2: "iterations fixed at 1000"; App. C: "retraining ... for 1000 iterations"; main.py:51 holds
                   the debug value 20)
       batch       per_device_train_batch_size 2 x gradient_accumulation_steps 4 (paper App. A.2: "batch size of 2 and gradient
                   accumulation for 4 steps for all models with less than 30 billion parameters"; main.py:50/54 hold debug 1 x 2)
       lr          initial_lr 5e-4 (main.py:52); the paper tunes {5e-6, 1e-5, 5e-5, 1e-4, 5e-4} per model and variant (App. A.2)
       precision   fp16=True (runner.py:232) -> torch.autocast fp16 forwards + dynamic loss scaling (GradScaler: init 65536, growth
                   2 every 2000 good steps, backoff 0.5, step skipped on inf/nan), max_grad_norm 1.0 (TrainingArguments default)
       memory      gradient_checkpointing=True (runner.py:233, main.py:55)
  4. at_train_end (peft_methods.py:163-181): adapters merged as in 2., the model is then plain fp16 + fp32 norm weights.

Harness mapping: prune_model(model, windows, T). Step 1 runs directly on the fp16 model (magnitude needs no calibration data; the 128
windows are unused in the real run and serve as the training data of the CPU test). Steps 2-4 run on the whole model with the
causal-LM loss of C4-train windows read from WCT_C4_DIR (PORTING.md rule 3, see DEVIATIONS 1). Decoder linears end as plain masked
fp16 matrices with the magnitude mask -> KIND "sparse"; lm_head and the RMSNorm weights are updated in place (dense, never pruned).

Paper values, LLaMA-2-7B, 50 % unstructured, WikiText-2 perplexity (App. B): dense 5.11; magnitude, no retraining 14.90;
magnitude + MaskLoRA retraining 6.49 ("Parameter-efficient retraining approaches" table, % trainable 0.590) and 6.46 ("all LoRA-variants"
table); the layer-wise reconstruction table has Wanda 7.38 -> 6.16 and SparseGPT 6.53 -> 6.18 (not the configuration ported here).
"""
import contextlib
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers

NAME = "perp"
KIND = "sparse"
VRAM = "40G"
TIMEOUT = "6h"
AUTOGRAD_SCOPE = "global"          # whole-model causal-LM gradients of the adapters (no dense-model gradient caches)

# ---- official hyper-parameters (locations in the docstring) ----
PRUNE_METHOD = "magnitude"         # main.py:31
LORA_R, LORA_ALPHA = 16, 32        # main.py:41-42 (lora_dropout 0, main.py:43; MaskLoRA ignores dropout anyway)
TRAIN_BIASES, TRAIN_LN, TRAIN_LM_HEAD = True, True, True     # main.py:37-39
STEPS = 1000                       # paper Sec. 3.2 / App. C (official budget, fits in the 6 h of PORTING.md rule 6)
MICRO_BATCH, ACCUM = 2, 4          # paper App. A.2 (per-device batch 2, gradient accumulation 4)
LR = 5e-4                          # main.py:52
WEIGHT_DECAY = 0.0                 # runner.py:224 / main.py:53
BETAS, EPS = (0.9, 0.999), 1e-8    # HF TrainingArguments defaults for adamw_torch (runner.py:234)
WARMUP_RATIO = 0.1                 # runner.py:223
MAX_GRAD_NORM = 1.0                # HF TrainingArguments default
SCALER_INIT, SCALER_GROWTH, SCALER_BACKOFF, SCALER_INTERVAL = 65536.0, 2.0, 0.5, 2000   # torch GradScaler defaults (fp16=True)
SEED = 0                           # main.py:24 (adapter initialisation)
C4_FILE = "llama-7b_packed_windows.npy"   # c4_data/prepare_c4.py: C4-train shards 0-1, bos + document + eos, 2048-token windows, shuffled
TEST_STEPS = 3                     # CPU / smoke test model only: 3 steps over the 8 calibration windows

DEVIATIONS = """
1. Training data: the official run trains on 8,000 single C4-train documents (1000 steps x 8), each padded or truncated to 4096
   tokens, loss on the document's tokens only (pad = eos -> label -100), Trainer shuffle seed 42 over shard 00000. Here: the first
   8,000 windows of c4_data/llama-7b_packed_windows.npy (WCT_C4_DIR; C4-train shards 0-1, documents concatenated as bos + text +
   eos and cut into 2048-token windows, already shuffled with seed 0; PORTING.md rule 3, instead of repeating the 128 calibration
   windows 62 times). Labels of eos and bos tokens are set to -100, so the loss covers in-document tokens only, as in the official
   collator; unlike the official run a window holds several documents that attend to each other, and a step sees ~16k real tokens
   instead of ~8 x (document length, a few hundred tokens): the same number of steps and sequences, roughly 4x the tokens.
2. Model: the harness's LLaMA-1-7B (fp16, sdpa attention, seqlen 2048) instead of LLaMA-2-7B (flash_attention_2, seqlen 4096).
3. Learning rate 5e-4 = main.py default = the largest value of the paper's grid. The paper tunes it per model and LoRA variant
   on 100 C4-validation sequences, which rule 3 forbids, and does not print the chosen value for LLaMA-2-7B.
4. Parameter subset = the code's defaults (MaskLoRA on the 7 decoder linears, LoRA on lm_head, RMSNorm weights, biases: none in
   LLaMA). The paper's text says "all linear layers except the embedding ... and further also retrain biases and LN-parameters";
   its "% trainable" column (0.590 % for LLaMA-2-7B) equals the decoder MaskLoRA parameters alone (39,976,960 / (6,738,415,616 +
   39,976,960)), i.e. it does not count the norm weights (+0.004 %) or a head adapter (+0.009 %). Which of the three the headline
   run used cannot be settled from paper + code; the code's defaults decide.
5. The RMSNorm weights are cast back to fp16 after retraining (the official model keeps them fp32 and is evaluated so); the
   harness evaluates a uniform fp16 model. The LoRA products are computed under fp16 autocast exactly as the official forward
   (B A in fp16, added to the fp16 W); the merge computes B A in fp32 and adds it to the fp16 weight (customLayers.py:147-160).
6. HF Trainer internals (loss / 4 per micro-batch, GradScaler, clip after unscale, scheduler not stepped on a skipped step) are
   written out by hand; the adapters' random init uses a torch.Generator seeded 0 (official: the global RNG seeded 0, different
   draw order). The official TorchScript fused mask function is plain torch here. Numerical differences only.
7. On the CPU test (fp32, no CUDA) autocast is off, 3 steps of 8 windows over the 8 calibration windows; the loss-scale
   bookkeeping runs unchanged. Gradient checkpointing (non-reentrant) is used on every device.
"""


@torch.no_grad()
def magnitude_prune(lin, sparsity, prune_n, prune_m):
    """prune_methods.py:76-78, 94-106 and utilities.py:26-34: per-matrix |W| threshold (unstructured) or n of every m (N:M)."""
    W = lin.weight.data
    metric = W.abs()
    if prune_n:
        mask = torch.zeros_like(metric, dtype=torch.bool)
        for ii in range(0, metric.shape[1], prune_m):
            tmp = metric[:, ii:ii + prune_m].float()
            mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
    else:
        thresh = torch.sort(metric.flatten())[0][int(W.numel() * sparsity)]
        mask = metric <= thresh
    W.masked_fill_(mask, 0)


class Adapter:
    """One LoRA pair in fp32: A (r x in) ~ U(-1/sqrt(in), 1/sqrt(in)) (= kaiming_uniform a=sqrt 5, peft default), B (out x r) = 0.
    masked=True: MaskLoRALayer (customLayers.py:136-160); masked=False: classical peft LoRA (the unpruned lm_head)."""

    def __init__(self, lin, gen, masked):
        out_f, in_f = lin.weight.shape
        dev = lin.weight.device
        self.A = ((torch.rand(LORA_R, in_f, generator=gen) * 2 - 1) / math.sqrt(in_f)).to(dev).requires_grad_(True)
        self.B = torch.zeros(out_f, LORA_R, device=dev, requires_grad=True)
        self.lin, self.masked, self.scaling = lin, masked, LORA_ALPHA / LORA_R

    def forward(self, x):
        W = self.lin.weight
        if self.masked:                                   # (W + scaling * M o (B A)) x, M = (W != 0) inferred every forward
            delta = (self.B @ self.A).masked_fill(W == 0, 0)
            return F.linear(x, W + self.scaling * delta, self.lin.bias)
        return F.linear(x, W, self.lin.bias) + self.scaling * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge(self):
        W = self.lin.weight
        delta = self.B @ self.A
        if self.masked:
            delta.mul_((W != 0).to(delta.dtype))
        W.add_(delta.mul_(self.scaling).to(W.dtype))


def _c4_data(windows, T):
    """[N, seqlen] token ids: the C4-train windows of C4_FILE (memory-mapped) or, on the test model, the calibration windows."""
    if T["fake"]:
        return torch.cat([w.reshape(1, -1) for w in windows])
    return np.load(os.path.join(os.environ["WCT_C4_DIR"], C4_FILE), mmap_mode="r")


def _batch(data, start, n, device):
    idx = [(start + j) % len(data) for j in range(n)]
    x = data[idx]
    x = torch.as_tensor(np.asarray(x, dtype=np.int64)) if isinstance(x, np.ndarray) else x.long()
    return x.to(device)


def prune_model(model, windows, T):
    core, log = T["core"], T["log"]
    device = T["device"] if isinstance(T["device"], torch.device) else torch.device(T["device"])
    cuda = device.type == "cuda"
    sparsity, pn, pm = T["sparsity"], T["prune_n"], T["prune_m"]
    t0 = time.perf_counter()
    dtype0 = model.dtype

    # ---- 1. one-shot magnitude pruning of every decoder linear (per-matrix threshold)
    decoder = [lin for layer in model.model.layers for lin in core.find_linears(layer).values()]
    for lin in decoder:
        magnitude_prune(lin, sparsity, pn, pm)
    prune_s = time.perf_counter() - t0
    log(f"perp: magnitude pruning of {len(decoder)} linears done ({prune_s:.0f}s)")

    # ---- 2. selective PEFT: adapters + norm weights (+ biases) trainable in fp32, everything else frozen fp16
    data = _c4_data(windows, T)
    steps = TEST_STEPS if T["fake"] else STEPS
    special = {t for t in (model.config.bos_token_id, model.config.eos_token_id) if isinstance(t, int)}
    orig_rg = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in orig_rg:
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(SEED)
    adapters = [Adapter(lin, gen, masked=True) for lin in decoder]
    if TRAIN_LM_HEAD:
        adapters.append(Adapter(model.get_output_embeddings(), gen, masked=False))
    for a in adapters:
        a.lin.forward = a.forward
    selective = {}
    for mod in model.modules():
        if TRAIN_BIASES and isinstance(getattr(mod, "bias", None), torch.nn.Parameter):
            selective[id(mod.bias)] = mod.bias
        if TRAIN_LN and (isinstance(mod, torch.nn.LayerNorm) or type(mod).__name__.endswith("RMSNorm")):
            for p in mod.parameters():
                selective[id(p)] = p
    selective = list(selective.values())
    for p in selective:
        p.data = p.data.float()                           # runner.py:173-176
        p.requires_grad_(True)
    params = [t for a in adapters for t in (a.A, a.B)] + selective
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters()) + sum(a.A.numel() + a.B.numel() for a in adapters)
    log(f"perp: {n_train} trainable parameters = {100 * n_train / n_total:.3f} % (peft accounting), {steps} steps x "
        f"{ACCUM} x {MICRO_BATCH} windows, lr {LR}")

    # ---- 3. retraining: AdamW, linear schedule with 10 % warmup, fp16 autocast + loss scaling, gradient checkpointing
    opt = torch.optim.AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    sched = transformers.get_linear_schedule_with_warmup(opt, math.ceil(WARMUP_RATIO * steps), steps)
    autocast = torch.autocast("cuda", dtype=torch.float16) if cuda else contextlib.nullcontext()
    use_cache = model.config.use_cache
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    scale, good, skipped, losses, pos = SCALER_INIT, 0, 0, [], 0
    t1 = time.perf_counter()
    try:
        with torch.enable_grad():                         # the harness calls prune_model under torch.no_grad()
            for k in range(steps):
                tot = 0.0
                for _ in range(ACCUM):
                    ids = _batch(data, pos, MICRO_BATCH, device)
                    pos += MICRO_BATCH
                    labels = ids.clone()
                    for t in special:
                        labels[ids == t] = -100
                    with autocast:
                        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
                    (loss.float() * (scale / ACCUM)).backward()      # scaler.scale(loss / accumulation_steps).backward()
                    tot += loss.item() / ACCUM
                for p in params:                                     # scaler.unscale_
                    if p.grad is not None:
                        p.grad.div_(scale)
                norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                if torch.isfinite(norm):                             # scaler.step + scheduler
                    opt.step()
                    sched.step()
                    good += 1
                    if good >= SCALER_INTERVAL:
                        scale, good = scale * SCALER_GROWTH, 0
                else:                                                # inf/nan: step skipped, scale backed off
                    scale, good, skipped = scale * SCALER_BACKOFF, 0, skipped + 1
                opt.zero_grad(set_to_none=True)
                losses.append(tot)
                if k % 50 == 0 or k == steps - 1:
                    log(f"perp step {k + 1}/{steps}: loss {tot:.4f}, grad norm {float(norm):.3g}, lr {sched.get_last_lr()[0]:.2e}, "
                        f"scale {scale:.0f}, skipped {skipped}, {time.perf_counter() - t1:.0f}s")
                if T["progress"]:
                    T["progress"](k + 1, steps)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = use_cache
        for a in adapters:
            a.lin.__dict__.pop("forward", None)            # back to nn.Linear.forward

    # ---- 4. merge: W <- W + scaling * M o (B A) (mask preserved), lm_head W <- W + scaling * B A; norms back to fp16
    with torch.no_grad():
        for a in adapters:
            a.merge()
        for p in selective:
            p.data = p.data.to(dtype0)
    for p, rg in orig_rg:
        p.requires_grad_(rg)
        p.grad = None
    del opt, sched, adapters
    if cuda:
        torch.cuda.empty_cache()
    last = losses[-min(20, len(losses)):]
    return {"perp_prune_s": prune_s, "perp_train_s": time.perf_counter() - t1, "perp_steps": steps,
            "perp_windows": steps * ACCUM * MICRO_BATCH, "perp_tokens": steps * ACCUM * MICRO_BATCH * int(data.shape[1]),
            "perp_loss_first": losses[0], "perp_loss_last20": sum(last) / len(last), "perp_skipped_steps": skipped,
            "perp_final_scale": scale, "perp_trainable_params": n_train, "perp_trainable_pct": 100 * n_train / n_total}
