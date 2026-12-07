"""UniPruning: mirror-descent saliency Gamma anchored to a stochastic-RIA local metric while the weights train; mask = top |Gamma|.

Paper : Ding, Qu, Geng, Shao, Fu, "UniPruning: Unifying Local Metric and Global Feedback for Scalable Sparse LLMs",
        arXiv 2510.03291 (arXiv only, 2025). Algorithm 1 / Eqs. update-w, update-v, update-gamma; export: W_0 (.) M(|Gamma*|).
Code  : github.com/RainbowQTT/UniPruning @ 68f1a35bbf15 (papers/UniPruning/code; file:line below are relative to it).
        bash final_unstructured.sh (METHODS.md): searching/main.py (SFTTrainerWithSPP + spp_inner_training_loop + AdamWSPP), then
        searching/extract_mask_mixed.py --mode unstructured --use_gamma True (mask on the ORIGINAL checkpoint), then ppl.py.

Exact official rule (the code decides where it differs from the paper; see "Paper vs code" below). One epoch of N = 128 steps, batch
1, over 128 calibration texts (one text per step); all parameters require grad, model in bf16, HF Trainer, no AMP:
  step k = 0..N-1 (inner_loop_without_grad_decay.py:781-860):
    (a) loss = causal-LM loss of the text; loss.backward()        -- the gradients are NEVER zeroed between steps (model.zero_grad()
        only once before the loop, :700; the per-step call is commented out, :861), so p.grad is the running sum of all gradients
    (b) stochRIA statistics (:343-441): an eval-mode forward of the SAME batch with pre-hooks on every q/k/v/o/gate/up/down weight:
        x2_j = mean over the tokens of x_j^2;  tau = max(1, int(0.2 * min(rows, cols)));  for each row a random subset of tau columns,
        for each column a random subset of tau rows (torch.rand + topk);  ri = |W| / colsubsum + |W| / rowsubsum (sums over the
        subsets, clamp 1e-12);  S = ri * x2^0.35 (:429);  S = S / mean|S| (:431-434). W is the CURRENT (trained) weight.
    (c) clip_grad_norm_(all parameters, 1.0) in place on the accumulated gradients (Trainer max_grad_norm default; :815-838)
    (d) AdamWSPP.step (adamw_spp_prune.py:433-585), per weight of a decoder linear ("attn"/"mlp" groups, TrainerSFT_SPP.py:43-84):
        AdamW on the weight itself: lr 1e-4 (final_unstructured.sh), betas (0.9, 0.999) (:16), eps 1e-10, weight_decay 0
        (TrainerSFT_SPP.py:65-66, 73-74), bias-corrected, states zeros_like(p) i.e. bf16 (:144-145); linear schedule with
        warmup_ratio 0.1 -> ceil(0.1 N) = 13 warm-up steps then linear decay to 0 (main.py:103-124 SFTConfig defaults; the first
        optimizer step has lr 0)
        then the saliency dynamics with kappa = 0.01 (:502, overriding the group value 1):
            z     <- z + kappa * (S - gamma)                                                    (:505)
            q     <- the lambda = 0.001 quantile of |z| (final_unstructured.sh lambda_param; on a random sample of 100,000 entries
                     when numel > 1e6, :516-525)
            gamma <- sign(z) * max(|z| - q, 0)                                                 (:527, :572)
        lambda2 = 0.0 -> no 2:4 prox step on the weights (replace_weight, :850-852, only for the 2:4 scripts)
    gamma_buffer.pt is written at step N BEFORE that step's gamma update (:559-571 then :572), so the exported saliency is gamma
    after N-1 updates; weights, z and the step-N metric are discarded.
  export (extract_mask_mixed.py:153-165, 323-371, main 409-445): reload the ORIGINAL checkpoint; for every decoder linear keep the
    round(numel * (1 - ratio)) entries of largest |gamma| of THAT matrix (per-matrix comparison group, "by_layer"), zero the rest.
    ratio = 0.6 in the script / paper; 0.5 here (the benchmark's budget), i.e. 50 % of every decoder linear.

Paper vs code (code decides): the paper's g_align = rho grad_W ||Gamma - S(W)||^2 (Alg. 1, Eq. update-w) does not exist in the
code (S is computed under no_grad); the paper's "without weight updates" / plain gradient step is an AdamW fine-tune of all
decoder linears in the code (the trained weights are discarded, only gamma is kept); the paper's Prox of lambda L1 is a soft
threshold at the lambda-QUANTILE of |z|; the paper's alpha_n rho is the constant kappa = 0.01; the paper's global sort of
|Gamma| is a per-matrix top-k in the code; the paper's "batch 1 of 4096 tokens" is one C4 text truncated at 4096 tokens.

Hyper-parameters (all official, see above): STEPS 128, LR 1e-4, BETAS (0.9, 0.999), EPS 1e-10, WD 0, CLIP 1.0, WARMUP 0.1, KAPPA 0.01,
LAMBDA 0.001 (quantile), STOCH_BETA 0.2, ACT_POW 0.35, QUANTILE_SAMPLE 100000 above QUANTILE_MIN 1e6 entries, seed 42.

DEVIATIONS (each with its reason):
  1. Data: official = the first 128 texts of a 5 % split (seed 42) of a local C4 json, each truncated at ctx_len 4096 (most C4 texts
     are far shorter), one text per step; here the harness's 128 C4-train windows of 2048 tokens (seed 0), window k at step k
     (LLaMA-7B's context is 2048 anyway). Same number of steps and epochs.
  2. dtype: the official run is pure bf16 (weights, grads, Adam states, z, gamma, metric). The harness holds fp16 weights: the
     parameters are cast to bf16 for the search (as the official run; fp16 would underflow the gradients and eps 1e-10) and the
     ORIGINAL fp16 weights are restored before the mask is applied (= the official reload of the checkpoint). Adam states are
     stored in bf16 as officially, but every update is computed in fp32; z and gamma are fp32 in pinned host memory (26 + 26 GB; the
     official 8-GPU device_map=auto run keeps them on the GPUs, which does not fit one 80 GB card next to weights, gradients and
     Adam states); x2 and S are fp32 (official bf16).
  3. Random numbers: the stochRIA subsets and the quantile sample come from one torch.Generator seeded 42 on the model's device
     (official: the global RNG seeded 42 with a different consumption order) -> different random subsets, same distribution.
  4. Logging-only parts are skipped: first_step_mat / first_step.pt, param_map.csv, gamma_buffer.pt files, debug prints. The gamma
     update of the last step is skipped instead of saving gamma before it (identical result, item "gamma_buffer.pt" above).
  5. Grad clipping: torch.nn.utils.clip_grad_norm_ on all parameters (= accelerate's clip_grad_norm_), gradients never zeroed, as
     officially; the HF Trainer / trl / accelerate machinery is replaced by this plain loop (gradient checkpointing added: it
     changes no number).
  6. N:M is refused: the official 2:4 run (train_24_final.sh) adds lambda2 = 0.001 prox steps on the weights (prox_op.py) that are
     not ported; the paper reports no LLaMA-7B number at all (LLaMA2-13B / Qwen2.5 / LLaMA-3.2 / DeepSeek at 60 %).
Self-contained: imports math, time, torch. Loaded via ext_bench.prune_with (prune_model hook) by bench.py.
"""
import math
import time

import torch

NAME = "unipruning"
KIND = "sparse"
PATTERN = "unstructured"
VRAM = "70G"            # bf16 weights 13.5 + accumulated grads 13.5 + bf16 Adam states 27 + checkpointed activations ~5 -> ~60 GB
TIMEOUT = "4h"          # estimate: 128 steps x (fwd/bwd ~2 s + 224 per-linear updates with 104 GB/step of host<->GPU copies ~6 s) ~ 20 min
NEEDS = ()

STEPS, LR, BETA1, BETA2, EPS, WEIGHT_DECAY, CLIP, WARMUP = 128, 1e-4, 0.9, 0.999, 1e-10, 0.0, 1.0, 0.1
KAPPA, LAMBDA, STOCH_BETA, ACT_POW = 0.01, 0.001, 0.2, 0.35
QUANTILE_SAMPLE, QUANTILE_MIN, SEED = 100000, 1000000, 42


def stoch_ria(W32, x2, gen):
    """inner_loop_without_grad_decay.py:405-434: stochastic RIA times x2^0.35, normalised by its mean. W32 fp32 (rows x cols)."""
    abs_W = W32.abs()
    out_dim, in_dim = abs_W.shape
    tau = max(1, int(STOCH_BETA * min(out_dim, in_dim)))
    dev = W32.device
    row_mask = torch.zeros_like(abs_W, dtype=torch.bool)
    row_mask.scatter_(1, torch.rand(out_dim, in_dim, device=dev, generator=gen).topk(tau, dim=1).indices, True)
    row_subsum = (abs_W * row_mask).sum(dim=1, keepdim=True).clamp_min(1e-12)
    col_mask = torch.zeros_like(abs_W, dtype=torch.bool)
    col_mask.scatter_(0, torch.rand(out_dim, in_dim, device=dev, generator=gen).topk(tau, dim=0).indices, True)
    col_subsum = (abs_W * col_mask).sum(dim=0, keepdim=True).clamp_min(1e-12)
    S = (abs_W / col_subsum + abs_W / row_subsum) * x2.reshape(1, -1) ** ACT_POW
    denom = S.abs().mean()
    if torch.isfinite(denom) and denom > 0:
        S = S / denom
    return S


def soft_threshold_quantile(z, gen):
    """adamw_spp_prune.py:512-527: soft threshold of z at the LAMBDA-quantile of |z| (random 100k sample above 1e6 entries)."""
    z_flat = z.abs().flatten()
    if z_flat.numel() > QUANTILE_MIN:
        idx = torch.randperm(z_flat.numel(), device=z.device, generator=gen)[:min(QUANTILE_SAMPLE, z_flat.numel())]
        q = torch.quantile(z_flat[idx], LAMBDA)
    else:
        q = torch.quantile(z_flat, LAMBDA)
    return torch.sign(z) * torch.clamp(z.abs() - q, min=0.0)


def _host(shape, pin):
    """fp32 host buffer for z / gamma (pinned when a GPU is used; plain host memory if pinning that much fails)."""
    if pin:
        try:
            return torch.zeros(shape, dtype=torch.float32, pin_memory=True)
        except RuntimeError:
            pass
    return torch.zeros(shape, dtype=torch.float32)


def prune_model(model, windows, T):
    if T["prune_n"]:
        raise ValueError("UniPruning N:M is not ported (the official 2:4 run adds lambda2 prox steps on the weights)")
    core, log, t_start = T["core"], T["log"], time.time()
    dev = torch.device(T["device"])
    cuda = dev.type == "cuda"
    steps = min(STEPS, len(windows))
    warm = math.ceil(steps * WARMUP)                            # TrainingArguments.get_warmup_steps
    lins = [(f"{i}.{n}", lin) for i, layer in enumerate(model.model.layers) for n, lin in core.find_linears(layer).items()]
    params = list(model.parameters())
    orig = [(p, p.data.detach().cpu().clone(), p.requires_grad) for p in params]       # the checkpoint the masks go onto
    train_dtype = torch.bfloat16 if cuda else model.dtype
    gen = torch.Generator(device=dev).manual_seed(SEED)
    state = {}
    for name, lin in lins:
        shape, d = lin.weight.shape, lin.weight.device
        state[name] = {"z": _host(shape, cuda), "gamma": _host(shape, cuda),
                       "m": torch.zeros(shape, dtype=train_dtype, device=d), "v": torch.zeros(shape, dtype=train_dtype, device=d)}
    x2, collect = {}, {"on": False}

    def pre_hook(name):
        def f(_, args):
            if collect["on"]:
                x = args[0].detach()
                x2[name] = x.reshape(-1, x.shape[-1]).float().pow(2).mean(dim=0)
        return f

    hooks = [lin.register_forward_pre_hook(pre_hook(name)) for name, lin in lins]
    losses = []
    try:
        for p, _, _ in orig:
            p.data = p.data.to(train_dtype)                       # parameters only; rotary buffers stay as they are
            p.requires_grad_(True)
            p.grad = None
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for k in range(steps):
            lr = LR * (k / max(1, warm) if k < warm else max(0.0, (steps - k) / max(1, steps - warm)))
            x = windows[k].to(dev)
            model.train()                                         # (a) task loss; gradients accumulate across steps
            with torch.enable_grad():
                loss = model(x, labels=x, use_cache=False).loss
                loss.backward()
            if not torch.isfinite(loss):
                raise RuntimeError(f"UniPruning: non-finite loss at step {k}")
            model.eval()                                          # (b) stochRIA input statistics on the same batch
            collect["on"] = True
            with torch.no_grad():
                model(x, use_cache=False)
            collect["on"] = False
            torch.nn.utils.clip_grad_norm_(params, CLIP)         # (c) in place on the accumulated gradients
            last = k == steps - 1                                 # gamma is exported before the last step's update
            t, bc1, bc2_sqrt = k + 1, 1 - BETA1 ** (k + 1), math.sqrt(1 - BETA2 ** (k + 1))
            with torch.no_grad():
                for name, lin in lins:                            # (d) AdamWSPP.step
                    p, st = lin.weight, state[name]
                    W32 = p.data.float()
                    S = None if last else stoch_ria(W32, x2[name].to(p.device), gen)
                    g = p.grad.float()
                    m32 = st["m"].float().mul_(BETA1).add_(g, alpha=1 - BETA1)
                    v32 = st["v"].float().mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
                    st["m"].copy_(m32)
                    st["v"].copy_(v32)
                    if WEIGHT_DECAY:
                        W32.mul_(1 - lr * WEIGHT_DECAY)
                    W32.addcdiv_(m32, v32.sqrt_().div_(bc2_sqrt).add_(EPS), value=-lr / bc1)
                    p.data.copy_(W32)
                    del g, m32, v32, W32
                    if last:
                        continue
                    z = st["z"].to(p.device, non_blocking=True)
                    gamma = st["gamma"].to(p.device, non_blocking=True)
                    z.add_(KAPPA * (S - gamma))
                    gamma = soft_threshold_quantile(z, gen)
                    st["z"].copy_(z)
                    st["gamma"].copy_(gamma)
                    del z, gamma, S
            losses.append(loss.item())
            if k % 16 == 0 or last:
                log(f"UniPruning step {k} lr {lr:.2e} loss {losses[-1]:.4f} {time.time() - t_start:.0f}s")
            if T["progress"]:
                T["progress"](k + 1, steps)
    finally:
        for h in hooks:
            h.remove()
        model.gradient_checkpointing_disable()
        model.eval()
        for p, w, rg in orig:                                     # the ORIGINAL fp16 checkpoint, as extract_mask_mixed.py reloads it
            p.data = w.to(p.device)
            p.requires_grad_(rg)
            p.grad = None
        for st in state.values():
            st["m"] = st["v"] = None
        if cuda:
            torch.cuda.empty_cache()
    gamma_zero = gamma_total = 0
    with torch.no_grad():                                         # export: per matrix keep the round(numel (1-s)) largest |gamma|
        for name, lin in lins:
            W = lin.weight.data
            gamma = state[name]["gamma"].to(W.device).abs()
            gamma_zero += (gamma == 0).sum().item()
            gamma_total += gamma.numel()
            keep_k = int(round(gamma.numel() * (1.0 - T["sparsity"])))
            mask = torch.zeros(gamma.numel(), dtype=torch.bool, device=W.device)
            if keep_k > 0:
                mask[torch.topk(gamma.flatten(), k=keep_k, largest=True)[1]] = True
            W.mul_(mask.view_as(W).to(W.dtype))
            state[name]["z"] = state[name]["gamma"] = None
    return {"train_steps": steps, "train_loss_first": losses[0], "train_loss_last": losses[-1],
            "gamma_zero_fraction": gamma_zero / max(1, gamma_total), "search_s": time.time() - t_start}
