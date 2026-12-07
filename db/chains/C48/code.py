"""MRP w. Wanda: iteratively prune the block with the highest redundancy (lowest outlier ratio) until the target sparsity is reached.

Paper : Gao et al., "Maximum Redundancy Pruning: A Principle-Driven Layerwise Sparsity Allocation for LLMs", arXiv 2503.18377
        (Eq. 1 redundancy level, Algorithm 1, Appendix "Hyperparameters").
Code  : github.com/Gaochang-bjtu/MRP @ 146b496db75e, main.py (454-503) -> wanda.py prune_wanda_outlier_srp (210-501, Wanda) and
        prune_mag_outlier_srp (504-713, the same loop for magnitude), --is_block (one sparsity per decoder block).

Exact rule (block-wise, Hyper_m = M = 5):
  it 0 : pass through the DENSE model; A = |W| sqrt(scaler_row) of all linears of block l; fixed threshold th_l = M * mean(A)
         (check_outlier_mean 145-160; th is reused in every later iteration, 294-306). Then sequential Wanda with the uniform
         ratio r on all blocks.
  it k : pass through the CURRENT sparse model; outlier ratio o_l = 100 * #{A > th_l} / (numel * (1 - R_l)), R_l = the block's actual
         zero fraction (main.py check_sparsity); block = argmin o_l among blocks with R_l < max_prune_ratio (334-337);
         R_block += max(s_0 * alpha^k, s_min) (get_prune_ratio 13-15); Wanda on that block, |W| sqrt(scaler_row) of the sparse
         model (zeros score 0, so the mask only grows). Stop when the global sparsity reaches the target.

Released code versus paper: prune_wanda_outlier_srp is left in a debugging state (returns right after the measurement when it != 0,
main.py:472 breaks at it == 2), so as released (--prune_method wanda_owl_srp) it is uniform Wanda. The method name in README.md/llama.sh,
prune_wanda_outlier_srp, matches no branch of main.py (that command prunes nothing).
The magnitude and SparseGPT functions of wanda.py contain the full Algorithm 1; this port is that loop with the Wanda metric of
prune_wanda_outlier_srp (= paper Algorithm 1 "MRP w. Wanda").
Defaults: M = 5 (README.md, llama.sh, paper Eq. 1; main.py's argparse default is 3); max_prune_ratio 0.75 (main.py:325-328);
s_0 = 0.20, s_min = 0.05, alpha = 0.95 (paper hyperparameter table, LLaMA-2-7B; there is no LLaMA-1-7B row); r = target - 0.20 (ours).
The table gives r = 0.50 and names no target sparsity. 0.50 cannot be the value at 20-50 %: at 50 % iteration 0 already reaches the target (4096 * 0.5 and
11008 * 0.5 are integers), so the result would be uniform 6.92 and not the reported 6.81. We infer that it belongs to the paper's 70 %
headline setting; no 50 % value is published (see DEVIATIONS 1). main.py's argparse defaults are unusable here: r = 0.7 is above the
target, and s_0 = s_min = 0 make no progress (320-336).
Paper: LLaMA-2-7B 50 % Wanda 6.81 (uniform 6.92); LLaMA-1-7B only at 65 % (12.22) and 70 % (23.22).
"""
import torch

NAME = "mrp_wanda"
NEEDS = ("sqnorm",)
M, MAX_RATIO, S0, S_MIN, DECAY, R_GAP = 5.0, 0.75, 0.20, 0.05, 0.95, 0.20
VRAM = "30G"
TIMEOUT = "8h"

DEVIATIONS = """
1. Initial uniform ratio r = target - 0.20 = 0.30 (the offset of the LLaMA-2-7B row, r = 0.50, if that row is for the 70 % target, which the
   table does not say): OUR choice; the paper does not give r for 50 %. Blocks that are never picked stay at r, so the result depends on it.
   The block cap R_l < 0.75 is the main.py default (Algorithm 1 has no cap); it leaves 0.45 above r here against 0.25 at 70 % with r = 0.50,
   so it constrains the allocation less. The other hyperparameters are the LLaMA-2-7B row (no LLaMA-1-7B row).
2. The released Wanda function does not iterate (see above); the loop is taken from the magnitude/SparseGPT versions and Algorithm 1.
   R_l is reset to the block's actual zero fraction after each iteration, as in main.py's Wanda branch (464); the other two branches do not.
   Where Algorithm 1 / Eq. 1 and the code differ, the port follows the code: the first iterative step is s_0 * alpha = 0.19 (Algorithm 1:
   s_0 = 0.20, decayed afterwards); the threshold M * mean(A) is frozen on the dense model (Eq. 1: mean of the current model's A); the
   outlier count is divided by the number of remaining weights (Eq. 1: C_in * C_out).
3. The last step is shortened so that the global sparsity lands on the target (the official loop overshoots by up to one step); the
   loop also stops when less than 0.02 % of the weights are missing or no block can take one more column per row.
4. Pruning the selected block reuses the activation statistics of the measuring pass (the official SparseGPT function re-runs the model up to
   that block; the block-wise Wanda path breaks before pruning when it != 0). The statistics are the same numbers: re-pruning the earlier
   blocks at their R adds no zeros for Wanda, since int(cols * R) does not exceed the zeros each row already has.
5. Calibration activations live next to the weights (2 x 2.1 GB) because the method makes about 100 passes; metric sums on the GPU in
   fp64 instead of torch.mean on the CPU.
"""


def _metric(lin, sq):
    return lin.weight.data.abs() * torch.sqrt(sq.reshape(1, -1))


def _prune_row(lin, sq, ratio):
    W = lin.weight.data
    idx = torch.sort(_metric(lin, sq), dim=-1, stable=True)[1][:, :int(W.shape[1] * ratio)]
    W.scatter_(1, idx, 0.0)


@torch.no_grad()
def _run_with_stats(core, layer, inps, outs, kw):
    lins = core.find_linears(layer)
    col = {n: core.Stats(m, NEEDS) for n, m in lins.items()}
    hs = [m.register_forward_hook((lambda n: lambda _, i, o: col[n].add(i[0].data, o.data))(n)) for n, m in lins.items()]
    core.run_layer(layer, inps, outs, kw)
    for h in hs:
        h.remove()
    return lins, {n: c.finish()["sqnorm"] for n, c in col.items()}


@torch.no_grad()
def prune_model(model, windows, T):
    core, target, log = T["core"], T["sparsity"], T["log"]
    layers = model.model.layers
    L = len(layers)
    numel = [sum(m.weight.numel() for m in core.find_linears(l).values()) for l in layers]
    total = sum(numel)
    actual = lambda i: sum((m.weight.data == 0).sum().item() for m in core.find_linears(layers[i]).values()) / numel[i]
    th = [None] * L

    def measure(ratios):
        """One pass through the current model: outlier ratio of every block (and the fixed thresholds on the first call)."""
        inps, kw = core.capture_inputs(model, windows, T["device"], "gpu")
        outs = core._like(inps)
        o, sq = [], []
        for i, layer in enumerate(layers):
            lins, st = _run_with_stats(core, layer, inps, outs, kw)
            sq.append(st)
            if th[i] is None:
                th[i] = M * sum(_metric(m, st[n]).sum(dtype=torch.float64).item() for n, m in lins.items()) / numel[i]
            cnt = sum((_metric(m, st[n]) > th[i]).sum().item() for n, m in lins.items())
            o.append(100.0 * cnt / (numel[i] * (1 - ratios[i])))
            inps, outs = outs, inps
        return o, sq

    ratios = [0.0] * L
    dense_o, _ = measure(ratios)                     # iteration 0: thresholds on the dense model
    r0 = max(target - R_GAP, 0.0)
    T["seq_loop"](model, windows, lambda i, layer, D: [_prune_row(m, D["stats"][n]["sqnorm"], r0) for n, m in D["linears"].items()],
                  needs=NEEDS)
    ratios = [actual(i) for i in range(L)]
    it, history = 0, []
    while True:
        missing = target - sum(r * n for r, n in zip(ratios, numel)) / total
        if missing <= 2e-4:
            break
        it += 1
        o, sq = measure(ratios)
        cand = [i for i in range(L) if ratios[i] < MAX_RATIO]
        if not cand:
            break
        idx = min(cand, key=lambda i: o[i])
        step = min(max(S0 * DECAY ** it, S_MIN), missing * total / numel[idx] + 1e-6)
        for n, lin in core.find_linears(layers[idx]).items():
            _prune_row(lin, sq[idx][n], min(ratios[idx] + step, 1.0))
        new = actual(idx)
        if new <= ratios[idx]:                       # step smaller than one column per row: nothing left to add
            break
        ratios[idx] = new
        history.append(idx)
        log(f"MRP it {it}: block {idx} -> {new:.4f} (outlier ratio {o[idx]:.3f} %), missing {missing:.4f}")
    return {"iterations": it, "layer_sparsity": ratios, "dense_outlier_ratio": dense_o, "picked_blocks": history}
