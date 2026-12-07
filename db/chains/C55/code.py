"""QK-Wanda: Wanda with query-key coupling; Q and K weights are scored by their single-deletion cost of the QK reconstruction
and share one pruning budget per block, the other five projections get row-wise Wanda ("full-block" hybrid).

Paper : Ilin, Richtarik, "QK-Wanda: Coupling Queries and Keys for Unstructured Pruning", arXiv 2610.01554 (arXiv only).
Code  : github.com/vectozavr/qk-wanda @ cb2c3c16039a -> papers/QK-Wanda/code (src/qk_wanda/: scoring.py, masks.py, pruning.py).

Exact rule (scoring.py QKWandaAccumulator, variant "unmasked" = the paper's main method and the package default, scoring.py:14):
  for every calibration sequence s (one attention context) of the current block, with x the input of q_proj/k_proj
  (tokens x d), q = x Wq^T, k = x Wk^T (fp32, biases included in the outputs; LLaMA has none):
      e_x[j] = sum_t x_tj^2,   e_q[h, c] = sum_t q_thc^2,   e_k[g, c] = sum_t k_tgc^2        (scoring.py 277-279)
  Interaction factors (scoring.py 420-446), averaged over the N sequences AFTER the within-sequence product:
      Gamma_Q[(h, c), j] = (1/N) sum_s e_k^s[g(h), c] * e_x^s[j]          g(h) = the key head of query head h (GQA)
      Gamma_K[(g, c), j] = (1/N) sum_s (sum_{h: g(h)=g} e_q^s[h, c]) * e_x^s[j]
  Scores (scoring.py 469-473): S_Q = Wq^2 * Gamma_Q / d_h,  S_K = Wk^2 * Gamma_K / d_h   (the paper's squared Frobenius
  deletion cost of Q^T K before RoPE, no causal mask, no centering; 1/d_h is a common factor).
  Shared budget (masks.py build_shared_qk_masks, 68-93): pool S_Q and S_K (Q first, row-major), prune the ceil(rho (n_Q + n_K))
  lowest with a stable argsort (ties: lower flat index first); separate per-block budgets, so Q and K sparsities differ.
  Full-block scope (pruning.py 204-227, 271-275, --scope block): v_proj, o_proj, gate_proj, up_proj, down_proj are pruned with
  row-wise Wanda |W_ij| * sqrt(mean_s sum_t x_tj^2) (WandaInputAccumulator, scoring.py 554-584), the ceil(rho d) lowest of
  each output row (build_pruning_mask, masks.py 54-59, rounding "ceil" = the CLI default, pruning.py:112; = floor at 50 %
  for even widths).
  Sequential procedure (pruning.py 198-305): block by block; statistics are collected with the block's weights intact on the
  inputs produced by the already pruned earlier blocks; both Q/K masks are chosen before either is applied; weights are
  zeroed in place (masked_fill_), no weight update; the pruned block is re-run to produce the next block's inputs.
  Statistics and scores in fp32 regardless of the weight dtype (docs/algorithm.md "Implementation conventions").
Hyper-parameters: none besides sparsity. Settings used here: variant "unmasked" (scoring.py:14 DEFAULT_QK_VARIANT),
budget "shared" (pruning.py:139, default for qk-wanda), rounding "ceil" (pruning.py:112), scope "block" (see DEVIATIONS 2).
Paper, Llama-2-7B, all seven projections at 50 % (Table tab:full_block): WikiText-2 6.84 / C4 9.05 (Wanda 6.89 / 9.06);
QK-only results do not apply to this benchmark. No LLaMA-1 numbers.

Harness mapping: prune_model() with T["seq_loop"]: forward hooks on q_proj/k_proj of every block feed the per-sequence
energies while seq_loop runs the still-dense block on the pruned-stream inputs (one calibration window = one sequence); the
harness Stats "sqnorm" = mean over windows of sum over tokens of x_j^2 = WandaInputAccumulator.input_energy / num_sequences,
so the Wanda scores of the other projections are the official ones. layer_fn builds the masks, zeroes the weights and
deactivates the block's hooks before seq_loop re-runs the pruned block.
"""
import math

import torch

NAME = "qk_wanda"
GROUP = "row"
NEEDS = ("sqnorm",)
VARIANT, BUDGET, SCOPE, ROUNDING = "unmasked", "shared", "block", "ceil"

DEVIATIONS = """
1. CALIBRATION CONTEXTS: official main protocol = 256 C4-train windows of 2048 tokens cut into 8192 independent sequences of 64
   tokens (seed 0; docs/reproduction.md; paper Sec. setup). Here the harness's 128 C4-train windows of 2048 tokens, each window
   one sequence (one attention context) in the within-sequence energy products. The paper's context-length study on Llama-2-7B
   (tab:calibration_context_llama2, same 524,288-token pool) gives 5.5326 (64 x 8192) vs 5.5361 (2048 x 256) WikiText-2 PPL
   at 50 % QK sparsity, i.e. a 0.0035 difference; with half the tokens the paper reports negligible changes beyond 256 windows.
   The segmentation is a data-protocol choice, not part of the scoring rule, so the harness protocol (shared with every other
   method of the benchmark, in particular the Wanda baseline this method modifies) is kept.
2. SCOPE: the official default (--scope qk) prunes only q_proj/k_proj (4-16 % of the parameters). The benchmark prunes every
   decoder linear at 50 %, which is the official --scope block ("Wanda + QK-Wanda" hybrid, paper Sec. full_block, Table
   tab:full_block): Q/K by shared-budget QK-Wanda, V/O/MLP by row-wise Wanda. Nothing else differs.
3. The CLI default calibration source is WikiText-2 train (cli.py:80, 128 x 64 tokens); the paper's experiments and the
   reproduction guide use C4 train. The harness windows are C4 train.
4. N:M patterns: the official prune_model never passes prune_n/prune_m (build_pruning_mask supports N:M, but the shared Q/K
   budget has no N:M path); this port raises for N:M like the official CLI, which has no such option.
5. Model LLaMA-1 7B (paper: Llama-2-7B and others), fp16 weights as in the paper; attention kernel of the harness (sdpa) instead
   of the --attn-implementation eager of the reproduction script: changes only the hidden-state rounding, not the rule.
6. TF32: the official CLI disables it (cli.py 203-204); torch's default for fp32 matmul is already IEEE, asserted here.
"""


def _ceil_count(n, s):
    return math.ceil(n * s) if ROUNDING == "ceil" else math.floor(n * s)


def _row_mask(score, s):
    """masks.py build_pruning_mask(granularity='row'): the ceil(cols * s) lowest of each row, stable argsort; True = prune."""
    rows, cols = score.shape
    mask = torch.zeros_like(score, dtype=torch.bool)
    count = _ceil_count(cols, s)
    if count:
        idx = torch.argsort(score, dim=1, stable=True)[:, :count]
        mask.scatter_(1, idx, True)
    return mask


def _shared_qk_masks(sq, sk, s):
    """masks.py build_shared_qk_masks: one pooled budget over Q then K (row-major), ceil(s * (n_Q + n_K)) lowest pruned."""
    pooled = torch.cat((sq.reshape(-1), sk.reshape(-1)))
    if not torch.isfinite(pooled).all() or (pooled < 0).any():
        raise ValueError("shared Q/K scores must be finite and nonnegative")
    mask = torch.zeros_like(pooled, dtype=torch.bool)
    count = _ceil_count(pooled.numel(), s)
    if count:
        mask[torch.argsort(pooled, stable=True)[:count]] = True
    b = sq.numel()
    return mask[:b].reshape_as(sq), mask[b:].reshape_as(sk)


class _QKAcc:
    """QKWandaAccumulator, variant 'unmasked', fed by the q_proj / k_proj forward hooks of one block (one sequence per call)."""

    def __init__(self, nq, nk, dh):
        if nq % nk:
            raise ValueError("QK-Wanda requires num_query_heads divisible by num_key_value_heads")
        self.nq, self.nk, self.dh, self.per = nq, nk, dh, nq // nk
        self.x = self.q = self.k = None
        self.ex, self.eq, self.ek = [], [], []
        self.active = True

    def _pair(self):
        if self.q is None or self.k is None:
            return
        x, q, k = self.x.float(), self.q.float(), self.k.float()          # [B, T, *], B = 1 per run_layer call
        if x.ndim == 2:
            x, q, k = x[None], q[None], k[None]
        self.ex.append(x.square().sum(dim=1))                               # scoring.py 277-279
        self.eq.append(q.square().sum(dim=1))
        self.ek.append(k.square().sum(dim=1))
        self.x = self.q = self.k = None

    def hook_q(self, _m, inp, out):
        if not self.active:
            return
        if self.q is not None:
            raise RuntimeError("q_proj ran twice before the paired k_proj hook")
        self.x, self.q = inp[0].detach(), out.detach()
        self._pair()

    def hook_k(self, _m, inp, out):
        if not self.active:
            return
        if self.k is not None:
            raise RuntimeError("k_proj ran twice before the paired q_proj hook")
        if self.x is None:
            self.x = inp[0].detach()
        elif self.x.shape != inp[0].shape:
            raise RuntimeError("q_proj and k_proj received differently shaped inputs")
        self.k = out.detach()
        self._pair()

    def scores(self, Wq, Wk):
        """scoring.py interaction_factors (420-446) + scores (450-473): fp32, including the common 1 / head_dim."""
        if self.x is not None or self.q is not None or self.k is not None:
            raise RuntimeError("unpaired q_proj/k_proj hooks remain")
        ex, eq, ek = torch.cat(self.ex), torch.cat(self.eq), torch.cat(self.ek)      # [N, d], [N, nq dh], [N, nk dh]
        n, d = ex.shape
        if n == 0:
            raise RuntimeError("no calibration sequences have been accumulated")
        gamma_q = ek.t() @ ex                                                          # [nk dh, d]
        grouped = eq.reshape(n, self.nk, self.per, self.dh).sum(dim=2)               # query heads sharing a key head
        gamma_k = grouped.reshape(n, self.nk * self.dh).t() @ ex
        gamma_q = gamma_q.reshape(self.nk, self.dh, d).repeat_interleave(self.per, dim=0).reshape(self.nq * self.dh, d) / n
        gamma_k = gamma_k / n
        sq = Wq.detach().float().square() * gamma_q
        sk = Wk.detach().float().square() * gamma_k
        return sq / self.dh, sk / self.dh


def prune_model(model, windows, T):
    if T.get("prune_n"):
        raise NotImplementedError("QK-Wanda's shared Q/K budget has no N:M path (official prune_model never uses prune_n)")
    if torch.cuda.is_available():
        assert not torch.backends.cuda.matmul.allow_tf32, "QK-Wanda runs its fp32 statistics without TF32 (cli.py 203-204)"
    s, log = T["sparsity"], T["log"]
    cfg = model.config
    nq = getattr(cfg, "num_attention_heads")
    nk = getattr(cfg, "num_key_value_heads", None) or nq
    layers = model.model.layers
    accs, hooks = {}, []
    for i, layer in enumerate(layers):
        q, k = layer.self_attn.q_proj, layer.self_attn.k_proj
        if q.out_features % nq or k.out_features % nk or q.out_features // nq != k.out_features // nk:
            raise ValueError("projection widths are incompatible with the head counts")
        accs[i] = _QKAcc(nq, nk, q.out_features // nq)
        hooks += [q.register_forward_hook(accs[i].hook_q), k.register_forward_hook(accs[i].hook_k)]
    report = {"blocks": []}

    @torch.no_grad()
    def layer_fn(i, layer, L):
        acc = accs[i]
        acc.active = False                                   # the pruned re-run of this block must not add statistics
        if len(acc.ex) != len(windows):
            raise RuntimeError(f"block {i}: Q/K hooks saw {len(acc.ex)} sequences, expected {len(windows)}")
        q, k = layer.self_attn.q_proj, layer.self_attn.k_proj
        sq, sk = acc.scores(q.weight, k.weight)
        masks = {}
        masks["self_attn.q_proj"], masks["self_attn.k_proj"] = _shared_qk_masks(sq, sk, s)
        del sq, sk
        for name, lin in L["linears"].items():                # the other five projections: row-wise Wanda
            if lin is q or lin is k:
                continue
            if SCOPE != "block":
                continue
            score = lin.weight.detach().float().abs() * torch.sqrt(L["stats"][name]["sqnorm"].float()).reshape(1, -1)
            masks[name] = _row_mask(score, s)
        rep = []
        for name, lin in L["linears"].items():
            m = masks[name]
            lin.weight.data.masked_fill_(m, 0)
            rep.append((name, int(m.sum()), m.numel()))
        acc.ex.clear(), acc.eq.clear(), acc.ek.clear()
        zq, zk = rep[[r[0] for r in rep].index("self_attn.q_proj")], rep[[r[0] for r in rep].index("self_attn.k_proj")]
        report["blocks"].append({"q_sparsity": zq[1] / zq[2], "k_sparsity": zk[1] / zk[2]})
        if i % 8 == 0 or i == len(layers) - 1:
            log(f"qk_wanda block {i}: Q {100 * zq[1] / zq[2]:.2f} % / K {100 * zk[1] / zk[2]:.2f} % removed (shared budget)")

    try:
        T["seq_loop"](model, windows, layer_fn, needs=("sqnorm",))
    finally:
        for h in hooks:
            h.remove()
    qs = [b["q_sparsity"] for b in report["blocks"]]
    ks = [b["k_sparsity"] for b in report["blocks"]]
    return {"variant": VARIANT, "budget": BUDGET, "scope": SCOPE, "mean_q_sparsity": sum(qs) / len(qs),
            "mean_k_sparsity": sum(ks) / len(ks)}
