"""The LLM Surgeon, unstructured (element-wise): K-FAC OBS costs, one global threshold, correlated weight updates, several shots.

Paper : van der Ouderaa, Nagel, van Baalen, Asano, Blankevoort, "The LLM Surgeon", arXiv 2312.17244, ICLR 2024.
Code  : github.com/Qualcomm-AI-research/llm-surgeon @ 726734425b68 (code_manifest.csv) -> papers/LLM-Surgeon/code.
Run   : scripts/unstructured/surgeon_{5,10,20,40}.sh, Llama-2-7B line: --sparsity 0.5 --curvature kfac --shots T --structures element
        --krank 1 --kpca_iter 10 --nsamples 128 --use_iad --max_correlate 2000 --addupdate --damp_g 0.1   (--damp_a default 0.01, surgeon.py parser;
        --kpca_iter has no effect: the use_iad branch breaks after one pass, curvature.py:626)

Rule, for shot t = 1..T with target sparsity t s / T (surgeon.py "linear" schedule):
    curvature of the CURRENT model (curvature.py KFAC, use_iad): A = 1/(N n) sum x x^T (linear inputs), G = 1/(N n) sum g g^T
        (g = gradient of the window's mean next-token cross-entropy w.r.t. the linear's output, true labels = empirical Fisher, fp32)
    Ginv = (G + 0.1 mean diag G I)^-1, Ainv = (A + 0.01 mean diag A I)^-1   (utils.inv, Cholesky in fp64)
    cost_ij = 0.5 W_ij^2 / (Ginv_ii Ainv_jj)                                 (pruner.local_costs, element, krank 1; paper eq. single-element cost)
    threshold = sorted(all costs of the model)[int(t s / T * numel)] (threshold.unstructured_threshold), prune cost <= threshold
        (weights already zero have cost 0 and stay in the pruned set)
    update per matrix: pruned weights in row-major order are cut into groups of whole rows with at most 2000 pruned weights (a longer row
        stays one group); for each group K in turn (pruner.weight_update, addupdate)
            e = W_K + E_K,   C = Ginv[r_K, r_K] * Ainv[c_K, c_K],   E <- E - Ginv M Ainv with M_K = C^-1 e                  (Eq. unstructured-update)
        W <- (W + E), pruned entries set to 0.
The shared dense-model cache (T["dense"] gout_cov, gram_in) matches the definition of G and A up to one common factor 1/n, but only for
    shot 1 (dense weights) and stored as fp32 diagonal + fp16 correlations; G and A are re-estimated here at every shot and the cache is not used.
"""
import torch

NAME = "llm_surgeon"
NEEDS = ()
VRAM = "68G"
TIMEOUT = "16h"
SHOTS = 5                                          # scripts/unstructured/surgeon_5.sh; paper T=5 for unstructured; see DEVIATIONS 1
MAX_CORRELATE, DAMP_G, DAMP_A = 2000, 0.1, 0.01    # scripts/unstructured/surgeon_*.sh; surgeon.py parser
CHUNK = 11                                         # decoder layers whose curvature is on the GPU at once (22 GB at LLaMA-7B)
BATCH_ELEMENTS = 250_000_000                       # size of one batch of Cholesky factors

DEVIATIONS = """
1. SHOTS = 5, the smallest official T (surgeon_5.sh; the others are 10, 20, 40, parser default 40). The paper's setup paragraph says T=5 for
   semi-structured and unstructured, and also "40 shots at alpha=0.5" (intermediate levels reported). Its unstructured Llama-2-7B run takes
   2 d 8 h 16 m on 4xH100 (T not stated there). The cost is dominated by the K x K solves of the late shots (about 1.4 M rows per shot at 50 %).
   The estimate here is 6-11 h on one H100, not measured: possibly above the 6 h of PORTING rule 6, accepted because fewer shots is no official setting.
2. Calibration: 128 C4-train windows of 2048 tokens instead of WikiText-2-train with seqlen 4096 (surgeon.py) / 2048 (paper).
3. damp_g = 0.1 from the scripts; the paper's appendix says 0.01 for unstructured.
4. Linear algebra, same result up to rounding: only the touched rows of M enter Ginv M Ainv; symmetric solves use Cholesky, batched over
   groups (official: LU per group, fp32 both); a single-row group with more pruned than kept weights is solved through the kept block
   (Ainv_QQ^-1 Ainv_QP = -A_QP A_PP^-1); the order of the groups and the use of earlier updates (addupdate) are unchanged.
5. The normalisation of G and A to equal Frobenius norm (IAD branch) is skipped: it cancels in every cost and update.
6. Global threshold by exact bisection on float bits (the official sort of 6.5 G costs needs > 75 GB); same value.
7. Backward pass by decoder layer with recomputation, 11 layers of curvature at a time, G / A in host memory (about 64 GB).
8. Model in fp32 during pruning as official (model.float()); the harness's fp16 only at the end. LLaMA has no biases.
9. Model: LLaMA-1 7B (the benchmark) instead of Llama-2-7B (scripts and paper).
10. If the fp32 Cholesky of C (or A_PP) fails it is repeated in fp64, then with a jitter of 1e-6 mean diag (official: LU, no jitter).
11. Dead rows / columns are found once per shot; Pruner.WGA finds them again after zeroing the first set. It differs only if removing a
    dead row or column empties another one.
"""


def _inv(M, perc):
    d = torch.arange(len(M), device=M.device)
    M = M.double()
    M[d, d] += perc * torch.mean(torch.diag(M))
    return torch.cholesky_inverse(torch.linalg.cholesky(M)).float()


# ----------------------------------------------------------------------------------------------------- curvature
def curvature(model, core, inps, windows, kw, dev, tick):
    """{(layer, name): G}, {(layer, rep): A}, {(layer, name): rep} in host memory (one A per distinct input tensor)."""
    layers, n, N = model.model.layers, inps.shape[1], len(windows)
    G, A, rep, losses = {}, {}, {}, 0.0
    for l0 in range(0, len(layers), CHUNK):
        l1 = min(l0 + CHUNK, len(layers))
        g_acc, a_acc = {}, {}
        for w in range(N):
            h, xs = inps[w:w + 1].to(dev), {}
            with torch.no_grad():
                for l, layer in enumerate(layers):
                    xs[l] = h
                    h = layer(h, **kw)
                    h = h[0] if isinstance(h, tuple) else h
            with torch.enable_grad():
                h = h.detach().requires_grad_(True)
                logits = model.lm_head(model.model.norm(h))
                L = torch.nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), windows[w][:, 1:].to(dev).reshape(-1))
            g, = torch.autograd.grad(L, h)
            losses += L.item() / N if l0 == 0 else 0.0
            del logits, L, h
            for l in range(len(layers) - 1, l0 - 1, -1):
                layer, got = layers[l], {}
                hs = []
                if l < l1:
                    def hook(name):
                        def f(_, a, o):
                            got[name] = (a[0], o)
                        return f
                    hs = [m.register_forward_hook(hook(k)) for k, m in core.find_linears(layer).items()]
                with torch.enable_grad():
                    x = xs.pop(l).requires_grad_(True)
                    out = layer(x, **kw)
                    out = out[0] if isinstance(out, tuple) else out
                for f in hs:
                    f.remove()
                names = list(got)
                gr = torch.autograd.grad(out, [x] + [got[k][1] for k in names], grad_outputs=g)
                g = gr[0]
                with torch.no_grad():
                    seen = []
                    for k, dy in zip(names, gr[1:]):
                        dy = dy.reshape(-1, dy.shape[-1]) / (n * N) ** 0.5
                        dy = torch.where(dy != dy, torch.zeros_like(dy), dy)
                        if (l, k) not in g_acc:
                            g_acc[l, k] = torch.zeros((dy.shape[1],) * 2, device=dev)
                        g_acc[l, k].addmm_(dy.t(), dy)
                        t = got[k][0]
                        r = next((q for s, q in seen if s is t), None)
                        if r is None:
                            seen.append((t, k))
                            r = k
                            z = t.detach().reshape(-1, t.shape[-1]) / (n * N) ** 0.5
                            if (l, k) not in a_acc:
                                a_acc[l, k] = torch.zeros((z.shape[1],) * 2, device=dev)
                            a_acc[l, k].addmm_(z.t(), z)
                        rep[l, k] = r
                del out, gr, got, x
            if w % 16 == 0:
                tick()
        G.update({k: v.cpu() for k, v in g_acc.items()})
        A.update({k: v.cpu() for k, v in a_acc.items()})
        del g_acc, a_acc
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return G, A, rep, losses


# -------------------------------------------------------------------------------------------------- weight update
def groups_of(counts, limit):
    """Row ranges as in weight_update: whole rows, at most `limit` pruned weights, a single longer row stays one group."""
    out, cur, c = [], [], 0
    for r, k in enumerate(counts):
        if k == 0:
            continue
        if c + k > limit:
            if cur:
                out.append(cur)
            cur, c = [r], k
        else:
            cur.append(r)
            c += k
    return out + ([cur] if cur else [])


def _factor(mats):
    """Cholesky factors of symmetric matrices of different sizes (padded batch)."""
    nmax = max(len(m) for m in mats)
    M = torch.eye(nmax, device=mats[0].device).repeat(len(mats), 1, 1)
    for b, m in enumerate(mats):
        M[b, :len(m), :len(m)] = m
    Lc, info = torch.linalg.cholesky_ex(M)
    for b in torch.nonzero(info).flatten().tolist():
        m = mats[b].double()
        try:
            c = torch.linalg.cholesky(m)
        except torch.linalg.LinAlgError:
            c = torch.linalg.cholesky(m + 1e-6 * m.diag().mean() * torch.eye(len(m), device=m.device, dtype=m.dtype))
        Lc[b, :len(m), :len(m)] = c.float()
    return [Lc[b, :len(m), :len(m)] for b, m in enumerate(mats)]


def update(W, mask, Ginv, Ainv, Ad, limit=MAX_CORRELATE):
    """W + E with pruned entries zero; W rows x cols (live), mask True = pruned, Ad = damped A = Ainv^-1."""
    R, C = W.shape
    counts = mask.sum(1).tolist()
    grp = groups_of(counts, limit)
    size = lambda rows: C - counts[rows[0]] if len(rows) == 1 and 2 * counts[rows[0]] > C else sum(counts[r] for r in rows)
    E, k = torch.zeros_like(W), 0
    while k < len(grp):
        batch, nmax = [], 1
        while k < len(grp) and len(batch) < 64:
            nm = max(nmax, size(grp[k]))
            if batch and (len(batch) + 1) * nm * nm > BATCH_ELEMENTS:
                break
            batch.append(grp[k])
            nmax = nm
            k += 1
        items, mats = [], []
        for rows in batch:
            if len(rows) == 1 and 2 * counts[rows[0]] > C:              # kept-block form
                P = torch.nonzero(~mask[rows[0]]).flatten()
                items.append(("P", rows, P))
                mats.append(Ad[P][:, P] if len(P) else Ad[:1, :1])
            else:
                ri = torch.tensor(rows, device=W.device)
                q = torch.nonzero(mask[ri])
                items.append(("Q", ri, q))
                mats.append(Ginv[ri[q[:, 0]]][:, ri[q[:, 0]]] * Ainv[q[:, 1]][:, q[:, 1]])
        fac = _factor(mats)
        del mats
        tot = sum(len(rows) for rows in batch)
        RB, VB, p = torch.zeros(tot, dtype=torch.long, device=W.device), torch.zeros((tot, C), device=W.device), 0
        for (kind, r, idx), Lc in zip(items, fac):
            ri = torch.tensor(r, device=W.device) if kind == "P" else r
            e = W[ri] + E[ri]
            if p:
                e = e - Ginv[ri][:, RB[:p]] @ VB[:p]
            if kind == "P":
                g = Ginv[ri[0], ri[0]]
                e = e[0] * mask[ri[0]]
                v = e / g
                if len(idx):
                    v[idx] = -torch.cholesky_solve((Ad[idx] @ e).unsqueeze(1), Lc)[:, 0] / g
                V = v.unsqueeze(0)
            else:
                M = torch.zeros((len(ri), C), device=W.device)
                M[idx[:, 0], idx[:, 1]] = torch.cholesky_solve(e[idx[:, 0], idx[:, 1]].unsqueeze(1), Lc)[:, 0]
                V = M @ Ainv
            RB[p:p + len(ri)] = ri
            VB[p:p + len(ri)] = V
            p += len(ri)
        E.addmm_(Ginv[:, RB], VB, alpha=-1)
        del fac, items
    W = W + E
    W[mask] = 0
    return W


# -------------------------------------------------------------------------------------------------------- driver
def prune_model(model, windows, T):
    dev, core, s = torch.device(T["device"]), T["core"], T["sparsity"]
    dtypes = {k: p.dtype for k, p in model.named_parameters()}
    for p in model.parameters():
        p.data = p.data.float()
        p.requires_grad_(False)
    model.config.use_cache = False
    with torch.no_grad():
        inps, kw = core.capture_inputs(model, windows, dev, "cpu")
    mods = {(l, k): m for l, layer in enumerate(model.model.layers) for k, m in core.find_linears(layer).items()}
    total, log = sum(m.weight.numel() for m in mods.values()), {"threshold": [], "backward_loss": []}
    steps = 2 * SHOTS * len(mods)
    for t in range(1, SHOTS + 1):
        G, A, rep, loss = curvature(model, core, inps, windows, kw, dev, tick=lambda: None)
        log["backward_loss"].append(loss)
        with torch.no_grad():
            def live(key):
                W, g, a = mods[key].weight.data, G[key], A[key[0], rep[key]]
                return W.any(1) & (g.diag() != 0).to(dev), W.any(0) & (a.diag() != 0).to(dev)

            def inverses(key, rows, cols):
                g, a = G[key].to(dev), A[key[0], rep[key]].to(dev)
                if not rows.all():
                    g = g[rows][:, rows]
                if not cols.all():
                    a = a[cols][:, cols]
                return _inv(g, DAMP_G), _inv(a, DAMP_A), a

            diag, done = {}, 0
            for key in mods:                                    # costs: only the diagonals are needed for the threshold
                rows, cols = live(key)
                gi, ai, _ = inverses(key, rows, cols)
                dg, da = torch.zeros(len(rows), device=dev), torch.zeros(len(cols), device=dev)
                dg[rows], da[cols] = gi.diag(), ai.diag()
                diag[key] = (dg, da, rows, cols)
                del gi, ai
                done += 1
                if T["progress"]:
                    T["progress"]((t - 1) * 2 * len(mods) + done, steps)

            def cost(key):
                dg, da, rows, cols = diag[key]
                c = 0.5 * (mods[key].weight.data ** 2) / (dg.unsqueeze(1) * da.unsqueeze(0))
                c[c != c] = 0.0
                c[~rows] = 0.0                                  # sub_to_full fills dead rows / columns with 0
                c[:, ~cols] = 0.0
                return c

            want = int(s * t / SHOTS * total) + 1               # smallest float with at least target_i + 1 costs <= it
            lo, hi = 0, 0x7F800000
            while lo < hi:
                mid = (lo + hi) // 2
                cnt = sum((cost(key).view(torch.int32) <= mid).sum().item() for key in mods)
                lo, hi = (lo, mid) if cnt >= want else (mid + 1, hi)
            thr = torch.tensor(lo, dtype=torch.int32).view(torch.float32).item()
            log["threshold"].append(thr)
            for key in mods:
                _, _, rows, cols = diag[key]
                W = mods[key].weight.data
                mask = cost(key) <= thr
                gi, ai, a = inverses(key, rows, cols)
                d = torch.arange(len(a), device=dev)
                a = a.clone()                                   # on the CPU .to(dev) aliases the A shared by several modules
                a[d, d] += DAMP_A * torch.mean(torch.diag(a))
                full = torch.zeros_like(W)
                if rows.all() and cols.all():
                    full = update(W, mask, gi, ai, a)
                else:
                    r, c = torch.nonzero(rows).flatten(), torch.nonzero(cols).flatten()
                    full[r.unsqueeze(1), c.unsqueeze(0)] = update(W[r][:, c], mask[r][:, c], gi, ai, a)
                W.copy_(full)
                del gi, ai, a, full, mask
                done += 1
                if T["progress"]:
                    T["progress"]((t - 1) * 2 * len(mods) + done, steps)
            del G, A, diag
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        zeros = sum((m.weight.data == 0).sum().item() for m in mods.values()) / total
        T["log"](f"llm surgeon shot {t}/{SHOTS}: backward loss before {loss:.4f}, threshold {thr:.3g}, zeros {zeros:.4f}")
    for k, p in model.named_parameters():
        p.data = p.data.to(dtypes[k])
    return {"shots": SHOTS, **log}
