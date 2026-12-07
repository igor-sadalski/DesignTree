"""SparseLLM: SparseGPT on the attention; on each MLP, alternating (sub-problem) optimisation of the weights and the hidden activations z, s, p.

Paper : Bai, Li, Ling, Kim, Zhao, "SparseLLM: Towards Global Pruning of Pre-trained Language Models", NeurIPS 2024, arXiv 2402.17946
        (eqs. labelled "ffn prune objective", "activation subproblem", "output subproblem", and "s subproblem" for the LLaMA SwiGLU gate).
Code  : github.com/BaiTheBest/SparseLLM @ 27fe26a0caea, model_utils.py:328-646 llama_sparsellm, pruning_utils.py:177-324 SparseGPT_LlaMA,
        llama_main.py (percdamp 0.01, blocksize 128, sparsity; --true-sequential off).

Exact rule per decoder layer (dense layer on the pruned-stream inputs gives every Hessian H = 2/N sum x x' and X = MLP inputs, Y = down_proj outputs,
z = up_proj outputs, s = gate_proj outputs, p = down_proj inputs):
  q, k, v, o : SparseGPT (pruning_utils.py:221-315).
  MLP, opt_epochs = 4 (1 for layers 1, 30, 31), alpha = beta = gamma = 5 (model_utils.py:435-442), epoch t = 0..:
     t > 0: refit  W_up = z X^+,  W_down = Y p^+,  W_gate = s X^+   and  H_down = 2/N p p' (H_up, H_gate kept)
     SparseGPT on up, gate, down (H is damped IN PLACE by 0.01 mean diag at every call, so H_up / H_gate pick up the damping again each epoch)
     p = (beta W_down'W_down + gamma I)^-1 (beta W_down'Y + gamma silu(s) * z)
     z = (W_up X + silu(s) * p) / (silu(s)^2 + 1)
     s : 2 gradient passes, lr 0.01, over column chunks, of alpha ||s - W_gate X||^2 + gamma ||p - silu(s) * z||^2 (s kept in fp16)
Defaults: alpha = beta = gamma = 5, opt_epochs 4 (model_utils.py:435-442), s_update_epochs 2 and lr 0.01 (model_utils.py:602-603), percdamp 0.01,
blocksize 128, nsamples 32 (llama_main.py; see DEVIATIONS 1).
"""
import torch
import torch.nn.functional as F

DEVIATIONS = """
1. Calibration size: llama_main.py defaults to 32 windows (README: 64 or 32 for LLaMA-2-7B, "to ensure the code could run on an A100 40GB"), the paper says 128
   windows. The benchmark fixes 128 windows and an H100 holds them, so NSAMPLES = 128; set NSAMPLES = 32 for the code's own budget.
2. The code computes torch.pinverse in fp32 and rounds it to fp16 (Xinv.half()); an SVD of a 11008 x 262144 matrix three times per layer takes
   hours. Here the same least-squares solution is W = (z X')(X X')^-1 with the Gram matrix and Cholesky in fp64 (truncated eigh when Cholesky fails).
   The two agree for full-row-rank activations up to rounding; the code's SVD keeps singular values down to 1e-15 of the largest.
3. Activation updates are done in fp32 on 8192-column chunks and stored in the model dtype (fp16); the code runs the p and z updates in fp16 and s in fp32 with
   batches of 1000 columns. The s gradient is written out instead of autograd (same formula). Also in fp32 here: av = (beta W_down'W_down + gamma I)^-1, where
   the code forms beta W_down'W_down in fp16, inverts in fp32 and rounds av to fp16 (model_utils.py:562-564). Only rounding differs.
4. Layers with 1 epoch: the code hard-codes i in {1, 30, 31} of 32; here {1, n-2, n-1}, the same set for LLaMA-7B.
5. Guard (ours): if an epoch produces a non-finite weight or the Hessian cannot be inverted, the weights of the last finite epoch are kept and the layer's loop stops.
   The code has no guard and would crash or propagate NaN; cost["sparsellm_aborted"] counts it.
6. p, z, s updates after the last epoch are skipped (they only feed the printed training loss). cuda.synchronize, quantizer and loss printing dropped.
7. The paper evaluates LLaMA-2 and LLaMA-3 at 70, 80, 90 % and 3:4 only (arxiv_text.tex:256, tables tab:llama and tab:zero_shot_llama) and has no LLaMA-7B
   50 % row, so there is nothing to compare this run with. The repo's default is sparsity 0.5 on Llama-2-7b-hf (llama_main.py:10,15), without a result.
8. H_down for t > 0 is 2/N times the fp64 Gram matrix of p, cast to fp32; the code accumulates the same sum as an fp32 running mean over the windows
   (model_utils.py:524-541). Only rounding differs.
"""
NAME, VRAM, TIMEOUT = "sparsellm", "50G", "6h"
NSAMPLES, EPOCHS, ALPHA, BETA, GAMMA = 128, 4, 5.0, 5.0, 5.0
S_EPOCHS, S_LR, CHUNK, BLOCKSIZE, PERCDAMP = 2, 0.01, 8192, 128, 0.01
MLP = ("mlp.up_proj", "mlp.gate_proj", "mlp.down_proj")


def sparsegpt(lin, H, sparsity):
    """SparseGPT_LlaMA.fasterprune (unstructured). H is modified in place, as in the code (the damping accumulates)."""
    W = lin.weight.data.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    diag = torch.arange(cols, device=W.device)
    H[diag, diag] += PERCDAMP * torch.mean(torch.diag(H))
    Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    for i1 in range(0, cols, BLOCKSIZE):
        i2 = min(i1 + BLOCKSIZE, cols)
        W1, Hinv1 = W[:, i1:i2].clone(), Hi[i1:i2, i1:i2]
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
        mask1 = tmp <= torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        for i in range(i2 - i1):
            w, d = W1[:, i], Hinv1[i, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hi[i1:i2, i2:])
    return W


def gram(A, B=None):
    """A A' (or A B') in fp64 over column chunks; A, B: (rows x tokens), fp16/fp32."""
    B = A if B is None else B
    G = torch.zeros(A.shape[0], B.shape[0], dtype=torch.float64, device=A.device)
    for k in range(0, A.shape[1], CHUNK):
        G += A[:, k:k + CHUNK].double() @ B[:, k:k + CHUNK].double().T
    return G


def solve_right(M, G):
    """M G^-1 (pseudo-inverse of G when it is not positive definite)."""
    L, info = torch.linalg.cholesky_ex(G)
    if int(info) == 0:
        return torch.cholesky_solve(M.T, L).T
    lam, Q = torch.linalg.eigh(G)
    inv = torch.where(lam > lam.max() * G.shape[0] * torch.finfo(G.dtype).eps, 1 / lam, torch.zeros_like(lam))
    return (M @ Q * inv) @ Q.T


@torch.no_grad()
def mlp_phase(sub, X, Y, z, s, p, H, sparsity, epochs):
    up, gate, down = (sub[n] for n in MLP)
    n_tok = X.shape[1]
    dtype, best = X.dtype, None
    for t in range(epochs):
        try:
            if t > 0:
                GX = gram(X)
                new = {}
                for lin, A in ((up, z), (gate, s)):
                    new[lin] = solve_right(gram(A, X), GX)
                del GX
                Gp = gram(p)
                new[down] = solve_right(gram(Y, p), Gp)
                H[MLP[2]] = (2.0 / H["n"] * Gp).float()
                del Gp
                for lin, W in new.items():
                    lin.weight.data.copy_(W.to(dtype))
                del new
            for n in MLP:
                sub[n].weight.data.copy_(sparsegpt(sub[n], H[n], sparsity).to(dtype))
            if not all(torch.isfinite(sub[n].weight).all() for n in MLP):
                raise FloatingPointError("non-finite weights")
        except (FloatingPointError, torch.linalg.LinAlgError) as e:
            print(f"sparsellm: epoch {t} aborted: {e}", flush=True)
            if best is None:
                raise
            for n in MLP:
                sub[n].weight.data.copy_(best[n])
            return 1
        best = {n: sub[n].weight.data.clone() for n in MLP}
        if t == epochs - 1:
            break
        Wd, Wu, Wg = down.weight.data.float(), up.weight.data.float(), gate.weight.data.float()
        Av = torch.inverse(BETA * Wd.T @ Wd + GAMMA * torch.eye(Wd.shape[1], device=Wd.device))
        WdT = BETA * Wd.T
        for k in range(0, n_tok, CHUNK):
            c = slice(k, k + CHUNK)
            sf = F.silu(s[:, c].float())
            pc = Av @ (WdT @ Y[:, c].float() + GAMMA * sf * z[:, c].float())
            p[:, c] = pc.to(dtype)
            z[:, c] = ((Wu @ X[:, c].float() + sf * p[:, c].float()) / (sf ** 2 + 1)).to(dtype)     # p as stored (fp16), as in the code
        for _ in range(S_EPOCHS):
            for k in range(0, n_tok, 1000):
                c = slice(k, k + 1000)
                sc, zc = s[:, c].float(), z[:, c].float()
                sg = torch.sigmoid(sc)
                r = sc * sg * zc - p[:, c].float()                      # silu(s) z - p
                grad = 2 * ALPHA * (sc - Wg @ X[:, c].float()) + 2 * GAMMA * r * zc * sg * (1 + sc * (1 - sg))
                s[:, c] = (sc - S_LR * grad).to(dtype)
    return 0


@torch.no_grad()
def prune_model(model, windows, T):
    core, sparsity = T["core"], T["sparsity"]
    torch.backends.cuda.matmul.allow_tf32 = False
    model.config.use_cache = False
    windows = windows[:NSAMPLES]
    inps, kw = core.capture_inputs(model, windows, T["device"], T["act_device"])
    outs, layers, aborted = core._like(inps), model.model.layers, 0
    for i, layer in enumerate(layers):
        inps, outs, kwd = core.place_activations(layer, inps, outs, kw)
        sub = core.find_linears(layer)
        dev, dtype, (nw, nt) = next(layer.parameters()).device, inps.dtype, (inps.shape[0], inps.shape[1])
        H = {n: torch.zeros(l.in_features, l.in_features, device=dev) for n, l in sub.items()}
        N = nw * nt
        act = {"X": torch.zeros(sub[MLP[0]].in_features, N, dtype=dtype, device=dev), "Y": torch.zeros(sub[MLP[2]].out_features, N, dtype=dtype, device=dev),
               "z": torch.zeros(sub[MLP[0]].out_features, N, dtype=dtype, device=dev), "s": torch.zeros(sub[MLP[1]].out_features, N, dtype=dtype, device=dev),
               "p": torch.zeros(sub[MLP[2]].in_features, N, dtype=dtype, device=dev)}
        st = {"w": 0}
        keep = {MLP[0]: (("X", 0), ("z", 1)), MLP[1]: (("s", 1),), MLP[2]: (("p", 0), ("Y", 1))}

        def hook(n):
            def f(_, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                j = st[n] = st.get(n, 0)
                H[n].mul_(j / (j + 1))
                y = (2 / (j + 1)) ** 0.5 * x.float()
                H[n].add_(y.T @ y)
                for key, which in keep.get(n, ()):
                    v = (inp[0] if which == 0 else out).reshape(nt, -1)
                    act[key][:, j * nt:(j + 1) * nt] = v.T
                st[n] = j + 1
            return f
        hs = [l.register_forward_hook(hook(n)) for n, l in sub.items()]
        core.run_layer(layer, inps, outs, kwd)
        for h in hs:
            h.remove()
        for n, lin in sub.items():
            if n not in MLP:
                lin.weight.data.copy_(sparsegpt(lin, H.pop(n), sparsity).to(dtype))
        H["n"] = nw
        ep = 1 if i in {1, len(layers) - 2, len(layers) - 1} else EPOCHS
        aborted += mlp_phase(sub, act["X"], act["Y"], act["z"], act["s"], act["p"], H, sparsity, ep)
        act.clear()
        H.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        core.run_layer(layer, inps, outs, kwd)
        inps, outs = outs, inps
        if T["progress"]:
            T["progress"](i + 1, len(layers))
        T["log"](f"sparsellm layer {i} done, epochs {ep}, aborted {aborted}")
    return {"sparsellm_aborted": aborted}
