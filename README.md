# DesignTree

An interactive map of LLM weight-pruning research. Every published pruning method is drawn as a path from the
shared computation goal (minimise the loss of the pruned model) through the assumptions and derivation steps the
paper makes, down to a runnable implementation and its benchmark score (LLaMA-7B, 50 % unstructured sparsity,
WikiText-2 perplexity). Methods that share a derivation share a branch, so the tree shows where the field splits
and what each split buys.

![tree](docs/screenshot.png)

## Run it

Requires Python 3.8+ and a browser with internet access (the page loads React, KaTeX and Plotly from a CDN).
No packages to install.

```bash
git clone https://github.com/igor-sadalski/DesignTree.git
cd DesignTree
python3 serve.py            # then open http://localhost:8790/
```

`python3 serve.py --port 9000` picks another port. The server listens on this machine only; add
`--host 0.0.0.0` to let other machines reach it. If you run it on a remote machine, forward the port
(`ssh -L 8790:localhost:8790 user@host`) and open the same URL locally.

## What is in the viewer

The header has one tab per view. All views are built from the same `data/tree.json`.

| Tab | What it shows |
| --- | --- |
| LLM weight pruning | The tree: goal at the top, derivation steps as boxes, assumptions as pills (O / P / Q / R tiers), implemented designs at the leaves with code and score. Colour dials shade boxes by number of children, leaf score, release date or venue. The Designs panel (left) toggles individual designs; the search box (`/`) jumps to one. |
| performance planes | Every design as a point in score × pruning time × peak GPU memory, with the Pareto front, 95 % bootstrap intervals, and a slider over release dates showing how the front moved. |
| out-of-distribution generalization | The same designs pruned to 30–70 % sparsity on LLaMA-7B and to 50 % on LLaMA-13B / 30B (from `data/sweeps.json`). |
| plain story | The tree told in prose: one box per stretch of the derivation between two splits. |
| shared formalization and designs | Designs grouped by the identical function they minimise. |
| shared benchmark | Every design reduced to one shared per-layer problem, side by side. |
| LLM spawned designs | Designs an LLM produced by iteratively improving magnitude pruning, drawn over the curated designs. |

Click any box for its full text; click a design for its pseudocode, code, assumptions and score. A URL hash
(`#planes`, `#story`, `#shared`, `#sharedbench`, `#spawn`, `#ood`) opens a view directly.

## What is where

```
serve.py            the web server (standard library only); serves app/ and the two JSON files under data/
app/index.html      the whole viewer: one HTML file (CSS + JavaScript, React + KaTeX + Plotly from a CDN)
data/tree.json      the tree the viewer draws: nodes, chains (one per design), scores, narrative, shared forms
data/sweeps.json    the sparsity / model-size sweeps for the out-of-distribution tab
db/                 the source records tree.json was built from (human-readable JSON, one folder per design)
  trunk.json        the computation goal and the notation
  chains/C<n>/      one design: chain.json (its derivation path, assumptions, pseudocode), code.py (the port
                    of the method, prune_model() hook of the benchmark), results/*.json (benchmark runs)
  narrative.json    the prose used by the plain-story tab
  shared/           the shared-formalization records
  reference.json    the dense model's perplexity (scores are shown as multiples of it)
  surrogate_quality.json   fidelity measurements of the surrogates, shown in the design panel
```

`data/tree.json` is a built artifact: the viewer never reads `db/` directly. The build step (which also pulls
benchmark results from a GPU queue) lives in the research repository and is not part of this package. To
change what the viewer shows, edit `data/tree.json`, or rebuild it from `db/` with the original tool.

## Editing the viewer

Everything is in `app/index.html`. The server sends it with `Cache-Control: no-cache`, so a reload shows an
edit at once. Uncaught errors appear in a red box under the header with a copy button; paste its text into an
issue.

## Data provenance

Designs C1–C60 and C72+ are ports of published methods (one folder per paper, in order of venue). Designs
with a red "generated" badge were produced by an LLM-driven search and are included for comparison. Benchmark
numbers come from our own runs of every `code.py` on one H100 (LLaMA-7B, 128 calibration samples, WikiText-2
test perplexity); self-reported numbers from the papers are shown where our run differs. Each score carries
the SHA of the exact `code.py` that produced it.
