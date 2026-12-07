# DesignTree of LLM weight pruning

An interactive map of LLM weight-pruning research. Every published pruning method is drawn as a path from the
shared computation goal (minimise the loss of the pruned model) through the assumptions and derivation steps the
paper makes, down to a runnable implementation and its benchmark score (LLaMA-7B, 50 % unstructured sparsity,
WikiText-2 perplexity). Methods that share a derivation share a branch, so the tree shows where the field splits
and what each split buys.

![tree](docs/screenshot.png)

## Run it

Requires Python 3.8+ and a browser with internet access (the page loads React, React Flow, dagre, KaTeX and
highlight.js from cdnjs / unpkg, and the Inter font from Google Fonts).
No packages to install.

```bash
git clone https://github.com/igor-sadalski/DesignTree.git
cd DesignTree
python3 serve.py            # then open http://localhost:8790/
```

`python3 serve.py --port 9000` picks another port. The server listens on this machine only; add
`--host 0.0.0.0` to let other machines reach it. If you run it on a remote machine, forward the port
(`ssh -L 8790:localhost:8790 user@host`) and open the same URL locally.

## The views

The app opens on an **Overview** that lists the views with a one-line description; click a row to open one.
The header has one tab per view, and the Overview tab brings you back. All views are built from the same `data/tree.json`.

- **Design tree.** Every published method as a path from the shared goal through its assumptions to code and
  score; branches show where methods diverge. Colour dials shade the tree by children, leaf score, release
  date or venue; the left panel toggles designs; `/` searches.
- **Score vs cost.** Each design as a point in score × pruning time × peak GPU memory, with the Pareto front,
  95 % bootstrap intervals, and a slider over release dates that replays how the front moved.
- **Generalization.** The same designs at other sparsities (30–70 % on LLaMA-7B) and model sizes (50 % on
  LLaMA-13B / 30B, from `data/sweeps.json`), to check whether the 7B · 50 % ranking holds.
- **Story.** The tree told in prose, one box per stretch of the derivation between two branch points.
- **Problem → solver.** Per paper, how it models the pruning problem (explicit, implicit or only a score) and
  how it solves that model (solver class, exact / approximate / heuristic), with verbatim quotes. Filters by
  problem class, solver, sparsity pattern and training needs. Records in `db/formulation/`.
- **Shared objectives.** Designs grouped by the identical function they minimise, with how each solves it and
  whether it outputs a mask or updated weights.
- **One shared problem.** Every design reduced to the same per-layer problem, side by side in columns: score
  formula, variables, constraints, cached statistics, and what was dropped from the original problem.
- **LLM search.** Designs an LLM produced by iterating on magnitude pruning, replayed over the curated designs
  with a slider through the run.

Click any box for its full text; click a design for its pseudocode, code, assumptions and score. A URL hash
(`#tree`, `#planes`, `#ood`, `#story`, `#form`, `#shared`, `#sharedbench`, `#spawn`) opens a view directly.

## What is where

```
serve.py            the web server (standard library only); serves app/ and the two JSON files under data/
app/index.html      the whole viewer: one HTML file (CSS + JavaScript; React, React Flow, KaTeX from a CDN)
data/tree.json      the tree the viewer draws: nodes, chains (one per design), scores, narrative, shared forms
data/sweeps.json    the sparsity / model-size sweeps for the out-of-distribution tab
db/                 the source records tree.json was built from (human-readable JSON, one folder per design)
  trunk.json        the computation goal and the notation
  chains/C<n>/      one design: chain.json (its derivation path, assumptions, pseudocode), code.py (the port
                    of the method, prune_model() hook of the benchmark), results/*.json (benchmark runs)
  narrative.json    the prose used by the plain-story tab
  formulation/      the formalization -> solution records (C<n>.json + assumptions / requires / tags / unified)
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

## Performance notes

- Only the boxes inside the viewport are mounted (React Flow `onlyRenderVisibleElements`); zooming out mounts more.
- The first visit to a view measures every box once and lays the tree out with dagre; the result is cached in memory
  and in `localStorage` (`designtree.layout:<view>:<tree version>`), so later visits and page loads start from the
  stored positions and show the view in well under a second. The cache is keyed by the tree's `generated` stamp and
  is dropped automatically when `data/tree.json` changes. Clear site data to force a fresh layout.
- `serve.py` sends the JSON gzip-compressed (6 MB → 1.7 MB) and answers the 20-second poll with 304 when nothing changed.
- `performance.getEntriesByType("mark")` in the browser console shows where load time goes
  (`tree-parsed`, `graph-built`, `first-node`, `layout-dagre` / `layout-from-cache`).

## Data provenance

60 designs are ports of published methods (one folder per paper under `db/chains/`, with the paper's title,
authors, venue and arXiv link in `chain.json`). 10 designs carry a red "generated" badge: they were produced
by an LLM-driven search and are included for comparison. Benchmark numbers come from our own runs of every
`code.py` on one H100 (LLaMA-7B, 128 C4 calibration samples of 2048 tokens, 50 % sparsity, WikiText-2 test
perplexity, shown as a multiple of the dense model's perplexity). Each score carries the SHA of the exact
`code.py` that produced it; a note is shown where a run does not match the paper's setting.
