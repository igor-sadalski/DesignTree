# DesignTree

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

## What each panel shows

The header has one tab per panel. A `?` next to the name reopens this overview inside the app. All panels are
built from the same `data/tree.json`.

- **LLM weight pruning.** The tree itself. Boxes are derivation steps, pills are assumptions, leaves are
  implemented designs with code and score. Branches show where methods diverge. Colour dials shade the tree
  by number of children, leaf score, release date or venue; the left panel toggles designs; `/` searches.
- **performance planes.** Every design as a point in score × pruning time × peak GPU memory, with the Pareto
  front and 95 % bootstrap intervals. A date slider replays how the front moved as papers came out.
- **out-of-distribution generalization.** The same designs run outside the main benchmark cell: 30–70 %
  sparsity on LLaMA-7B and 50 % on LLaMA-13B / 30B (from `data/sweeps.json`). Does the ranking at
  7B · 50 % hold elsewhere?
- **plain story.** The tree in prose: one box per stretch of the derivation between two branch points, each
  branch told as a departure from the story so far.
- **formalization → solution.** One separate path per published design, nothing merged: how the paper models
  the pruning problem (explicit, implicit or only a score) and how it solves that model (solver class, exact /
  approximate / heuristic, what is left unsolved), with verbatim quotes from the paper. Filters by problem class,
  solver, sparsity pattern and training needs. Records in `db/formulation/`.
- **shared formalization and designs.** Designs grouped by the identical function they minimise, so you see
  which methods are the same problem attacked with different solvers, and whether they output a mask or
  updated weights.
- **shared benchmark.** Every design reduced to one shared per-layer problem and laid out in columns: score
  formula, variables, constraints, cached statistics, and what was dropped from the original problem.
- **LLM spawned designs.** Designs an LLM produced by repeatedly improving magnitude pruning, drawn over the
  curated designs with a slider through the run, so you see how a search moves through the performance space.

Click any box for its full text; click a design for its pseudocode, code, assumptions and score. A URL hash
(`#planes`, `#ood`, `#story`, `#form`, `#shared`, `#sharedbench`, `#spawn`) opens a panel directly.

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

## Data provenance

60 designs are ports of published methods (one folder per paper under `db/chains/`, with the paper's title,
authors, venue and arXiv link in `chain.json`). 10 designs carry a red "generated" badge: they were produced
by an LLM-driven search and are included for comparison. Benchmark numbers come from our own runs of every
`code.py` on one H100 (LLaMA-7B, 128 C4 calibration samples of 2048 tokens, 50 % sparsity, WikiText-2 test
perplexity, shown as a multiple of the dense model's perplexity). Each score carries the SHA of the exact
`code.py` that produced it; a note is shown where a run does not match the paper's setting.
