# Forgetting-Aware Coverage Selection (CS 260D)

Coreset selection for CIFAR-10 / ResNet-18 that combines **coverage** (facility location over
proxy-model features) with a **target difficulty** (forgetting-event rank), per class:

    F(S) = (1/|V|) Σ_{i∈V} max_{j∈S} sim(i, j)  +  (λ/k) Σ_{j∈S} b_j

with `b_j = rank_j` (hard), `1 − rank_j` (easy) or `1 − |rank_j − m|` (mid difficulty, target `m`).
λ = 0 is plain facility location (FL); λ → ∞ is top-k by difficulty. The **pre-filter** variant keeps
the 40% of each class closest to the preferred difficulty and runs FL on those candidates only,
while coverage is still measured over the whole class.

This repo merges the team's two code lines (the v3.5 code behind the presentation and the extra
experiments from the other branch) and adds the experiments of the final report. All of it
runs from one entry point, `pipeline.py`, in groups, and resumes after an interruption. The experiments
added after the presentation are in [`report_experiments/`](report_experiments/README.md), and the final
report is in [`report/`](report/README.md).

## Final report and main results

The final report is [`report/report.pdf`](report/report.pdf) (source and build instructions in
[`report/`](report/README.md)). In short, on CIFAR-10 with ResNet-18:

- **Each signal alone fails at a small budget.** At 10%, plain facility location (66.8%) and keeping
  only the hardest examples (46.6%) are both below a random subset (73.2%): coverage alone drifts
  toward atypical, hard examples.
- **A mid-difficulty target fixes it.** FL + mid bonus (m = 0.5) reaches 79.9% at 10% (first proxy)
  and is the best method at 10% with all four proxies; the objective stays monotone submodular.
- **Choosing the difficulty matters most.** A difficulty window alone is already 4.4 points above
  random; coverage adds +1.1 to +2.3 points on top at 10% with each of four proxies (mean 1.75; one-sided t-test
  over proxies, p = 0.004) and nothing at 30%.
- **The right difficulty moves with the budget**: easy at 2-5%, middle at 10-20%, harder at 30%.
- **Against published rules** (Moderate, Cartography, CCS, D2 Pruning; our re-implementations
  under one recipe) the method is on par with the best at 10% and about one point behind CCS at 30%.

## Quick start

**Colab (recommended, T4 GPU):** upload `colab.ipynb`, run cells 1–4 once per session, then tick
groups in cell 5 or press cell 6 to continue where the last run stopped. Results live on Google Drive.

**Local / server with a CUDA GPU:**

```bash
./setup.sh                          # deps, CIFAR-10, self-test, 60-epoch proxy, λ grid
python pipeline.py list             # groups, steps, what is done
python pipeline.py run main mid     # run some groups (prerequisites are added automatically)
python pipeline.py run all          # run everything
python pipeline.py resume           # continue the last run from where it stopped
```

Options go after the command: `--work-dir`, `--data-dir`, `--seeds 0 1 2`, `--dry-run`,
`--redo`, `--calibrate` (setup: calibrate λ on this proxy instead of using the presentation grid
0.001 / 0.01 / 0.02 / 0.05). `python pipeline.py run all --smoke` checks the whole pipeline on a CPU
in minutes with a tiny network (numbers are meaningless).

### How resuming works

- Every training run writes `work/results/<run_key>.json` when it finishes; runs with a result are
  never repeated. A run cut off in the middle restarts from scratch, nothing else is lost.
- Each finished pipeline step is recorded in `work/pipeline_state.json`; `resume` re-runs the last
  `run` command and skips finished steps.
- Several machines or Colab accounts can share one work folder: a claim file with a heartbeat keeps
  two of them from training the same configuration, and a dead session's claim expires after 15 min.

## Experiment groups

| Group | Covers | Needs | ~T4 h |
|---|---|---|---|
| `setup` | CIFAR-10, self-test, 60-epoch proxy (forgetting counts, features, per-epoch losses), λ grid | | 0.3 |
| `main` | Sec 3.1–3.2. Phase A (seed 0): random, FL, top-k easy/hard, FL + λ·easy/hard over the λ grid, pre-filter easy/hard; validation picks λ and direction. Phase B: the chosen settings with 3 seeds | setup | 9 |
| `mid` | Sec 3.3. FL + mid-difficulty bonus over m ∈ {0.25, 0.5, 0.75} × 2 λ; best (m, λ) and top-k mid with 3 seeds | setup | 3 |
| `prefilter` | Pre-filter keep ratio 20–80% and the middle-window pre-filter (seed 0) | main | 1.5 |
| `scores` | Sec 3.5. Forgetting from the first 10 proxy epochs; 10/20-epoch proxies; EL2N | main, mid | 5 |
| `variants` | Concave (CAL-SDS2-style) bonus; CRAIG-weighted training; full-data reference | main | 4 |
| `extras` | Equal-compute random (15% / 35%); keep 60% with 3 seeds; count-only / loss-only scores; stochastic greedy | main, mid | 4 |
| `budgets` | Budget sweep 2/5/10/30/50%: m ∈ {0, 0.25, 0.5, 0.75, 1} × 2 λ (seed 0), then per budget the best m, top-k and pre-filter at m, random, FL (3 seeds) | setup | 15 |
| `dynamic` | Sec 3.4. Re-selection every 20 epochs: random vs FL + mid with an easy→hard curriculum | mid | 1 |
| `qualitative` | What each method selects: rank histograms, coverage vs difficulty, image grids per class, images that coverage adds / drops (no training) | setup | 0.1 |
| `bench` | Greedy timing and memory: dense, lazy, stochastic, with and without the pre-filter | setup | 0.5 |
| `analyze` | `analysis/summary.md`, `extra.md`, `tables.tex`, figures; uses whatever results exist | | 0 |

Hours are rough single-T4 estimates (about 4 min per 10% run, 12 min per 30% run, 20 min per 50% run).

## Where the presentation numbers come from

| Presentation item | Group / phase |
|---|---|
| Main table (random, FL, top-k, FL + easy/hard, pre-filter, FL + mid, top-k mid) | `main` (A, B), `mid` (mid, midfinal) |
| Selection time: pre-filter vs full greedy | `select_time_s` in every result; `bench` |
| Mid-difficulty sweep over m | `mid` |
| Keep ratio, middle-window pre-filter | `prefilter` |
| Cheap scores (early forgetting, short proxies, EL2N) and score agreement | `scores` |
| Dynamic re-selection | `dynamic` |
| Concave bonus, weighted training, full-data reference | `variants` |

`docs/RESULTS_presentation_zh.md` has the numbers from the run behind the presentation.

## Layout

```
pipeline.py          one entry point: setup / run <groups> / run all / resume / list
setup.sh             one-click local setup
colab.ipynb          self-contained Colab notebook (built by make_colab.py; embeds all .py files)
proxy.py             60-epoch proxy: forgetting counts, per-epoch losses, penultimate features
run.py               resumable training of selected subsets, one --phase per experiment
el2n.py, dynamic.py  EL2N scores; re-selection during training
calibrate_lambda.py  optional λ-grid calibration (overlap with FL and top-k)
qualitative.py       what each method selects (tables + figures)
explain_flip.py      why the best direction flips with the budget (coverage by difficulty)
analyze.py, analyze_extra.py, report_tables.py   summaries, figures, LaTeX tables
bench_greedy.py      greedy scaling benchmark
selftest.py          checks greedy against a slow reference, submodularity, limits (CPU, seconds)
fcs/                 library: data (GPU-resident CIFAR + augmentation), model, train, select,
                     configs (every experiment grid), utils (claims); scores.py (loss-trajectory
                     scores) and extra.py (literature baselines) for the report experiments
report_experiments/  experiments added after the presentation (xrun.py) and results.csv
report/              final report: report.pdf, LaTeX source, figures
docs/                presentation results and the v3.5 design notes
```

## Protocol

- Split: 45k selection pool / 5k validation (500 per class, seed 0) / the 10k test set.
- Proxy: ResNet-18, 60 epochs on the pool. Difficulty = within-class percentile of forgetting
  events (never-learned = most forgotten; ties broken by mean loss). Features = 512-d penultimate
  layer, sim = (1 + cos) / 2, computed within class.
- Training: ResNet-18 from scratch on the subset, 200 epochs, batch 256, SGD lr 0.1, Nesterov 0.9,
  wd 5e-4, 1-epoch warmup + cosine, crop + flip on GPU, AMP. Seed s sets init, augmentation and
  batch order (`1000 + s`) and the random subset. GPU runs are not bit-for-bit deterministic.
- Hyperparameters (λ, direction, m, keep ratio) are chosen on validation accuracy with seed 0;
  test accuracy is reported over 3 seeds.

## Experiments added for the final report

These experiments are all implemented (they were listed as planned before) and live in
[`report_experiments/`](report_experiments/README.md), with its own runner (`xrun.py`) and all results in
`report_experiments/results.csv`:

- **Loss-variance scores** (implemented; mean loss, loss variance, detrended loss variance) from per-epoch losses
  stored by `traj.py`, compared with forgetting (`xrun.py --phase scores` and `--phase win`).
- **Proxies 2-4**: three more proxies (`traj.py --seed 1/2/3`) with the main table repeated on each
  (`--phase main`).
- **Budget sweep** at 2%, 5%, 10%, 20% and 30% (`--phase sweep`).
- **Embedding ablation**: third-stage features and CRAIG's logit gradients, with and without CRAIG's
  weights (`--phase emb`).
- **Other scores**: Cartography confidence / variability and dynamic uncertainty (`fcs/scores.py`).
- **Literature baselines**: Moderate coreset, Cartography (ambiguous), CCS and D2 Pruning
  (`fcs/extra.py`, `--phase lit`).

See [`report_experiments/README.md`](report_experiments/README.md) for how to run them.
