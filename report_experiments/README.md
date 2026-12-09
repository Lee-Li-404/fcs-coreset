# Experiments added for the final report

Code and results of the experiments that the README of this repository lists under
"Planned" and "Not included": the loss-variance scores, three further proxies, the budget
sweep, the embedding ablation (other layer, CRAIG's gradient similarity and weights) and the
baselines from the literature. They were run on a Colab T4 on Dec 7-9, 2026 and are the
source of every number in the report that does not come from the presentation.

Nothing in the existing files is changed. Two modules are added to the library
(`fcs/scores.py`, `fcs/extra.py`); everything else is in this folder and uses the `fcs`
package of the repository root.

## Files

| File | Purpose |
|---|---|
| `traj.py` | Trains a proxy (ResNet-18, 60 epochs) that stores, besides forgetting statistics, the loss of every example at every epoch, the features of the third and fourth stage, and the logits after epoch 10. `--seed 1 / 2 / 3` gave proxies 2 / 3 / 4 of the report (proxy 1 is the presentation proxy). |
| `../fcs/scores.py` | Trajectory scores: mean loss, loss variance, detrended loss variance, Cartography confidence and variability, dynamic uncertainty; within-class ranks and Spearman correlations. |
| `../fcs/extra.py` | Proxy training with trajectories; baselines: Moderate coreset, CCS, D2 Pruning on the whole pool (`d2`) and per class with a hard cut-off as in the released code (`d2c`). |
| `xrun.py` | Runs one group of experiments (`--phase`), resumable, one JSON per run. `rand`: random subsets. `main`: the main table re-selected from another proxy. `sweep`: difficulty windows and FL + mid at any budget. `scores`: FL + mid and the pre-filter with another score. `win`: difficulty windows of another score. `emb`: other embeddings (`--weighted` trains with CRAIG's weights). `lit`: baselines. `--select-only` selects and caches the subsets so that training no longer needs the proxy files. |
| `xpack.py` | Packs all cached subsets into one text blob and restores them (Colab recycles a runtime about four hours after it was allocated). |
| `q.py` | Runs a list of `xrun.py` commands in chunks of about ten minutes. |
| `xanalyze.py` | Statistics of the scores and of the selected subsets (rank histograms, correlations) behind the figures on loss trajectories and on what each method selects. |
| `results.csv` | One row per training run of proxies 2-4: validation and test accuracy, training time, mean forgetting rank of the subset (279 runs). |
| `summarize.py` | Mean and standard deviation per configuration from `results.csv`. |

In the run names, `b0.1` is the budget, `p2-forg` / `p2-lossvar` / `p2-lossdt` / `p2-dynunc` /
`p2-variab` the difficulty score and `p2-l4` / `p2-l3` / `p2-grad` the embedding (penultimate
layer, third stage, last-layer gradient). The prefix `p2` only means "a proxy trained with
`traj.py`"; which proxy it was is the `proxy` column of `results.csv`.

## How to run

From this folder, on a GPU:

    python traj.py --seed 3 --work-dir W --data-dir D                      # proxy 4
    python xrun.py --phase main  --budgets 0.1 --seeds 0 1 2 --work-dir W --data-dir D
    python xrun.py --phase sweep --budgets 0.02 0.05 0.1 --seeds 0 1 2 --work-dir W --data-dir D
    python xrun.py --phase scores --budgets 0.1 --scores lossvar lossdt --work-dir W --data-dir D
    python xrun.py --phase emb --budgets 0.1 --embs l3 grad --work-dir W --data-dir D
    python xrun.py --phase lit --budgets 0.1 --lit ccs --betas 0.5 --work-dir W --data-dir D
    python summarize.py 4 b0.1

`python xrun.py --phase main --budgets 0.1 --work-dir W --dry-run` lists the runs of a phase.

## Results in short (test accuracy %, mean ± std over seeds)

10% budget, four independently trained proxies (proxy 1 = presentation):

| Method | proxy 1 | proxy 2 | proxy 3 | proxy 4 |
|---|---|---|---|---|
| Random | 73.2 ± 2.3 | | | 73.8 ± 0.8 |
| FL only | 66.8 ± 1.1 | 67.5 ± 3.2 | 68.8 ± 1.8 | 68.8 ± 3.5 |
| Pre-filter + FL (easy band) | 76.4 ± 1.2 | 76.5 ± 0.6 | 75.3 ± 2.5 | 75.2 ± 2.1 |
| Top-k mid (window, m = 0.5) | 77.6 ± 2.5 | 76.4 ± 1.0 | 77.4 ± 2.3 | 76.3 ± 2.4 |
| FL + mid (m = 0.5, λ = 0.02) | 79.9 ± 1.2 | 78.5 ± 0.8 | 78.4 ± 1.9 | 77.8 ± 2.4 |

- FL + mid minus the window: +2.3, +2.1, +1.1, +1.5; pooled +1.8 ± 0.6. At 30% (proxies 1 and 4)
  the window is 0.2 to 0.5 above FL + mid.
- Budget sweep (proxy 4): the best window is m = 0 to 0.25 at 2%, 0.25 at 5%, 0.5 at 10% and 20%,
  0.75 at 30%.
- Loss variance instead of forgetting (10%): FL + mid 74.7 ± 2.2 against 78.5 ± 0.8, pre-filter
  74.2 ± 1.4 against 76.5 ± 0.6 (proxy 2); as a window score it is within one point of forgetting
  at m = 0.25 and 0.5 (proxy 4). Detrending changes nothing (rank correlation 0.996 with the raw
  variance). Dynamic uncertainty: FL + mid 75.0 ± 1.8, pre-filter 77.2 ± 0.4 (proxy 4).
- Embeddings (10%): third stage 70.7 ± 4.1 (FL) and 77.7 ± 2.2 (FL + mid); last-layer gradient with
  CRAIG's similarity 55.6 ± 4.4 (proxy 2) and 51.2 ± 2.0 (proxy 4); the same subset trained with
  CRAIG's weights 39.1 ± 0.5.
- Baselines, our re-implementations (proxy 4). 10%, three seeds: Cartography ambiguous 33.8 ± 0.7,
  D2 whole pool 56.5 ± 2.4, Moderate 72.5 ± 2.0, CCS (β = 0.5) 75.0 ± 3.5, D2 per class with hard
  cut-off 75.6 ± 2.3. 30%, one seed: CCS (β = 0.1) 91.7, D2 whole pool 90.3, Moderate 88.5,
  D2 per class 88.0, ambiguous 85.1; window 90.8 ± 0.1, FL + mid 90.6 ± 0.3.

The 30% runs with other scores and embeddings and the 20% sweep have one seed.
