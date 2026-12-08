# Forgetting-Aware Coverage Selection — code for Sections 3.1–3.5

CS 260D project. Selects CIFAR-10 training subsets (ResNet-18) with

    f_λ(S) = FL(S)/|V_c| + λ · mean_{j∈S} b_j        (per class c)

where FL is facility location over proxy-model features and `b_j` is the forgetting rank (hard),
one minus it (easy), or `1 − |rank − m|` (mid). This folder covers Sections 3.1–3.2 of the proposal
(main line FL + λ·easy / hard, side line pre-filter), the ablations in Section 4.2, and the
extensions: mid-difficulty bonus (3.3), re-selection during training (3.4) and EL2N scores (3.5).
It also has three extra checks: a full-data reference, a concave bonus, and CRAIG-style weighted training.

`REVIEW_NOTES_zh.md` lists what was checked, what changed since the 3.1–3.2 version, the suggested
order of runs, and open points for the team. `QA_PREP_zh.md` is a question list for the presentation.

## Folder layout

```
code_upto_3.5/
├── colab.ipynb          ← upload this to Colab to run all experiments (all code is embedded)
├── COLAB_GUIDE.md       ← how to run it on Google Colab Pro (Chinese)
├── REVIEW_NOTES_zh.md   ← review results, changes, run order, open points (Chinese)
├── QA_PREP_zh.md        ← questions to prepare for the presentation (Chinese)
├── README.md
├── proposal_v2.md       ← proposal (English)
├── proposal_v2_zh.md    ← proposal (Chinese)
└── utility/             ← the source code; only needed to read or change the code
    ├── proxy.py, calibrate_lambda.py, run.py, analyze.py, bench_greedy.py
    ├── el2n.py, dynamic.py   ← Sections 3.5 and 3.4
    ├── selftest.py      ← checks the selection code against a slow reference (no GPU, seconds)
    ├── make_colab.py    ← rebuilds ../colab.ipynb from the .py files
    ├── requirements.txt
    └── fcs/             ← shared library
```

**To run the experiments you only need `colab.ipynb`; see [COLAB_GUIDE.md](COLAB_GUIDE.md).**
The notebook writes the code from `utility/` onto the Colab machine by itself.

## What the code in `utility/` does

Pipeline: train a proxy → set the λ grid → select subsets and train on them → summarize.

| File | Step | What it does |
|---|---|---|
| `proxy.py` | 1 | Trains the proxy ResNet-18 on the 45k pool (60 epochs by default; `--epochs 10 --tag e10` / `--epochs 20 --tag e20` for the short proxies). Records forgetting events and saves features to `work/proxy/`. Every method needs these. |
| `calibrate_lambda.py` | 2 | No training: overlap of the FL + λ subsets with the FL and top-k subsets, so the λ grid spans "mostly FL" to "mostly top-k"; `--save` writes `work/lambdas.json`. |
| `run.py` | 3 | Selects each subset and trains ResNet-18 on it for 200 epochs. Phases: `A` (choose λ and direction, 1 seed), `B` (final, 3 seeds), `ablation` (early scores), `cheap` (short proxies), `keep` (pre-filter keep ratio), `window` (middle-window pre-filter), `full` (all 45k images, the upper bound), `mid` / `midfinal` (Section 3.3), `el2n` (Section 3.5), `concave` (concave bonus), `weights` (CRAIG-style weighted loss). Resumable: one JSON per finished run in `work/results/`, finished runs are skipped. `--seeds 0` runs the multi-seed phases with fewer seeds. |
| `el2n.py` | 3.5 | EL2N scores: three runs stopped after 10 epochs, one forward pass over the pool each. Writes `work/proxy/el2n.npz`. |
| `dynamic.py` | 3.4 | Re-selects the subset every 20 epochs during training: fresh random subsets, or FL + λ·mid on the current model's loss with a rising target difficulty. Results in `work/results_dyn/`. |
| `analyze.py` | 4 | Reads all results: Phase A choices (`choices.json`), `summary.md` with every table (including the extensions and the numbers behind H1–H4), four figures. Run any time. |
| `report_tables.py` | 4 | Writes `work/analysis/tables.tex`: the report's LaTeX tables, filled from the results. |
| `selftest.py` | — | Compares the greedy code with a slow reference written from the definition, and checks submodularity and the λ limits. No GPU or data needed. |
| `bench_greedy.py` | side line | Greedy time and memory vs class size: dense / lazy / stochastic, each with and without the pre-filter. No training. |
| `make_colab.py` | — | Rebuilds `../colab.ipynb` from the `.py` files. Run it after editing any code. |
| `fcs/data.py` | lib | CIFAR-10 held on the GPU, with GPU augmentation (faster than a DataLoader on Colab's 2 CPU cores) |
| `fcs/model.py` | lib | ResNet-18, CIFAR variant (3×3 stem, no max-pool) |
| `fcs/train.py` | lib | Training loops (AMP, cosine LR): fixed subset with forgetting-event tracking, and re-selection during training |
| `fcs/select.py` | lib | **Core algorithms**: forgetting rank, FL greedy with the λ bonus (easy / hard / mid, modular or concave), pre-filter, random, top-k, coverage weights |
| `fcs/configs.py` | lib | Experiment grid per phase; picks λ and direction from Phase A |
| `fcs/utils.py` | lib | Seeds, atomic file writes, run claims (so two sessions never run the same experiment) |

After changing any `.py` file, run `cd utility && python make_colab.py` and upload the new
`colab.ipynb`. New selection methods go in `fcs/select.py`, new phases in `fcs/configs.py` and `run.py`.

## Methods

| Method key | What it selects per class |
|---|---|
| `random` | Uniform random sample |
| `fl` | Greedy facility location (coverage only) |
| `topk_hard` / `topk_easy` | Highest / lowest forgetting ranks |
| `full` | Everything (reference) |
| `combined_<dir>_lam<λ>` | Greedy FL + λ · bonus (hard: rank, easy: 1 − rank). `<dir>` = `mid<m>` rewards examples near rank m: bonus 1 − \|rank − m\| |
| `combined_<dir>_lam<λ>_sqrt` | The same with a concave bonus, λ · sqrt(mean bonus), as in CAL-SDS2 |
| `topk_mid<m>` | The examples whose rank is closest to m |
| `prefilter_<dir>[_keep<r>]` | Keep the hardest / easiest (or, for `mid<m>`, closest to m) share r (default 40%) as candidates, then FL greedy over them; coverage is measured over the whole class |
| `dyn_random`, `dyn_mid`, `dyn_fl` | Subset re-selected during training (`dynamic.py`) |

Score types: `full` (60-epoch forgetting), `early` (its first 10 epochs), `e10` / `e20` (short proxies),
`el2n`. A run key ending in `_w` before the seed used the weighted loss.

Training: ResNet-18 (CIFAR variant), 200 epochs, batch 256, SGD + Nesterov, lr 0.1, cosine schedule,
weight decay 5e-4, AMP. Validation: 5k images held out of the 50k training set; test: the official 10k.

## Running locally (NVIDIA GPU)

```bash
cd utility
pip install -r requirements.txt    # install the CUDA build of PyTorch from pytorch.org first
python proxy.py --work-dir work
python calibrate_lambda.py --work-dir work            # look at the table, then:
python calibrate_lambda.py --work-dir work --save
python run.py --phase A --work-dir work
python run.py --phase B --work-dir work
python run.py --phase ablation --work-dir work
python proxy.py --work-dir work --epochs 10 --tag e10
python proxy.py --work-dir work --epochs 20 --tag e20
python run.py --phase cheap --work-dir work
python run.py --phase keep --work-dir work
python run.py --phase window --work-dir work
python run.py --phase full --work-dir work
python run.py --phase mid --work-dir work             # Section 3.3
python run.py --phase midfinal --work-dir work
python el2n.py --work-dir work                        # Section 3.5
python run.py --phase el2n --work-dir work
python dynamic.py --work-dir work                     # Section 3.4
python run.py --phase concave --work-dir work
python run.py --phase weights --work-dir work
python bench_greedy.py --work-dir work
python analyze.py --work-dir work
```

`python selftest.py` checks the selection code in a few seconds on any machine.
