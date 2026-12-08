"""Build colab.ipynb: one self-contained notebook that drives pipeline.py on a Colab GPU.

The notebook embeds every .py file of the repo, so it works without cloning. Re-run after
changing any .py file so the notebook matches:

    python make_colab.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CODE_FILES = sorted(str(p.relative_to(HERE)) for p in HERE.rglob("*.py")
                    if p.name != "make_colab.py" and not any(part.startswith((".", "work", "data")) for part in p.parts))
GROUPS = ["main", "mid", "prefilter", "scores", "variants", "extras", "budgets", "trajectory", "dynamic",
          "qualitative", "bench"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text, form=False):
    meta = {"cellView": "form"} if form else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md("""
# Forgetting-aware coverage selection (CS 260D): run everything on Colab

1. Runtime → Change runtime type → **T4 GPU** (or better). Colab Pro is recommended: the full set is
   several days of GPU time, so you will run it over many sessions.
2. Run cells **1–4** once per session (settings, Drive, code, setup). Setup trains the 60-epoch
   proxy the first time (about 12 min on a T4) and is skipped afterwards.
3. Then either tick groups in cell **5** and run it, or run cell **6** to continue the last run
   from where it stopped. Results go to Google Drive, so nothing is lost when a session ends.

Several Colab accounts can share one Drive folder (share `260d/` with each other) and run at the
same time: a claim file stops two sessions from training the same configuration.
""")

code("""
#@title 1. Settings
WORK = "/content/drive/MyDrive/260d/work"  #@param {type:"string"}
DATA = "/content/data"  #@param {type:"string"}
SEEDS = "0 1 2"  #@param {type:"string"}
OPTS = f'--work-dir "{WORK}" --data-dir "{DATA}" --seeds {SEEDS}'
""", form=True)

code("""
#@title 2. Mount Drive, check the GPU, cache CIFAR-10 on Drive
from google.colab import drive
drive.mount("/content/drive")
import os, shutil, torch
os.makedirs(WORK, exist_ok=True)
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
from torchvision.datasets import CIFAR10
CACHE = os.path.join(os.path.dirname(WORK.rstrip("/")), "cifar-10-python.tar.gz")
TAR = os.path.join(DATA, "cifar-10-python.tar.gz")
os.makedirs(DATA, exist_ok=True)
if os.path.exists(CACHE) and not os.path.exists(TAR):
    shutil.copy(CACHE, TAR); print("copied CIFAR-10 archive from Drive")
CIFAR10(DATA, train=True, download=True); CIFAR10(DATA, train=False, download=True)
if not os.path.exists(CACHE):
    shutil.copy(TAR, CACHE); print("saved CIFAR-10 archive to Drive:", CACHE)
""", form=True)

code("""
#@title 3. Write the code to /content/code
FILES = __FILES__
for rel, src in FILES.items():
    path = os.path.join("/content/code", rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(src)
os.chdir("/content/code")
print(len(FILES), "files written to /content/code")
""".replace("__FILES__", repr({f: (HERE / f).read_text() for f in CODE_FILES})), form=True)

code("""
#@title 4. Setup (self-test, 60-epoch proxy, λ grid). Skipped once done.
!python pipeline.py setup {OPTS}
!python pipeline.py list {OPTS}
""", form=True)

md("""
## Run

**Cell 5** runs the ticked groups (or all of them). Groups that a ticked group needs are added
automatically, e.g. `extras` needs `main` and `mid` because it reuses their validation choices.
**Cell 6** continues the last run of cell 5 from where it stopped; use it after a disconnect.

| Group | What it covers | ~T4 hours |
|---|---|---|
| main | Sec 3.1–3.2: Phase A sweep (seed 0) + Phase B (3 seeds): random, FL, top-k, FL + easy/hard, pre-filter | 9 |
| mid | Sec 3.3: FL + mid-difficulty bonus sweep, then best (m, λ) and top-k mid with 3 seeds | 3 |
| prefilter | keep-ratio sweep (20–80%) and middle-window pre-filter | 1.5 |
| scores | Sec 3.5: early forgetting, 10/20-epoch proxies, EL2N | 5 |
| variants | concave bonus, CRAIG-weighted training, full-data reference | 4 |
| extras | equal-compute random, keep 60% (3 seeds), count/loss-only scores, stochastic greedy | 4 |
| budgets | budget sweep 2/5/10/30/50%: best target difficulty m per budget | 15 |
| trajectory | mean loss / loss variance / detrended variance instead of forgetting | 7 |
| dynamic | Sec 3.4: re-selection during training | 1 |
| qualitative | what each method selects: rank histograms, image grids (no training) | 0.1 |
| bench | greedy timing / memory scan | 0.5 |
""")

code("""
#@title 5. Run groups
RUN_ALL = False  #@param {type:"boolean"}
""" + "\n".join(f'{g} = {"True" if g in ("main", "mid") else "False"}  #@param {{type:"boolean"}}' for g in GROUPS) + """
chosen = "all" if RUN_ALL else " ".join(g for g in """ + repr(GROUPS) + """ if globals()[g])
assert chosen, "tick at least one group (or RUN_ALL)"
print("running:", chosen)
!python pipeline.py run {chosen} {OPTS}
""", form=True)

code("""
#@title 6. Continue the last run from where it stopped
!python pipeline.py resume {OPTS}
""", form=True)

code("""
#@title 7. Status: what is done
!python pipeline.py list {OPTS}
""", form=True)

code("""
#@title 8. Tables and figures (safe at any time; uses whatever results exist)
!python pipeline.py run analyze {OPTS}
from IPython.display import Image, Markdown, display
A = os.path.join(WORK, "analysis")
for f in ("summary.md", "extra.md", "qualitative/qualitative.md"):
    p = os.path.join(A, f)
    if os.path.exists(p):
        display(Markdown(open(p).read()))
import glob
for p in sorted(glob.glob(os.path.join(A, "*.png")) + glob.glob(os.path.join(A, "qualitative", "*.png"))):
    print(p); display(Image(p, width=700))
""", form=True)

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
(HERE / "colab.ipynb").write_text(json.dumps(nb, indent=1))
print(f"wrote colab.ipynb with {len(CODE_FILES)} files")
