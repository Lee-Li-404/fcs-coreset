"""Mean and standard deviation of test accuracy per configuration, from results.csv.

    python summarize.py            # everything
    python summarize.py 4 b0.1     # proxy 4, runs whose name starts with b0.1
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

proxy = sys.argv[1] if len(sys.argv) > 1 else None
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
groups = defaultdict(list)
with open(Path(__file__).with_name("results.csv")) as f:
    for r in csv.DictReader(f):
        if (proxy is None or r["proxy"] == proxy) and r["run"].startswith(prefix):
            groups[(r["proxy"], r["run"])].append(float(r["test_acc"]))
for (p, run), acc in sorted(groups.items()):
    sd = st.stdev(acc) if len(acc) > 1 else 0.0
    print(f"proxy {p}  {run:58s} n={len(acc)}  {st.mean(acc):6.2f} +- {sd:4.2f}")
