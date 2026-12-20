#!/usr/bin/env python3
"""
make_eval_sample.py -- a quick-to-score slice of the held-out split.

    python make_eval_sample.py data_full/heldout_test.csv

Scoring all ~32k held-out rows one LLM call at a time takes hours on CPU, and a
random few hundred rows usually contains no Worms at all.  This keeps up to
PER_CLASS rows of every attack_cat (all of them for the rare classes), so every
class's recall/precision is actually measured.  Because the classes come out
near-equal, read macro F1 and the per-class rows from it; overall accuracy on
this file does not reflect a realistic traffic mix.
"""

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 42
PER_CLASS = 150

src = Path(sys.argv[1] if len(sys.argv) > 1 else "data_full/heldout_test.csv")
with src.open(encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    header, rows = reader.fieldnames, list(reader)

by_cat = defaultdict(list)
for r in rows:
    by_cat[r["attack_cat"].strip()].append(r)

rng = random.Random(SEED)
out = []
for cat in sorted(by_cat):
    group = by_cat[cat]
    out.extend(group if len(group) <= PER_CLASS else rng.sample(group, PER_CLASS))
rng.shuffle(out)

dst = src.with_name(f"heldout_eval_{len(out)}.csv")
with dst.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(out)

for cat in sorted(by_cat):
    print(f"  {cat:<16}{min(len(by_cat[cat]), PER_CLASS):>5}")
print(f"wrote {dst} ({len(out)} rows)")
