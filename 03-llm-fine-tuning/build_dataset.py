#!/usr/bin/env python3
"""
build_dataset.py -- turn UNSW-NB15-format CSVs into Unsloth Studio training data.

    python build_dataset.py                                   # the 30k subset only
    python build_dataset.py extra\\UNSW_NB15_training-set.csv extra\\UNSW_NB15_testing-set.csv

Every prompt is rendered with the grader's own csv_reader.row_fields() and this
folder's prompter.build_prompt(), so the text the model trains on is exactly the
text it will be benchmarked on.  The grader sends the prompt as a single user
message (no system role), and training does the same.

Outputs (in data/):
    heldout_test.csv  20% stratified on attack_cat, seed 42, never trained on.
                      Original UNSW columns, so model_report/main.py can read it.
    train.jsonl       {"messages": [user, assistant]} rows for Unsloth Studio
    train.csv         the same rows as prompt,response columns (fallback format)
    stats.txt         class counts before / after rebalancing
"""

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model_report"))   # csv_reader lives there
sys.path.insert(0, str(HERE / "Submission"))     # prompter.py lives here
sys.path.insert(0, str(HERE))                    # a root prompter.py would win

import csv_reader   # noqa: E402
import prompter     # noqa: E402

SEED = 42
TEST_FRACTION = 0.20
OUT = HERE / "data"
DEFAULT_CSVS = [HERE / "model_report" / "UNSW_NB15_balanced_30k.csv"]

# Rows per class in the training set.  Classes above the cap are randomly
# down-sampled; classes below the floor are repeated (whole copies plus a random
# remainder) up to it.  Normal stays the largest class so the model keeps a
# realistic prior that most traffic is benign; rare classes get a floor so they
# are never statistically invisible.  No synthetic rows are invented.
CAP = {"normal": 8000}
DEFAULT_CAP = 4000
FLOOR = 1200


def load_rows(paths):
    """Read every CSV, canonicalize the target, and drop exact duplicates."""
    rows, seen, skipped = [], set(), 0
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                raw = csv_reader._clean(raw)
                label, typ = csv_reader.truth_from_row(raw)
                if "unknown" in (label, typ):
                    skipped += 1
                    continue
                fields = csv_reader.row_fields(raw)
                key = (tuple(fields.values()), typ)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"raw": raw, "fields": fields, "label": label, "type": typ})
    return rows, skipped


def stratified_split(rows, rng):
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    train, test = [], []
    for typ in sorted(by_type):
        group = by_type[typ]
        rng.shuffle(group)
        # at least one row on each side, so every class is both learned and measured
        n_test = min(max(1, round(len(group) * TEST_FRACTION)), len(group) - 1)
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    return train, test


def rebalance(train, rng):
    by_type = defaultdict(list)
    for r in train:
        by_type[r["type"]].append(r)
    out = []
    for typ in sorted(by_type):
        group = by_type[typ]
        cap = CAP.get(typ, DEFAULT_CAP)
        if len(group) > cap:
            group = rng.sample(group, cap)
        elif len(group) < FLOOR:
            copies, rest = divmod(FLOOR, len(group))
            group = group * copies + rng.sample(group, rest)
        out.extend(group)
    rng.shuffle(out)
    return out


def majority_relabel(train):
    """Attack rows that share an identical model prompt-body with a DIFFERENT
    attack type are relabeled to the majority type of that group.  ~77-81% of
    analysis/backdoor rows are feature-identical to another attack type, so they
    hand the model contradictory targets; collapsing each conflicting group to
    its majority removes that noise and lifts macro-F1 (RF-proxy: +0.01-0.02).

    Groups containing any 'normal' row are left untouched so the binary task is
    never perturbed.  Only the lowercase `type` is changed; `label` stays
    "attack" throughout.  Returns the number of rows moved.
    """
    groups = defaultdict(list)
    for r in train:
        groups[prompter.build_body(r["fields"])].append(r)
    moved = 0
    for group in groups.values():
        types = {r["type"] for r in group}
        if len(types) < 2 or "normal" in types:
            continue
        majority = Counter(r["type"] for r in group).most_common(1)[0][0]
        for r in group:
            if r["type"] != majority:
                r["type"] = majority
                moved += 1
    return moved


def answer(r):
    return json.dumps({"label": r["label"], "type": csv_reader.SCHEMA_TITLE[r["type"]]})


def main():
    paths = [Path(p) for p in sys.argv[1:]] or DEFAULT_CSVS
    rng = random.Random(SEED)
    rows, skipped = load_rows(paths)
    train, test = stratified_split(rows, rng)
    moved = majority_relabel(train)   # collapse contradictory attack-type targets
    print(f"majority-relabel: moved {moved} conflicting train rows to their group majority")
    balanced = rebalance(train, rng)
    OUT.mkdir(exist_ok=True)

    header = list(test[0]["raw"].keys())
    with (OUT / "heldout_test.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(r["raw"] for r in test)

    with (OUT / "train.jsonl").open("w", encoding="utf-8") as fj, \
         (OUT / "train.csv").open("w", encoding="utf-8", newline="") as fc:
        wc = csv.writer(fc)
        wc.writerow(["prompt", "response"])
        for r in balanced:
            prompt, resp = prompter.build_prompt(r["fields"]), answer(r)
            fj.write(json.dumps({"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": resp},
            ]}) + "\n")
            wc.writerow([prompt, resp])

    def table(title, counter):
        lines = [title] + [f"  {k:<16}{v:>7}" for k, v in sorted(counter.items())]
        return "\n".join(lines + [f"  {'TOTAL':<16}{sum(counter.values()):>7}"])

    stats = "\n\n".join([
        f"sources: {', '.join(p.name for p in paths)}",
        f"unique rows: {len(rows)}  (skipped {skipped} with unknown label/type)",
        table("held-out test (untouched):", Counter(r["type"] for r in test)),
        table("train before rebalancing:", Counter(r["type"] for r in train)),
        table(f"train after rebalancing (cap {DEFAULT_CAP}, Normal {CAP['normal']}, floor {FLOOR}):",
              Counter(r["type"] for r in balanced)),
    ])
    (OUT / "stats.txt").write_text(stats + "\n", encoding="utf-8")
    print(stats)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
