"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/build_extra_test_sets.py - builds a SECOND group of labelled test sets (NOT uploaded) from the official UNSW-NB15
training/testing partitions (Assignment 3 midterm "extra" folder), so the pipeline can be tried on data other than the
course 30k CSV. Output in dev/testsets/:

    extra_normal.csv      10,000 normal records
    extra_attack.csv      10,000 attack records, in the partitions' own category mix (Generic-heavy, DoS removed)
    extra_realistic.csv   10,000 records, 87% normal / 13% attack

The partitions have no srcip/dstip/sport/dsport/timestamp/Stime/Ltime columns, so placeholder values are added
(documentation IP addresses, ports 1024-65535 that match no policy, timestamps one second apart). Their feature
columns are renamed to the raw UNSW-NB15 names used by the course file. No packet breaks a policy, so the verdict is
PERMIT for normal and DROP for attack records.

Note: these records were also used to train the models, so this tests robustness on another mix of traffic,
not accuracy on unseen data.

Usage (from the Final-Project-Assignment-main folder):
    venv312\\Scripts\\python.exe dev\\build_extra_test_sets.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "testsets"
MIDTERM_EXTRA = ROOT.parent / "data"                                # repo-level data/ folder (not committed)
SOURCES = [MIDTERM_EXTRA / "unsw_train.csv", MIDTERM_EXTRA / "unsw_test.csv"]
COURSE_CSV = ROOT / "UNSW_NB15_final_project_30k.csv"
SEED = 20261128
ROWS = 10000
NORMAL_SHARE = 0.87
RENAME = {"sload": "Sload", "dload": "Dload", "spkts": "Spkts", "dpkts": "Dpkts", "smean": "smeansz", "dmean": "dmeansz",
          "response_body_len": "res_bdy_len", "sjit": "Sjit", "djit": "Djit", "sinpkt": "Sintpkt", "dinpkt": "Dintpkt",
          "label": "Label"}
POLICY_PORTS = {20, 21, 110, 161, 162, 995, 6697, *range(6660, 6670)}


def to_course_format(part: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Rename the partition columns and add placeholder network columns, in the course CSV's column order."""
    out = part.rename(columns=RENAME).reset_index(drop=True)
    n = len(out)
    ports = rng.integers(1024, 65536, size=(n, 2))
    while np.isin(ports, list(POLICY_PORTS)).any():                  # keep every packet clear of the policies
        bad = np.isin(ports, list(POLICY_PORTS))
        ports[bad] = rng.integers(1024, 65536, size=int(bad.sum()))
    start = pd.Timestamp("2026-10-01T00:00:00")
    times = start + pd.to_timedelta(np.arange(n), unit="s")
    out["timestamp"] = times.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    out["srcip"] = [f"192.0.2.{i}" for i in rng.integers(1, 255, n)]
    out["dstip"] = [f"198.51.100.{i}" for i in rng.integers(1, 255, n)]
    out["sport"], out["dsport"] = ports[:, 0].astype(str), ports[:, 1].astype(str)
    out["Stime"] = out["Ltime"] = (times.astype("int64") // 10**9).astype("int64")
    out["attack_cat"] = out["attack_cat"].replace({"Backdoors": "Backdoor"})
    out["verdict"] = np.where(out["Label"].astype(int) == 1, "DROP", "PERMIT")
    columns = pd.read_csv(COURSE_CSV, nrows=0).columns.tolist()
    for c in columns:
        if c not in out.columns:
            out[c] = 0
    out["packet_id"] = np.arange(1, n + 1)
    return out[columns]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    part = pd.concat([pd.read_csv(p, low_memory=False, keep_default_na=False, dtype=str) for p in SOURCES], ignore_index=True)
    part["attack_cat"] = part["attack_cat"].str.strip().replace({"": "Normal"})
    part = part[part["attack_cat"] != "DoS"]
    normal, attack = part[part["attack_cat"] == "Normal"], part[part["attack_cat"] != "Normal"]
    n_normal = int(ROWS * NORMAL_SHARE)
    sets = {
        "extra_normal.csv": normal.sample(ROWS, random_state=SEED),
        "extra_attack.csv": attack.sample(ROWS, random_state=SEED),
        "extra_realistic.csv": pd.concat([normal.sample(n_normal, random_state=SEED + 1),
                                          attack.sample(ROWS - n_normal, random_state=SEED + 1)]).sample(frac=1, random_state=SEED),
    }
    for name, frame in sets.items():
        out = to_course_format(frame, rng)
        out.to_csv(OUT / name, index=False)
        print(f"{name:<20} {len(out):>6} rows  verdicts {out['verdict'].value_counts().to_dict()}  "
              f"categories {out['attack_cat'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
