"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/build_unseen_test_sets.py - builds labelled test sets from the FULL UNSW-NB15 flow table, keeping only records the
models never saw in training (NOT uploaded). Output in dev/testsets/:

    unseen_normal.csv      10,000 normal records
    unseen_attack.csv      10,000 attack records (all attack categories except DoS)
    unseen_realistic.csv   10,000 records, 87% normal / 13% attack

Source: Network-Flows/UNSW_Flow.parquet from the Hugging Face mirror rdpahalavan/UNSW-NB15 (2,059,415 flows of the
original UNSW-NB15 CSV files, with real IPs and ports). Downloaded to ..\\unsw_raw_download\\ (outside the project).

"Unseen": every record whose feature vector (the exact numbers the models use) appears in the training data
(the course 30k CSV or the official partitions) is removed first, then the sets are sampled.

The verdict column follows the README rules: DENY if the packet breaks a policy in policy.yaml (checked with the
pipeline's own checkPolicy rules), else PERMIT for normal and DROP for attack records. To exercise the port formats
like the original UNSW-NB15 CSVs, about 3% of ports are written in hexadecimal (0x....) and missing ports as "-".

Needs pyarrow to read the parquet file (installed in venv312 only; the pipeline itself does not need it).

Usage (from the Final-Project-Assignment-main folder):
    venv312\\Scripts\\python.exe dev\\build_unseen_test_sets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "StudentTemplates"
sys.path.insert(0, str(TEMPLATES))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkPolicy  # noqa: E402
import forestModel  # noqa: E402
import train_models  # noqa: E402

PARQUET = ROOT.parent / "data" / "UNSW_Flow.parquet"
OUT = Path(__file__).resolve().parent / "testsets"
SEED = 2026
ROWS = 10000
NORMAL_SHARE = 0.87
HEX_SHARE = 0.03
CATEGORY = {"normal": "Normal", "exploits": "Exploits", "fuzzers": "Fuzzers", "generic": "Generic",
            "reconnaissance": "Reconnaissance", "worms": "Worms", "shellcode": "Shellcode", "backdoor": "Backdoor",
            "backdoors": "Backdoor", "analysis": "Analysis", "dos": "DoS"}
RENAME = {"source_ip": "srcip", "destination_ip": "dstip", "source_port": "sport", "destination_port": "dsport",
          "protocol": "proto", "sload": "Sload", "dload": "Dload", "spkts": "Spkts", "dpkts": "Dpkts", "sjit": "Sjit",
          "djit": "Djit", "stime": "Stime", "ltime": "Ltime", "sintpkt": "Sintpkt", "dintpkt": "Dintpkt"}


def port_text(values: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Ports as text: missing -> "-", about 3% as 4-digit hexadecimal, the rest as decimal."""
    out = values.astype("Int64").astype(str).replace({"<NA>": "-"})
    numeric = values.notna().to_numpy()
    hexed = numeric & (rng.random(len(values)) < HEX_SHARE)
    out[hexed] = ["0x%04x" % int(v) for v in values[hexed]]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    flows = pd.read_parquet(PARQUET).rename(columns=RENAME)
    flows["attack_cat"] = flows["attack_label"].astype(str).str.strip().str.lower().map(CATEGORY).fillna("Normal")
    flows = flows[flows["attack_cat"] != "DoS"].reset_index(drop=True)
    print(f"raw flows without DoS: {len(flows)}")

    # Remove everything the models were trained on (same feature encoding as the models).
    training = train_models.load_training_data()
    meta = train_models.forestModel_meta({"features": train_models.NUMERIC + [f"{c}__code" for c in train_models.TEXT],
                                          "categorical": {c: sorted(set(training[c].astype(str).str.strip().str.lower()))
                                                          for c in train_models.TEXT}})
    seen = set(train_models.feature_key(forestModel.build_features(training, meta)))
    keys = train_models.feature_key(forestModel.build_features(flows, meta))
    flows = flows[~keys.isin(seen).to_numpy()].reset_index(drop=True)
    print(f"flows never seen in training: {len(flows)}  ({flows['attack_cat'].value_counts().to_dict()})")

    normal, attack = flows[flows["attack_cat"] == "Normal"], flows[flows["attack_cat"] != "Normal"]
    n_normal = int(ROWS * NORMAL_SHARE)
    sets = {
        "unseen_normal.csv": normal.sample(ROWS, random_state=SEED),
        "unseen_attack.csv": attack.sample(min(ROWS, len(attack)), random_state=SEED),
        "unseen_realistic.csv": pd.concat([normal.sample(n_normal, random_state=SEED + 1),
                                           attack.sample(ROWS - n_normal, random_state=SEED + 1)]).sample(frac=1, random_state=SEED),
    }
    columns = pd.read_csv(ROOT / "UNSW_NB15_final_project_30k.csv", nrows=0).columns.tolist()
    policies = checkPolicy.load_policies(ROOT / "policy.yaml")
    for name, frame in sets.items():
        out = frame.reset_index(drop=True).copy()
        out["sport"], out["dsport"] = port_text(out["sport"], rng), port_text(out["dsport"], rng)
        out["timestamp"] = pd.to_datetime(out["Stime"], unit="s").dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        for col in ("service", "state", "proto"):
            out[col] = out[col].fillna("-").astype(str)
        out["Label"] = (out["attack_cat"] != "Normal").astype(int)
        out["packet_id"] = np.arange(len(out))
        denied = checkPolicy.check_policy(out, {"policies": policies})["policy_decision"].to_numpy() == "DENY"
        out["verdict"] = np.where(denied, "DENY", np.where(out["Label"] == 1, "DROP", "PERMIT"))
        out["packet_id"] = np.arange(1, len(out) + 1)
        for c in columns:
            if c not in out.columns:
                out[c] = 0
        out = out[columns]
        out.to_csv(OUT / name, index=False)
        print(f"{name:<22} {len(out):>6} rows  verdicts {out['verdict'].value_counts().to_dict()}")
        if name == "unseen_attack.csv":
            print(f"{'':<22} categories {out['attack_cat'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
