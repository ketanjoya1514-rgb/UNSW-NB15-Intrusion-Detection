"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/train_models.py - offline training script (NOT uploaded; training never happens while the pipeline runs).

Trains the two random forests the pipeline uses and exports each one to a self-contained JSON model file that
forestModel.py can run with numpy alone:
    practice01_binaryClassification_rf.json      Normal (0) vs attack (1)
    practice01_multiClassClassification_rf.json  attack category of a packet already flagged as an attack (8 classes, no DoS)

Training data (all public UNSW-NB15 records, DoS rows removed because DoS is not a category in this project):
    * the course file UNSW_NB15_final_project_30k.csv
    * the official UNSW-NB15 training and testing partitions (unsw_train.csv / unsw_test.csv from the midterm folder),
      whose columns are renamed to the raw UNSW-NB15 names used by the course file.

Must be run with Python 3.12 and the pinned versions from requirements.txt (numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1).

Usage (from the Final-Project-Assignment-main folder, with the venv312 environment):
    venv312\\Scripts\\python.exe dev\\train_models.py
Optional:
    --exclude-csv a.csv b.csv   leave out every training row whose features match a row of these CSVs
                                (used only for an honest "never seen" evaluation; not for the submitted models)
    --out-dir DIR               where to write the model files (default: StudentTemplates)
    --course-only               train on the course 30k CSV only (no official UNSW-NB15 partitions)
    --raw-normal-rows N         also train on the downloaded full UNSW-NB15 flow table: all attack flows + N normal flows
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent                      # Final-Project-Assignment-main
TEMPLATES = ROOT / "StudentTemplates"
sys.path.insert(0, str(TEMPLATES))
import forestModel  # noqa: E402  (same feature code as the pipeline)

COURSE_CSV = ROOT / "UNSW_NB15_final_project_30k.csv"
MIDTERM_EXTRA = ROOT.parent / "data"                                # repo-level data/ folder (not committed)
PARTITION_CSVS = [MIDTERM_EXTRA / "unsw_train.csv", MIDTERM_EXTRA / "unsw_test.csv"]

NETID = "practice01"
SEED = 1514
N_TREES = 20
BINARY_THRESHOLD = 0.55   # chosen by 5-fold cross-validation (see the README notes / report)

# Raw UNSW-NB15 column names (as in the course CSV) used as numeric features.
# Not used: srcip/dstip/timestamp/Stime/Ltime (re-mapped by the course, carry no signal) and sport/dsport
# (absent from the official partitions; ports are used by the policy check instead).
NUMERIC = ["dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss", "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin",
           "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "Sjit", "Djit", "Sintpkt", "Dintpkt",
           "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
           "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm"]
TEXT = ["proto", "state", "service"]
# Official-partition column name -> raw UNSW-NB15 / course column name.
PARTITION_RENAME = {"sload": "Sload", "dload": "Dload", "spkts": "Spkts", "dpkts": "Dpkts", "smean": "smeansz", "dmean": "dmeansz",
                    "response_body_len": "res_bdy_len", "sjit": "Sjit", "djit": "Djit", "sinpkt": "Sintpkt", "dinpkt": "Dintpkt",
                    "label": "Label"}
ATTACKS = ["Generic", "Exploits", "Fuzzers", "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]


def clean_category(values: pd.Series) -> pd.Series:
    cleaned = values.fillna("").astype(str).str.strip()
    return cleaned.replace({"": "Normal", "Backdoors": "Backdoor"})


def load_training_data(course_only: bool = False) -> pd.DataFrame:
    frames = []
    course = pd.read_csv(COURSE_CSV, low_memory=False, keep_default_na=False)
    course.columns = course.columns.str.strip()
    frames.append(course.assign(source="course30k"))
    for path in ([] if course_only else PARTITION_CSVS):
        if path.is_file():
            part = pd.read_csv(path, low_memory=False, keep_default_na=False).rename(columns=PARTITION_RENAME)
            frames.append(part.assign(source=path.stem))
        else:
            raise SystemExit(f"{path} not found: the models are trained with the official UNSW-NB15 partitions")
    data = pd.concat(frames, ignore_index=True)
    data["attack_cat"] = clean_category(data["attack_cat"])
    data = data[data["attack_cat"] != "DoS"].reset_index(drop=True)
    data["Label"] = (data["attack_cat"] != "Normal").astype(int)
    return data


RAW_PARQUET = ROOT.parent / "data" / "UNSW_Flow.parquet"
RAW_RENAME = {"source_ip": "srcip", "destination_ip": "dstip", "source_port": "sport", "destination_port": "dsport",
              "protocol": "proto", "sload": "Sload", "dload": "Dload", "spkts": "Spkts", "dpkts": "Dpkts", "sjit": "Sjit",
              "djit": "Djit", "stime": "Stime", "ltime": "Ltime", "sintpkt": "Sintpkt", "dintpkt": "Dintpkt"}
RAW_CATEGORY = {"normal": "Normal", "exploits": "Exploits", "fuzzers": "Fuzzers", "generic": "Generic",
                "reconnaissance": "Reconnaissance", "worms": "Worms", "shellcode": "Shellcode", "backdoor": "Backdoor",
                "backdoors": "Backdoor", "analysis": "Analysis", "dos": "DoS"}


def load_raw_flows(normal_rows: int) -> pd.DataFrame:
    """Full UNSW-NB15 flow table (downloaded parquet; needs pyarrow): every attack flow, plus a sample of normal flows."""
    raw = pd.read_parquet(RAW_PARQUET).rename(columns=RAW_RENAME)
    raw["attack_cat"] = raw["attack_label"].astype(str).str.strip().str.lower().map(RAW_CATEGORY).fillna("Normal")
    raw = raw[raw["attack_cat"] != "DoS"]
    for col in TEXT:
        raw[col] = raw[col].fillna("-").astype(str)
    normal = raw[raw["attack_cat"] == "Normal"]
    normal = normal.sample(min(normal_rows, len(normal)), random_state=SEED)
    out = pd.concat([raw[raw["attack_cat"] != "Normal"], normal], ignore_index=True)
    out["Label"] = (out["attack_cat"] != "Normal").astype(int)
    return out.assign(source="raw_unsw")[NUMERIC + TEXT + ["attack_cat", "Label", "source"]]


def feature_key(X: np.ndarray) -> pd.Series:
    return pd.Series([row.tobytes() for row in X])


def b64(array: np.ndarray, dtype: str) -> dict:
    array = np.ascontiguousarray(array.astype(dtype))
    return {"dtype": dtype, "shape": list(array.shape), "data": base64.b64encode(array.tobytes()).decode("ascii")}


def export_forest(forest: RandomForestClassifier, meta: dict, path: Path) -> None:
    """Concatenate every tree's arrays into one compact node list and save it as JSON."""
    features, thresholds, rights, values, roots = [], [], [], [], []
    offset, leaf_count, max_depth = 0, 0, 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        n = tree.node_count
        left, right = tree.children_left, tree.children_right
        internal = left != -1
        # forestModel relies on scikit-learn's depth-first layout: the left child of node i is node i + 1.
        assert np.all(left[internal] == np.arange(n)[internal] + 1), "unexpected tree layout"
        leaf_ids = np.flatnonzero(~internal)
        leaf_ordinal = np.full(n, -1, dtype=np.int64)
        leaf_ordinal[leaf_ids] = np.arange(len(leaf_ids)) + leaf_count
        right_out = np.where(internal, right + offset, leaf_ordinal)
        thr = tree.threshold.astype(np.float64)
        # Largest float32 <= threshold: for float32 inputs, x <= thr32 is exactly x <= thr (as scikit-learn does).
        thr32 = thr.astype(np.float32)
        too_big = thr32.astype(np.float64) > thr
        thr32[too_big] = np.nextafter(thr32[too_big], np.float32(-np.inf))
        thr32[~internal] = 0
        leaf_values = tree.value[leaf_ids, 0, :].astype(np.float64)
        leaf_values = leaf_values / leaf_values.sum(axis=1, keepdims=True)
        features.append(np.where(internal, tree.feature, -1))
        thresholds.append(thr32)
        rights.append(right_out)
        values.append(np.rint(leaf_values * 65535))
        roots.append(offset)
        offset += n
        leaf_count += len(leaf_ids)
        max_depth = max(max_depth, tree.max_depth)
    model = {
        "format": "practice01-forest-v1",
        **meta,
        "roots": roots,
        "max_depth": int(max_depth),
        "arrays": {
            "feature": b64(np.concatenate(features), "int8"),
            "threshold": b64(np.concatenate(thresholds), "float32"),
            "right": b64(np.concatenate(rights), "int32"),
            "values": b64(np.concatenate(values), "uint16"),
        },
    }
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    print(f"  wrote {path.name}: {offset} nodes, {leaf_count} leaves, depth {max_depth}, {path.stat().st_size / 1e6:.2f} MB")
    if path.stat().st_size > 12e6:
        raise SystemExit(f"{path.name} is larger than 12 MB: not allowed")


def check_export(forest, path: Path, X: np.ndarray) -> None:
    """The numpy inference must give the same probabilities as scikit-learn."""
    model = forestModel.load_forest(path)
    ours = forestModel.predict_proba(X, model)
    theirs = forest.predict_proba(X)
    diff = np.abs(ours - theirs).max()
    agree = (ours.argmax(1) == theirs.argmax(1)).mean()
    print(f"  check vs scikit-learn on {len(X)} rows: max |diff| {diff:.2e}, same argmax {agree:.6f}")
    if diff > 1e-3:
        raise SystemExit("exported model does not match scikit-learn")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and export the pipeline's models")
    parser.add_argument("--exclude-csv", nargs="*", type=Path, default=[])
    parser.add_argument("--out-dir", type=Path, default=TEMPLATES)
    parser.add_argument("--course-only", action="store_true", help="train on the course 30k CSV only (no official partitions)")
    parser.add_argument("--raw-normal-rows", type=int, default=-1,
                        help="also train on the full UNSW-NB15 flow table (dev/build_unseen_test_sets.py download): "
                             "all its attack flows plus this many normal flows (-1 = do not use it)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = load_training_data(args.course_only)
    if args.raw_normal_rows >= 0:
        data = pd.concat([data, load_raw_flows(args.raw_normal_rows)], ignore_index=True)
    vocab = {col: sorted(set(data[col].astype(str).str.strip().str.lower())) for col in TEXT}
    meta = {"features": NUMERIC + [f"{c}__code" for c in TEXT], "categorical": vocab}
    X = forestModel.build_features(data, forestModel_meta(meta))
    print(f"training rows: {len(data)} ({data['source'].value_counts().to_dict()})")

    if args.exclude_csv:
        excluded = set()
        for path in args.exclude_csv:
            other = pd.read_csv(path, low_memory=False, keep_default_na=False)
            other.columns = other.columns.str.strip()
            excluded |= set(feature_key(forestModel.build_features(other, forestModel_meta(meta))))
        keep = ~feature_key(X).isin(excluded).to_numpy()
        print(f"excluding {int((~keep).sum())} training rows whose features appear in {[str(p) for p in args.exclude_csv]}")
        data, X = data[keep].reset_index(drop=True), X[keep]

    y_binary = data["Label"].to_numpy()
    print(f"binary forest: {len(X)} rows, attack share {y_binary.mean():.3f}")
    binary = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=SEED).fit(X, y_binary)
    binary_path = args.out_dir / f"{NETID}_binaryClassification_rf.json"
    export_forest(binary, {**meta, "classes": [0, 1], "threshold": BINARY_THRESHOLD}, binary_path)
    check_export(binary, binary_path, X[:: max(1, len(X) // 30000)])

    attack = data["attack_cat"] != "Normal"
    Xa, ya = X[attack.to_numpy()], data.loc[attack, "attack_cat"].to_numpy()
    print(f"multiclass forest: {len(Xa)} attack rows, {pd.Series(ya).value_counts().to_dict()}")
    multi = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=SEED).fit(Xa, ya)
    classes = [str(c) for c in multi.classes_]
    assert set(classes) <= set(ATTACKS), classes
    multi_path = args.out_dir / f"{NETID}_multiClassClassification_rf.json"
    export_forest(multi, {**meta, "classes": classes}, multi_path)
    check_export(multi, multi_path, Xa[:: max(1, len(Xa) // 30000)])
    print(f"done in {time.time() - t0:.0f}s")
    return 0


def forestModel_meta(meta: dict) -> dict:
    """The parts of a model that build_features() needs."""
    return {"features": meta["features"], "vocab": {c: {v: i for i, v in enumerate(vals)} for c, vals in meta["categorical"].items()}}


if __name__ == "__main__":
    sys.exit(main())
