
import io
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "UNSW_NB15_balanced_30k.csv"
MODEL_PATH = HERE / "randomForestModel.joblib"
SIZE_LIMIT_MB = 12.0
SEED = 42

NON_FEATURES = ["id", "label", "attack_cat"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # Features are built programmatically: everything except id and the two targets.
    X = df.drop(columns=[c for c in NON_FEATURES if c in df.columns])
    y_bin = df["label"].astype(int)
    y_multi = df["attack_cat"].astype(str).str.strip()
    return df, X, y_bin, y_multi


def explore(df, X):
    print("=" * 70)
    print("DATA EXPLORATION")
    print("=" * 70)
    print(f"Shape: {df.shape}  ->  {X.shape[1]} features")
    print("\nlabel counts:\n", df["label"].value_counts().to_string())
    print("\nattack_cat counts:\n", df["attack_cat"].value_counts().to_string())
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    print("\nCategorical columns / cardinality:\n", X[cat_cols].nunique().to_string())
    print()


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_pipeline(X, **rf_params):
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

   
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=5,
        sparse_output=False,
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", encoder, cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    params = dict(n_estimators=100, max_depth=20, n_jobs=-1, random_state=SEED)
    params.update(rf_params)
    return Pipeline([("preprocess", preprocess), ("rf", RandomForestClassifier(**params))])



COMPRESS = ("lzma", 6)


def sqrt_balanced_weights(y):
    """Gentler than class_weight='balanced': weight = (n / (k * count)) ** 0.5.
    Full 'balanced' gives Worms ~115x the weight of Normal, which pushes many
    Normal rows into Fuzzers; the square root keeps rare classes alive while
    costing far less accuracy on the big classes."""
    counts = pd.Series(y).value_counts()
    return ((len(y) / (len(counts) * counts)) ** 0.5).to_dict()


def model_size_mb(obj, compress=COMPRESS):
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=compress)
    return buf.tell() / 1e6


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def binary_metrics(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def multi_metrics(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "rec": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def fmt(m):
    return "  ".join(f"{k}={v:.4f}" for k, v in m.items())



BINARY_CONFIGS = {
    "B0 depth=10": dict(max_depth=10),
    "B1 depth=20": dict(max_depth=20),
    "B2 depth=25, msl=2": dict(max_depth=25, min_samples_leaf=2),
    "B3 depth=25, msl=1, 150 trees": dict(max_depth=25, n_estimators=150),
    "B4 depth=20, max_features=0.3": dict(max_depth=20, max_features=0.3),
}

MULTI_CONFIGS = {
    
    "M0 baseline depth=20": dict(max_depth=20),
   
    "M1 + class_weight=balanced": dict(max_depth=20, class_weight="balanced"),
   
    "M2 balanced_subsample": dict(max_depth=20, class_weight="balanced_subsample"),
    
    "M3 balanced + msl=2": dict(max_depth=20, class_weight="balanced", min_samples_leaf=2),
    "M4 balanced + msl=3": dict(max_depth=20, class_weight="balanced", min_samples_leaf=3),
    "M5 balanced + msl=2, depth=25": dict(max_depth=25, class_weight="balanced", min_samples_leaf=2),
    "M6 balanced + msl=2, max_features=0.3": dict(
        max_depth=20, class_weight="balanced", min_samples_leaf=2, max_features=0.3
    ),
    
    "M7 sqrt-bal + msl=2, mf=0.5, depth=18, 80 trees": dict(
        max_depth=18, class_weight="sqrt", min_samples_leaf=2, max_features=0.5, n_estimators=80
    ),
}


def resolve_params(params, y):
    params = dict(params)
    if params.get("class_weight") == "sqrt":
        params["class_weight"] = sqrt_balanced_weights(y)
    return params


def run_experiments(X, y_bin, y_multi):
    print("=" * 70)
    print("EXPERIMENTS (80/20 split stratified on attack_cat)")
    print("=" * 70)
    idx_tr, idx_va = train_test_split(
        np.arange(len(X)), test_size=0.2, stratify=y_multi, random_state=SEED
    )
    X_tr, X_va = X.iloc[idx_tr], X.iloc[idx_va]

    rows = []
    print("\n--- Binary (label) ---")
    for name, params in BINARY_CONFIGS.items():
        t = time.time()
        pipe = build_pipeline(X_tr, **params).fit(X_tr, y_bin.iloc[idx_tr])
        m = binary_metrics(y_bin.iloc[idx_va], pipe.predict(X_va))
        size = model_size_mb(pipe)
        print(f"{name:42s} {fmt(m)}  size={size:.2f}MB  ({time.time() - t:.1f}s)")
        rows.append(("binary", name, *m.values(), size))

    print("\n--- Multi-class (attack_cat, macro-averaged) ---")
    best_name, best_f1, best_pipe = None, -1, None
    for name, params in MULTI_CONFIGS.items():
        t = time.time()
        params = resolve_params(params, y_multi.iloc[idx_tr])
        pipe = build_pipeline(X_tr, **params).fit(X_tr, y_multi.iloc[idx_tr])
        pred = pipe.predict(X_va)
        m = multi_metrics(y_multi.iloc[idx_va], pred)
        size = model_size_mb(pipe)
        print(f"{name:42s} {fmt(m)}  size={size:.2f}MB  ({time.time() - t:.1f}s)")
        rows.append(("multi", name, *m.values(), size))
        if name.startswith("M0"):
            print("\n  Per-class report for the baseline (note the weak rare classes):")
            print(classification_report(y_multi.iloc[idx_va], pred, digits=3, zero_division=0))
        if m["f1"] > best_f1:
            best_name, best_f1, best_pipe = name, m["f1"], pipe

    print(f"\nBest multi-class config on validation: {best_name} (macro F1={best_f1:.4f})")
    pred = best_pipe.predict(X_va)
    print(classification_report(y_multi.iloc[idx_va], pred, digits=3, zero_division=0))
    labels = sorted(y_multi.unique())
    cm = pd.DataFrame(
        confusion_matrix(y_multi.iloc[idx_va], pred, labels=labels),
        index=[f"true_{l}" for l in labels],
        columns=[l[:6] for l in labels],
    )
    print("Confusion matrix (rows = true, cols = predicted):")
    print(cm.to_string())

   
    rf = best_pipe.named_steps["rf"]
    names = best_pipe.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    print("\nTop 15 feature importances (impurity-based, biased to one-hot cols):")
    print(imp.head(15).to_string())

    
    print("\npredict_proba on a few single validation rows (binary model B1):")
    bin_pipe = build_pipeline(X_tr, **BINARY_CONFIGS["B1 depth=20"]).fit(X_tr, y_bin.iloc[idx_tr])
    for i in range(5):
        row = X_va.iloc[[i]]
        print(f"  true={y_bin.iloc[idx_va[i]]}  P(normal, attack)={bin_pipe.predict_proba(row)[0].round(3)}")

    table = pd.DataFrame(rows, columns=["task", "config", "acc", "prec", "rec", "f1", "size_mb"])
    table.to_csv(HERE / "experiment_results.csv", index=False)
    print(f"\nExperiment table written to {HERE / 'experiment_results.csv'}")
    print()



FINAL_BINARY_PARAMS = dict(max_depth=20, max_features=0.3, n_estimators=100)
FINAL_MULTI_PARAMS = dict(
    max_depth=18, class_weight="sqrt", min_samples_leaf=2, max_features=0.5, n_estimators=80
)


def train_final(X, y_bin, y_multi):
    print("=" * 70)
    print("FINAL FIT ON ALL DATA")
    print("=" * 70)
    binary_pipeline = build_pipeline(X, **FINAL_BINARY_PARAMS).fit(X, y_bin)
    multi_params = resolve_params(FINAL_MULTI_PARAMS, y_multi)
    multiclass_pipeline = build_pipeline(X, **multi_params).fit(X, y_multi)

    joblib.dump(
        {
            "binaryModel": binary_pipeline,
            "multiclassModel": multiclass_pipeline,
        },
        MODEL_PATH,
        compress=COMPRESS,
    )
    size = MODEL_PATH.stat().st_size / 1e6
    print(f"Saved {MODEL_PATH.name}: {size:.2f} MB (limit {SIZE_LIMIT_MB} MB)")
    if size >= SIZE_LIMIT_MB:
        raise SystemExit("Model file is too large - reduce max_depth / n_estimators.")


VERIFY_SNIPPET = r"""
import joblib, pandas as pd
models = joblib.load(r'{model}')
print(sorted(models.keys()))
print(type(models['binaryModel'].steps[-1][1]))
print(type(models['multiclassModel'].steps[-1][1]))
df = pd.read_csv(r'{data}')
raw = df.drop(columns=['id', 'label', 'attack_cat']).head(5)
print(models['binaryModel'].predict(raw))
print(models['multiclassModel'].predict(raw))
# unseen categorical values must not crash
odd = raw.copy(); odd['proto'] = 'never_seen_proto'; odd['service'] = 'weird'; odd['state'] = 'ZZZ'
print(models['binaryModel'].predict(odd), models['multiclassModel'].predict(odd))
"""


def verify():
    print("=" * 70)
    print("VERIFY IN A FRESH INTERPRETER")
    print("=" * 70)
    code = VERIFY_SNIPPET.format(model=MODEL_PATH, data=DATA_PATH)
    subprocess.run([sys.executable, "-c", code], check=True)


def main():
    df, X, y_bin, y_multi = load_data()
    explore(df, X)
    if "--skip-exp" not in sys.argv:
        run_experiments(X, y_bin, y_multi)
    train_final(X, y_bin, y_multi)
    verify()


if __name__ == "__main__":
    main()
