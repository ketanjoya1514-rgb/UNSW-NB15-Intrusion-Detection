"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

forestModel.py - shared helper module used by binaryClassification.py and multiClassClassification.py.

It does two things, with numpy only (no scikit-learn needed at run time):
  1. Feature preparation: turns the raw UNSW-NB15 packet columns into the numeric feature matrix the models were trained on.
     The preprocessing itself (feature list, category vocabularies for proto/state/service) is stored INSIDE each model
     file, so the model file is self-contained, as the README requires.
  2. Random-forest inference: walks every tree of a forest that was trained with scikit-learn (see dev/train_models.py)
     and exported to a compact JSON file (tree arrays are base64-encoded binary inside the JSON).

The JSON model format (written by dev/train_models.py):
    {
      "format": "practice01-forest-v1",
      "features": [...],                 # numeric input columns, then "<col>__code" for the encoded text columns
      "categorical": {"proto": [...], ...},  # vocabulary of each text column (lower-cased, stripped)
      "classes": [...],                  # output columns of "values"
      "threshold": 0.55,                 # (binary model only) P(attack) needed to DROP
      "roots": [...],                    # index of each tree's root node in the concatenated node arrays
      "max_depth": int,
      "arrays": {name: {"dtype": ..., "shape": [...], "data": base64}}   (loaded as model["node_<name>"])
          feature   int8    split feature of every node, -1 for a leaf
          threshold float32 split threshold (go left when x <= threshold)
          right     int32   right child of an internal node (left child is always node + 1);
                            for a leaf: the row of "values" that holds the leaf's class probabilities
          values    uint16  class probabilities of each leaf, scaled to 0..65535
    }
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Rows handled at once during tree traversal (keeps memory small on big inputs).
CHUNK_ROWS = 20000


def load_forest(path: Path) -> dict:
    """Load a JSON forest model written by dev/train_models.py."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("format") != "practice01-forest-v1":
        raise ValueError(f"{path} is not a practice01 forest model")
    for name, spec in model.pop("arrays").items():
        raw = base64.b64decode(spec["data"])
        # Stored under "node_<name>" so that e.g. the node "threshold" array never replaces the model's decision "threshold".
        model[f"node_{name}"] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
    model["roots"] = np.asarray(model["roots"], dtype=np.int64)
    # Lookup tables for the encoded text columns.
    model["vocab"] = {col: {value: i for i, value in enumerate(values)} for col, values in model["categorical"].items()}
    return model


def _column(packets: pd.DataFrame, name: str):
    """A column by exact name, else by case-insensitive name, else None."""
    if name in packets.columns:
        return packets[name]
    lowered = {str(c).strip().lower(): c for c in packets.columns}
    real = lowered.get(name.lower())
    return packets[real] if real is not None else None


def build_features(packets: pd.DataFrame, model: dict) -> np.ndarray:
    """Feature matrix (float32, rows in packet order) exactly as used during training.

    Numeric columns: any value that is not a number (blank, "-", " ", text) becomes 0, as in training.
    Text columns (proto, state, service): lower-cased and stripped, then mapped to their training code; unseen values -> -1.
    """
    n = len(packets)
    columns = []
    for feature in model["features"]:
        if feature.endswith("__code"):
            source = feature[: -len("__code")]
            col = _column(packets, source)
            if col is None:
                columns.append(np.full(n, -1.0))
                continue
            cleaned = col.astype(str).str.strip().str.lower()
            columns.append(cleaned.map(model["vocab"][source]).fillna(-1).to_numpy(dtype=np.float64))
        else:
            col = _column(packets, feature)
            if col is None:
                columns.append(np.zeros(n))
                continue
            if col.dtype == object or pd.api.types.is_string_dtype(col):
                col = col.astype(str).str.strip()
            values = np.array(pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64, copy=True)
            values[~np.isfinite(values)] = 0.0
            columns.append(values)
    if not columns:
        return np.zeros((n, 0), dtype=np.float32)
    # scikit-learn trees compare float32 features, so do the same here.
    return np.ascontiguousarray(np.column_stack(columns).astype(np.float32))


def _leaf_rows(X: np.ndarray, model: dict) -> np.ndarray:
    """For every (row, tree) pair, the row of model["values"] of the leaf the row lands in. Shape (n_rows, n_trees)."""
    feature, threshold, right, roots = model["node_feature"], model["node_threshold"], model["node_right"], model["roots"]
    n_rows, n_features = X.shape
    n_trees = len(roots)
    flat_x = X.ravel()
    node = np.tile(roots, n_rows)                                  # pair p = row * n_trees + tree
    row_offset = np.repeat(np.arange(n_rows, dtype=np.int64) * n_features, n_trees)
    position = np.arange(n_rows * n_trees, dtype=np.int64)
    leaf_node = np.empty(n_rows * n_trees, dtype=np.int64)
    for _ in range(int(model["max_depth"]) + 2):
        split = feature[node]
        at_leaf = split < 0
        if at_leaf.any():
            leaf_node[position[at_leaf]] = node[at_leaf]
            keep = ~at_leaf
            node, row_offset, position, split = node[keep], row_offset[keep], position[keep], split[keep]
        if position.size == 0:
            break
        go_left = flat_x[row_offset + split] <= threshold[node]
        node = np.where(go_left, node + 1, right[node].astype(np.int64))
    else:
        raise RuntimeError("tree traversal did not finish (corrupt model file?)")
    return right[leaf_node].reshape(n_rows, n_trees)


def predict_proba(X: np.ndarray, model: dict) -> np.ndarray:
    """Average class probabilities over all trees, like scikit-learn's RandomForestClassifier.predict_proba."""
    values = model["node_values"]
    n_classes = values.shape[1]
    out = np.empty((len(X), n_classes), dtype=np.float64)
    for start in range(0, len(X), CHUNK_ROWS):
        part = X[start:start + CHUNK_ROWS]
        leaves = _leaf_rows(part, model)                           # (rows, trees)
        summed = np.zeros((len(part), n_classes), dtype=np.float64)
        for tree in range(leaves.shape[1]):
            summed += values[leaves[:, tree]]
        out[start:start + CHUNK_ROWS] = summed / (65535.0 * leaves.shape[1])
    return out
