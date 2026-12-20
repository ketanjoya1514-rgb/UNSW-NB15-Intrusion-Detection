"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

checkPolicy.py - Task: policy checking

Approach (hand-written rules, no model): policy.yaml is parsed once (PyYAML) into a list of rules. A packet violates a
rule when its proto equals the rule's transport (ignoring case and spaces) AND its sport or dsport is one of the rule's
ports. Ports are parsed the way UNSW-NB15 writes them: decimal ("21"), hexadecimal ("0x0015"), float ("21.0"), with
surrounding spaces; "-" (ARP and a few TCP/UDP rows), any other non-number, and any value outside 0-65535 after
conversion (e.g. 0x20205321) is "no port" and never matches. Policy
ports may be single ports or inclusive ranges such as "6660-6669".

Decide, for every packet, whether it violates any of the given policies.
A violating packet is DENIED, and DENY overrides the classification results.
The policies are provided separately as a document.
Any approach is allowed.

Contract (checked by main.py):
  check_policy(packets, context) returns a DataFrame with exactly one row per
  input packet and these columns:
      packet_id        copied from the input
      policy_decision  "DENY" or "ALLOW"
      violated_policy  id(s) of the violated policies, ";"-separated, "" if none
      policy_reason    short human-readable reason, "" if none

`context` is shared by all modules (see warmUp.py). context["stage_results"] holds the validated outputs of the stages that already ran, keyed by "policy", "binary" and "multiclass".

Run this module on its own (checks the output against the contract above, and prints accuracy, precision, recall and F1 if the CSV has a `verdict` column):
    python checkPolicy.py --input labelled.csv --policies policy.yaml
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Folder of your submission. Trained models are saved here, next to the template files.
# Load this task's model files by their uploaded names, e.g. MODELS_DIR / "abc123_checkPolicy_rf.onnx".
# If your approach uses trained models, see the rules in warmUp.py.
SUBMISSION_DIR = Path(__file__).parent
MODELS_DIR = SUBMISSION_DIR


NO_PORT = -1  # value used for "-" and any other port value that is not a number
RANGE_PATTERN = re.compile(r"^\s*(\S+?)\s*-\s*(\S+)\s*$")  # "6660-6669", "6660 - 6669", "0x1a04-0x1a0d"


def _valid_port(number: int) -> int:
    """README: a value that is not a whole number from 0 to 65535 after conversion (e.g. 0x20205321) means "no port"."""
    return number if 0 <= number <= 65535 else NO_PORT


def parse_port(value) -> int:
    """One port value as an int: 21, "21", " 21 ", "0x0015", "0X15", "21.0" -> 21.
    "-", "", None, text, fractions and values outside 0-65535 (e.g. "0x20205321") -> NO_PORT, so no policy matches them."""
    if value is None or isinstance(value, bool):
        return NO_PORT
    if isinstance(value, (int, np.integer)):
        return _valid_port(int(value))
    text = str(value).strip().lower()
    if not text or text == "-":
        return NO_PORT
    try:
        return _valid_port(int(text, 16) if text.startswith("0x") else int(text))
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return NO_PORT
    return _valid_port(int(number)) if np.isfinite(number) and number == int(number) else NO_PORT


def parse_port_column(column: pd.Series) -> np.ndarray:
    """parse_port() for a whole column, computed once per distinct value (fast on big files)."""
    codes, uniques = pd.factorize(column.astype(str), use_na_sentinel=False)
    lookup = np.fromiter((parse_port(u) for u in uniques), dtype=np.int64, count=len(uniques))
    return lookup[codes]


def _port_ranges(ports) -> list[tuple[int, int]]:
    """Policy ports -> inclusive (low, high) ranges. Accepts 21, "21", "0x15", "6660-6669", "20, 21" and nested lists."""
    if ports is None:
        return []
    if not isinstance(ports, (list, tuple, set)):
        ports = [ports]
    ranges = []
    for entry in ports:
        if isinstance(entry, (list, tuple, set)):
            ranges += _port_ranges(list(entry))
            continue
        for piece in str(entry).split(","):
            match = RANGE_PATTERN.match(piece)
            if match:
                low, high = parse_port(match.group(1)), parse_port(match.group(2))
                if low != NO_PORT and high != NO_PORT:
                    ranges.append((min(low, high), max(low, high)))
                    continue
            port = parse_port(piece)
            if port != NO_PORT:
                ranges.append((port, port))
    return ranges


def _transports(value) -> set[str]:
    """Policy transport -> set of lower-case protocol names. Missing, "any", "all" or "*" -> every protocol ("*")."""
    if value is None:
        return {"*"}
    items = value if isinstance(value, (list, tuple, set)) else re.split(r"[,/|]", str(value))
    names = {str(item).strip().lower() for item in items if str(item).strip()}
    return {"*"} if not names or names & {"any", "all", "*"} else names


def _parse_simple_yaml(text: str) -> list[dict]:
    """Small fallback reader for the policy.yaml layout, used only if PyYAML were not installed."""
    policies, current, in_ports = [], None, False
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].strip()
        if not stripped or stripped == "policies:":
            continue
        if stripped.startswith("- ") and ":" in stripped and not in_ports or stripped.startswith("- policy_id"):
            current, in_ports = {}, False
            policies.append(current)
            stripped = stripped[2:].strip()
        if current is None:
            continue
        if in_ports and stripped.startswith("- "):
            current["ports"].append(stripped[2:].strip().strip("'\""))
            continue
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip().strip("'\"")
        in_ports = key == "ports"
        if in_ports:
            current["ports"] = [v.strip().strip("'\"") for v in value.strip("[]").split(",") if v.strip()]
        else:
            current[key] = value
    return policies


def parse_policy_text(text: str) -> list[dict]:
    """Policy document text -> list of rules (see load_policies)."""
    try:
        import yaml
        document = yaml.safe_load(text)
    except ImportError:
        document = _parse_simple_yaml(text)
    entries = document.get("policies", []) if isinstance(document, dict) else (document or [])
    rules = []
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            continue
        rules.append({
            "policy_id": str(entry.get("policy_id", entry.get("id", f"POL-{number}"))).strip(),
            "description": str(entry.get("policy", entry.get("description", ""))).strip(),
            "transports": _transports(entry.get("transport", entry.get("protocol"))),
            "ranges": _port_ranges(entry.get("ports", entry.get("port"))),
        })
    return rules


def load_policies(policy_path: Path):
    """Read policy.yaml once into a list of rules that check_policy() (and the IOC report) use, e.g.
        {"policy_id": "POL-2", "description": "Internet Relay Chat (IRC) is not allowed",
         "transports": {"tcp"}, "ranges": [(6660, 6669), (6697, 6697)]}
    """
    return parse_policy_text(Path(policy_path).read_text(encoding="utf-8"))


def _in_ranges(ports: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    hit = np.zeros(len(ports), dtype=bool)
    for low, high in ranges:
        hit |= (ports >= low) & (ports <= high)
    return hit & (ports != NO_PORT)


def check_policy(packets: pd.DataFrame, context: dict) -> pd.DataFrame:
    """Return one row per packet saying whether it violates any policy."""
    policies = context["policies"]
    if isinstance(policies, str):  # raw text, if load_policies() was not used to build the context
        policies = parse_policy_text(policies)

    result = pd.DataFrame({
        "packet_id": packets["packet_id"].to_numpy(),
        "policy_decision": "ALLOW",
        "violated_policy": "",
        "policy_reason": "",
    })
    n = len(packets)
    if n == 0 or not policies:
        return result

    proto = packets["proto"].astype(str).str.strip().str.lower().to_numpy() if "proto" in packets else np.full(n, "")
    sport = parse_port_column(packets["sport"]) if "sport" in packets else np.full(n, NO_PORT)
    dsport = parse_port_column(packets["dsport"]) if "dsport" in packets else np.full(n, NO_PORT)

    for rule in policies:
        transport_ok = np.ones(n, dtype=bool) if "*" in rule["transports"] else np.isin(proto, sorted(rule["transports"]))
        if not transport_ok.any() or not rule["ranges"]:
            continue
        to_port = transport_ok & _in_ranges(dsport, rule["ranges"])
        from_port = transport_ok & _in_ranges(sport, rule["ranges"])
        violated = to_port | from_port
        if not violated.any():
            continue
        # Short reason per packet, e.g. "POL-2: Internet Relay Chat (IRC) is not allowed (tcp to port 6667)".
        rows = np.flatnonzero(violated)
        reasons = [
            f"{rule['policy_id']}: {rule['description']} ({proto[i]} {'to port ' + str(dsport[i]) if to_port[i] else 'from port ' + str(sport[i])})"
            for i in rows
        ]
        _flag_rows(result, rows, rule["policy_id"], reasons)
    return result


def _flag_rows(result: pd.DataFrame, rows: np.ndarray, policy_id: str, reasons: list[str]) -> None:
    """Like flag_violation() below, but with its own reason for every packet. Several violations are ";"-separated."""
    decision = result.columns.get_loc("policy_decision")
    violated = result.columns.get_loc("violated_policy")
    reason = result.columns.get_loc("policy_reason")
    result.iloc[rows, decision] = "DENY"
    current_ids = result.iloc[rows, violated].to_numpy(dtype=object)
    current_reasons = result.iloc[rows, reason].to_numpy(dtype=object)
    result.iloc[rows, violated] = [policy_id if c == "" else f"{c};{policy_id}" for c in current_ids]
    result.iloc[rows, reason] = [r if c == "" else f"{c};{r}" for c, r in zip(current_reasons, reasons)]


def flag_violation(result: pd.DataFrame, mask, policy_id: str, reason: str) -> None:
    """Optional helper: mark the packets selected by `mask` (True/False per row, in the same order as `packets`) as DENY under `policy_id`.

    A packet that violates several policies keeps every id and reason, ";"-separated.
    """
    mask = pd.Series(mask).fillna(False).to_numpy(dtype=bool)
    result.loc[mask, "policy_decision"] = "DENY"
    for col, value in (("violated_policy", policy_id), ("policy_reason", reason)):
        current = result.loc[mask, col]
        result.loc[mask, col] = np.where(current == "", value, current + ";" + value)


if __name__ == "__main__":
    import main
    import warmUp

    parser = argparse.ArgumentParser(description="Run policy checking on its own")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--policies", required=True, type=Path)
    args = parser.parse_args()

    def scores(truth, predicted, focus_classes):
        """Precision, recall and F1, averaged over focus_classes, computed as the grader does.

        A 0/0 ratio counts as 0, e.g. precision for a class that is never predicted.
        """
        precisions, recalls, f1s = [], [], []
        for focus in focus_classes:
            true_positives = sum(t == focus and p == focus for t, p in zip(truth, predicted))
            predicted_count = sum(p == focus for p in predicted)
            actual_count = sum(t == focus for t in truth)
            precision = true_positives / predicted_count if predicted_count else 0.0
            recall = true_positives / actual_count if actual_count else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        count = len(focus_classes) or 1
        return sum(precisions) / count, sum(recalls) / count, sum(f1s) / count

    def print_scores(truth, predicted, rows):
        """Print accuracy, then precision, recall and F1 for each (name, focus classes) row."""
        accuracy = sum(t == p for t, p in zip(truth, predicted)) / len(truth) if truth else 0.0
        print(f"accuracy: {accuracy:.4f}")
        for name, focus_classes in rows:
            precision, recall, f1 = scores(truth, predicted, focus_classes)
            print(f"{name:<24} precision {precision:.4f}   recall {recall:.4f}   F1 {f1:.4f}")

    data = pd.read_csv(args.input, low_memory=False)
    data.columns = data.columns.str.strip()
    # A packet should be denied exactly when its verdict is Deny.
    truth = None
    if "verdict" in data.columns:
        truth = ["DENY" if str(value).strip().lower() == "deny" else "ALLOW" for value in data["verdict"]]
    data = data.drop(columns=["label", "Label", "attack_cat", "verdict", "packet_id"], errors="ignore")
    data.insert(0, "packet_id", np.arange(len(data)))
    context = warmUp.warm_up({"policies": load_policies(args.policies)})
    context.setdefault("stage_results", {})
    out = check_policy(data, context)
    # The same check main.py runs: stops with an error if the output breaks the contract.
    out = main.validate_stage_output("policy", out, data["packet_id"])
    print(out["policy_decision"].value_counts().to_string())
    print(out.loc[out["policy_decision"] == "DENY"].head(10).to_string(index=False))
    if truth is not None:
        out = out.sort_values("packet_id")
        print_scores(truth, out["policy_decision"].tolist(), [("ALLOW", ["ALLOW"]), ("DENY", ["DENY"])])
        print("These task scores are for your own diagnosis. Grading scores only each packet's final action.")
