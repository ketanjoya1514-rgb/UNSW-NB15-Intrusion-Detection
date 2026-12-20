"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

What this module writes: ioc_report.json in output_dir, one JSON array with one entry per DROP or DENY packet, in the
simplified STIX-like format of the README (verdict + bundle of a network-traffic and an indicator object). Ports are
integers 0-65535 (hexadecimal such as 0x000b converted) or "-" when the column is "-" or not a valid port (such as
0x20205321). Severity follows the README table: deny -> high; drop Exploits/Backdoor/Shellcode/Worms -> high;
Fuzzers/Generic -> medium; Analysis/Reconnaissance/Normal -> low. Deny entries always have category null.
Drop summaries (20-80 words) are built from a template, no model, in the three graded parts: the record facts
(protocol, ports, service, packets and bytes each way, duration, send rate, internal/external direction), then
"Likely impact:" for the predicted category and "Next step:" with a concrete action naming the hosts. Deny summaries
name the policy and the matched port.

generateIOCReport.py - Task: IOC report

Generate the IOC report from the results of policy checking and both classifications.
The required report format is described in the assignment README, under "IOC report format".
Write one .json file holding a JSON array, with one entry per DROP or DENY packet.

main.py calls generate_report() once, after all three stages, with `results`:
one row per packet, sorted by packet_id, with these columns:

    packet_id                        0..N-1 in input-file order
    <all original input columns>     (no `label`, `attack_cat` or `verdict`)
    policy_decision                  "DENY" / "ALLOW"
    violated_policy, policy_reason   ";"-separated, "" if none
    binary_pred                      0 / 1   (missing if the stage skipped the packet)
    binary_confidence                [0, 1] or NaN
    binary_action                    "PERMIT" / "DROP" / ""
    attack_cat_pred                  attack category (missing if skipped)
    multiclass_confidence            [0, 1] or NaN
    multiclass_action                "PERMIT" / "DROP" / ""
    final_action                     "DENY" / "PERMIT" / "DROP"

`context` is the shared dictionary built by main.py and warmUp.py.

Run this module on its own to check that your report can be read by the grader. 
It runs your whole pipeline through main.py, exactly as grading does, then checks every entry of the report against the required format (the same rules as grading) and checks that the report agrees with your own predictions.csv.
This is not a grade on the quality of your report: the IOC report quality is graded only on the portal.
    
    python generateIOCReport.py --input labelled.csv --policies policy.yaml --output reportCheck
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

# Folder of your submission. Trained models are saved here, next to the template files.
# Load this task's model files by their uploaded names, e.g. MODELS_DIR / "abc123_generateIOCReport_llm.gguf".
# If your approach uses trained models, see the rules in warmUp.py.
SUBMISSION_DIR = Path(__file__).parent
MODELS_DIR = SUBMISSION_DIR

REPORT_NAME = "ioc_report.json"
NO_PORT = "-"

# Severity of a DROP entry by category (README table). Every DENY entry is "high".
DROP_SEVERITY = {
    "Exploits": "high", "Backdoor": "high", "Shellcode": "high", "Worms": "high",
    "Fuzzers": "medium", "Generic": "medium",
    "Analysis": "low", "Reconnaissance": "low", "Normal": "low",
}

def severity_for(verdict: str, category) -> str:
    """README severity table."""
    if verdict == "deny":
        return "high"
    return DROP_SEVERITY.get(category, "low")


def as_port(value):
    """Port column value -> int (decimal, hexadecimal such as 0x000b, or 80.0), or "-" when there is no port."""
    text = str(value).strip().lower()
    if not text or text == NO_PORT:
        return NO_PORT
    try:
        port = int(text, 16) if text.startswith("0x") else int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return NO_PORT
        if not math.isfinite(number) or number != int(number):
            return NO_PORT
        port = int(number)
    return port if 0 <= port <= 65535 else NO_PORT


def _text(value) -> str:
    """Cell value -> stripped string ("" for missing values)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _category(value):
    """attack_cat_pred -> category for the report; None (JSON null) when the packet was never classified."""
    text = _text(value)
    if not text:
        return None
    return "Backdoor" if text == "Backdoors" else text


def _policy_lookup(context: dict) -> dict:
    """policy_id -> rule, from the rules that checkPolicy.load_policies() put in context["policies"]."""
    policies = context.get("policies") if isinstance(context, dict) else None
    if isinstance(policies, str):
        import checkPolicy
        policies = checkPolicy.parse_policy_text(policies)
    lookup = {}
    for rule in policies or []:
        if isinstance(rule, dict) and "policy_id" in rule:
            lookup[str(rule["policy_id"])] = rule
    return lookup


def _port_in(port, rule) -> bool:
    return isinstance(port, int) and any(low <= port <= high for low, high in rule.get("ranges", []))


def deny_summary(policy_rule: str, rules: dict, protocol: str, src_port, dst_port, reason: str) -> str:
    """E.g. "Denied by POL-2: Internet Relay Chat (IRC) is not allowed. TCP traffic to port 6667." """
    parts = []
    for policy_id in [p for p in policy_rule.split(";") if p]:
        rule = rules.get(policy_id)
        if rule is None:
            parts.append(f"Denied by {policy_id}.")
            continue
        if _port_in(dst_port, rule):
            where = f"to port {dst_port}"
        elif _port_in(src_port, rule):
            where = f"from port {src_port}"
        else:
            where = "on a forbidden port"
        description = rule.get("description", "").rstrip(".")
        parts.append(f"Denied by {policy_id}: {description}. {protocol.upper()} traffic {where}.")
    if not parts:
        parts.append(f"Denied by policy: {reason or 'policy violation'}.")
    return " ".join(parts)


MAX_SUMMARY_WORDS = 80  # README: drop summaries must be 20 to 80 words; only the first 80 are read

# Likely impact and analyst next step per category, written as "Likely impact: ... Next step: ..." (README grading:
# facts, impact and next step are scored in three equal parts; the impact must fit the category and the next step must
# be a clear action, not a description). {src}/{dst} are the source and destination IPs, {svc} the service.
CATEGORY_ADVICE = {
    "Exploits": ("code execution or unauthorized access on {dst} through a flaw in its {svc}.",
                 "block {src} and check {dst} for signs of compromise."),
    "Generic": ("data disclosure, if the attack breaks the encryption or protocol of the {svc} on {dst}.",
                "block {src} and review the logs of {dst} for repeated attempts."),
    "Fuzzers": ("denial of service, since malformed input can crash the {svc} on {dst} or expose flaws in it.",
                "rate-limit or block {src} and check {dst} for crashes and errors."),
    "Reconnaissance": ("mapping the network for a later attack, as the attacker learns which services {dst} exposes.",
                       "block {src} at the firewall and check the logs for other probes from it."),
    "Analysis": ("mapping the network for a later attack through scanning or probing of {dst}.",
                 "block {src} at the firewall and review its other traffic to {dst}."),
    "Backdoor": ("unauthorized remote access, as {inside} may already be compromised and controlled from {outside}.",
                 "isolate {inside} for investigation and block {outside}."),
    "Shellcode": ("code execution, as the payload could give the attacker a shell on {dst}.",
                  "isolate {dst}, check its running processes and block {src}."),
    "Worms": ("spreading to other hosts, as the worm could infect {dst} and move on from it.",
              "isolate {src} and scan {dst} and nearby hosts for infection."),
    "Normal": ("unauthorized access if this is a stealthy attack on {dst}, though it may be a false positive.",
               "confirm the flow with the owner of {src} and block it if it is not expected."),
}
_PRIVATE_NETS = None


def _is_internal(ip: str) -> bool:
    """RFC 1918 private address (10/8, 172.16/12, 192.168/16)."""
    global _PRIVATE_NETS
    import ipaddress
    if _PRIVATE_NETS is None:
        _PRIVATE_NETS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(address in net for net in _PRIVATE_NETS if net.version == address.version)


def _number(value):
    """Cell value -> finite float, or None."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _count(value) -> str:
    return f"{int(round(value)):,}"


def drop_summary(category, protocol: str, src_ip: str, src_port, dst_ip: str, dst_port, p_attack, row: dict) -> str:
    """20-80 words: why (record facts: protocol, ports, service, packets, bytes, duration, rate, direction), likely impact,
    and next step. E.g. "Dropped as Exploits (attack probability 0.97): a TCP flow from 192.0.2.50:13968 to
    172.16.1.77:80 (http), 12 packets/870 bytes sent and 30 packets/33,764 bytes returned in 0.423 s (15,099 bit/s), from
    an external source to an internal host. Likely impact: code execution or unauthorized access on ... Next step:
    block 192.0.2.50 and check ..." """
    proto = protocol.upper() or "IP"
    service = _text(row.get("service"))
    has_service = service not in ("", "-")
    svc = f"{service} service" if has_service else "service"
    where = f" ({service})" if has_service else ("" if dst_port == NO_PORT else " (service not identified)")
    confidence = f" (attack probability {p_attack:.2f})" if isinstance(p_attack, float) and not math.isnan(p_attack) else ""

    sbytes, dbytes = _number(row.get("sbytes")), _number(row.get("dbytes"))
    spkts, dpkts = _number(row.get("Spkts")), _number(row.get("Dpkts"))
    dur, sload = _number(row.get("dur")), _number(row.get("Sload"))
    facts = []
    if sbytes is not None:
        facts.append(f"{_count(spkts)} packets/{_count(sbytes)} bytes sent" if spkts is not None else f"{_count(sbytes)} bytes sent")
        if dbytes is not None:
            facts.append("no reply" if dbytes == 0 else
                         (f"{_count(dpkts)} packets/{_count(dbytes)} bytes returned" if dpkts is not None else f"{_count(dbytes)} bytes returned"))
    size = " and ".join(facts)
    if dur is not None:
        took = "under 1 ms" if dur < 0.001 else f"{dur:.3f} s"
        size += f" in {took}" if size else f"lasting {took}"
    if sload is not None and sload > 0:
        size += f" ({_count(sload)} bit/s)"
    src_inside, dst_inside = _is_internal(src_ip), _is_internal(dst_ip)
    direction = (f"{'an internal' if src_inside else 'an external'} source to "
                 f"{'an internal' if dst_inside else 'an external'} host")

    impact, action = CATEGORY_ADVICE.get(category, ("malicious traffic towards {dst}.", "block {src} and review {dst}."))
    src_name, dst_name = src_ip or "the source", dst_ip or "the destination"
    # The host to isolate is the internal one: the source when traffic goes from inside to outside.
    inside, outside = (src_name, dst_name) if src_inside and not dst_inside else (dst_name, src_name)
    fill = {"src": src_name, "dst": dst_name, "svc": svc, "inside": inside, "outside": outside}
    def endpoint(ip, port):
        return f"{ip}:{port}" if port != NO_PORT else f"{ip} (no valid port)"

    tail = f"Likely impact: {impact.format(**fill)} Next step: {action.format(**fill)}"

    def build(conf: str, facts_text: str) -> str:
        return (f"Dropped as {category}{conf}: a {proto} flow from {endpoint(src_ip, src_port)} to "
                f"{endpoint(dst_ip, dst_port)}{where}, "
                f"{facts_text + ', ' if facts_text else ''}from {direction}. {tail}")

    # Only the first 80 words are read, so never let the impact or next step fall past word 80: drop the least
    # important facts first (the confidence, then the rate) instead of truncating the end.
    rate_free = size.split(" (")[0] if " (" in size else size
    for text in (build(confidence, size), build("", size), build("", rate_free)):
        if len(text.split()) <= MAX_SUMMARY_WORDS:
            return text
    return " ".join(text.split()[:MAX_SUMMARY_WORDS])


def build_entries(results: pd.DataFrame, context: dict) -> list[dict]:
    """One report entry per DROP or DENY packet, in packet_id order."""
    flagged = results[results["final_action"].isin(["DROP", "DENY"])]
    rules = _policy_lookup(context)

    def column(name, default=""):
        return flagged[name].tolist() if name in flagged.columns else [default] * len(flagged)

    fact_names = ("service", "sbytes", "dbytes", "Spkts", "Dpkts", "dur", "Sload")  # record facts cited in drop summaries
    facts = zip(*(column(name, None) for name in fact_names))

    entries = []
    for (packet_id, final_action, src_ip, dst_ip, sport, dsport, proto, timestamp, category_pred, violated, reason,
         binary_pred, binary_conf, fact_values) in zip(
            column("packet_id"), column("final_action"), column("srcip"), column("dstip"), column("sport"),
            column("dsport"), column("proto"), column("timestamp"), column("attack_cat_pred", None),
            column("violated_policy"), column("policy_reason"), column("binary_pred", None),
            column("binary_confidence", float("nan")), facts):
        verdict = str(final_action).lower()
        src_port, dst_port = as_port(sport), as_port(dsport)
        protocol = _text(proto)
        category = _category(category_pred)
        if verdict == "deny":
            category = None  # README: a deny entry never carries a category, even if the packet was classified
            policy_rule = _text(violated) or None
            summary = deny_summary(policy_rule or "", rules, protocol, src_port, dst_port, _text(reason))
            if policy_rule is None:  # cannot happen (DENY always has a policy), but keep the entry valid
                policy_rule = "POL-0"
        else:
            policy_rule = None
            if category is None:
                category = "Normal"
            p_attack = float("nan")
            if binary_pred is not None and not (isinstance(binary_conf, float) and math.isnan(binary_conf)):
                try:
                    p_attack = float(binary_conf) if int(binary_pred) == 1 else 1.0 - float(binary_conf)
                except (TypeError, ValueError):
                    p_attack = float("nan")
            summary = drop_summary(category, protocol, _text(src_ip), src_port, _text(dst_ip), dst_port, p_attack,
                                   dict(zip(fact_names, fact_values)))
        entries.append({
            "verdict": verdict,
            "stix": {
                "type": "bundle",
                "objects": [
                    {
                        "type": "network-traffic",
                        "src_ip": _text(src_ip),
                        "dst_ip": _text(dst_ip),
                        "src_port": src_port,
                        "dst_port": dst_port,
                        "protocol": protocol,
                        "timestamp": _text(timestamp),
                        "packet_index": int(packet_id),
                    },
                    {
                        "type": "indicator",
                        "category": category,
                        "policy_rule": policy_rule,
                        "severity": severity_for(verdict, category),
                        "summary": summary,
                    },
                ],
            },
        })
    return entries


def generate_report(results: pd.DataFrame, output_dir: Path, context: dict) -> list[Path]:
    """Write the IOC report into output_dir and return the paths of the files written."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = build_entries(results, context)
    path = output_dir / REPORT_NAME
    # No indent: json's fast C encoder is only used without indentation. One entry per line keeps the file readable.
    text = "[\n" + ",\n".join(json.dumps(entry, allow_nan=False) for entry in entries) + "\n]\n" if entries else "[]\n"
    path.write_text(text, encoding="utf-8")
    written: list[Path] = [path]
    return written


if __name__ == "__main__":
    import ipaddress
    import json
    import re
    import sys

    import main
    import multiClassClassification

    parser = argparse.ArgumentParser(description="Run your pipeline and check that the IOC report it writes is well formed")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--policies", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    # The format rules grading applies to every entry.
    ENTRY_KEYS = {"verdict", "stix"}
    TRAFFIC_KEYS = {"type", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "packet_index"}
    INDICATOR_KEYS = {"type", "category", "policy_rule", "severity", "summary"}
    TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
    POLICY_RULE_PATTERN = re.compile(r"^POL-\d+(;POL-\d+)*$")
    CATEGORIES = set(multiClassClassification.ATTACK_CATEGORIES) | {"Backdoors"}
    NO_PORT = "-"
    DROP_SEVERITY = {"Exploits": "high", "Backdoor": "high", "Shellcode": "high", "Worms": "high",
                     "Fuzzers": "medium", "Generic": "medium", "Analysis": "low", "Reconnaissance": "low", "Normal": "low"}
    SHOWN_PROBLEMS = 5

    def as_port(value):
        """A port column value as an int from 0 to 65535 (decimal, hexadecimal such as 0x000b, or 80.0), or "-" otherwise.

        "-" and any value that is not a whole number from 0 to 65535 after conversion (such as 0x20205321) mean "no port".
        """
        text = str(value).strip()
        try:
            number = int(text, 0)
        except ValueError:
            try:
                parsed = float(text)
            except ValueError:
                return NO_PORT
            if not parsed.is_integer():
                return NO_PORT
            number = int(parsed)
        return number if 0 <= number <= 65535 else NO_PORT

    def packet_key(timestamp, src_ip, src_port, dst_ip, dst_port, protocol):
        values = (timestamp, src_ip, as_port(src_port), dst_ip, as_port(dst_port), protocol)
        return tuple(str(value).strip().lower() for value in values)

    def is_ip(value):
        try:
            ipaddress.ip_address(value)
            return True
        except ValueError:
            return False

    def is_port(value):
        return type(value) is int and 0 <= value <= 65535

    def entry_problem(entry, no_port_keys):
        """The first format problem in one entry, or None if it is valid.

        no_port_keys holds the packets whose sport or dsport is "-" or not a valid port: only there may a port be the string "-".
        """
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            return "entry must have exactly the keys verdict and stix"
        if entry["verdict"] not in ("drop", "deny"):
            return f"verdict must be 'drop' or 'deny', got {entry['verdict']!r}"
        stix = entry["stix"]
        if not isinstance(stix, dict) or set(stix) != {"type", "objects"} or stix["type"] != "bundle":
            return "stix must be a bundle with the keys type and objects"
        objects = stix["objects"]
        if not isinstance(objects, list) or len(objects) != 2:
            return "stix.objects must hold one network-traffic and one indicator object"
        traffic, indicator = objects
        if not isinstance(traffic, dict) or set(traffic) != TRAFFIC_KEYS or traffic["type"] != "network-traffic":
            return f"first object must be network-traffic with the keys {sorted(TRAFFIC_KEYS)}"
        if not is_ip(traffic["src_ip"]) or not is_ip(traffic["dst_ip"]):
            return "src_ip and dst_ip must be IP addresses"
        for name in ("src_port", "dst_port"):
            if traffic[name] == NO_PORT:
                key = packet_key(traffic["timestamp"], traffic["src_ip"], traffic["src_port"], traffic["dst_ip"], traffic["dst_port"], traffic["protocol"])
                if key not in no_port_keys:
                    return f'{name} may be "-" only for a packet whose {"sport" if name == "src_port" else "dsport"} column is - or not a valid port'
            elif not is_port(traffic[name]):
                return f'{name} must be an integer from 0 to 65535, or "-" when the column is - or not a valid port'
        if not isinstance(traffic["protocol"], str) or not traffic["protocol"]:
            return "protocol must be a non-empty string"
        if not isinstance(traffic["timestamp"], str) or not TIMESTAMP_PATTERN.match(traffic["timestamp"]):
            return "timestamp must look like 2026-10-27T00:11:34.227Z"
        if type(traffic["packet_index"]) is not int or traffic["packet_index"] < 0:
            return "packet_index must be a non-negative integer"
        if not isinstance(indicator, dict) or set(indicator) != INDICATOR_KEYS or indicator["type"] != "indicator":
            return f"second object must be indicator with the keys {sorted(INDICATOR_KEYS)}"
        category, rule = indicator["category"], indicator["policy_rule"]
        # A drop entry names the attack category; a deny entry has none, because the policy alone denied the packet.
        if entry["verdict"] == "deny":
            if category is not None:
                return f"category of a deny entry must be null (a denied packet carries no category), got {category!r}"
        elif category not in CATEGORIES:
            return f"category of a drop entry must be Normal or an attack category, got {category!r}"
        if rule is not None and not (isinstance(rule, str) and POLICY_RULE_PATTERN.match(rule)):
            return f"policy_rule must be null or look like POL-1, got {rule!r}"
        if indicator["severity"] not in ("low", "medium", "high"):
            return f"severity must be low, medium or high, got {indicator['severity']!r}"
        if not isinstance(indicator["summary"], str) or not indicator["summary"].strip():
            return "summary must be a non-empty string"
        if entry["verdict"] == "deny" and rule is None:
            return "a deny entry must name its policy_rule"
        if entry["verdict"] == "drop" and rule is not None:
            return "a drop entry must have a null policy_rule"
        return None

    def same_category(name):
        return "Backdoor" if name == "Backdoors" else name

    def expected_severity(verdict, category):
        return "high" if verdict == "deny" else DROP_SEVERITY.get(category, "low")

    def rule_set(rule):
        return frozenset(str(rule).split(";")) if rule else frozenset()

    def show(title, problems, total):
        """One line per check: how many entries pass, and the first few that do not."""
        print(f"{title:<28} {total - len(problems)} of {total} correct")
        for problem in problems[:SHOWN_PROBLEMS]:
            print(f"    {problem}")
        if len(problems) > SHOWN_PROBLEMS:
            print(f"    ... and {len(problems) - SHOWN_PROBLEMS} more")

    # 1. Your whole pipeline, run exactly as grading runs it.
    exit_code = main.main(["--input", str(args.input), "--policies", str(args.policies), "--output", str(args.output)])
    if exit_code:
        sys.exit(exit_code)
    metadata = json.loads((args.output / "run_metadata.json").read_text(encoding="utf-8"))
    # Like grading: the first .json path generate_report() returned, else any other .json file in the output folder.
    candidates = [Path(path) for path in metadata.get("report_files", [])] + sorted(args.output.glob("*.json"))
    report_paths = [path for path in candidates if path.suffix.lower() == ".json" and path.name != "run_metadata.json" and path.is_file()]
    if not report_paths:
        sys.exit("\nNo IOC report: generate_report() must write a .json file to output_dir and return its path. An unreadable report scores zero.")
    report_path = report_paths[0]
    print(f"\nChecking {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        sys.exit(f"The report is not valid JSON ({error}). An IOC report that cannot be parsed scores zero.")
    if not isinstance(report, list) or not report:
        sys.exit("The report must be a non-empty JSON array of entries.")

    packets = main.load_packets(args.input)
    no_port_keys = {
        packet_key(row["timestamp"], row["srcip"], row["sport"], row["dstip"], row["dsport"], row["proto"])
        for row in packets.to_dict("records")
        if as_port(row["sport"]) == NO_PORT or as_port(row["dsport"]) == NO_PORT
    }

    # 2. Format, with the same rules as grading.
    print("\nFormat (the same rules as grading):")
    problems = [f"entry {position}: {problem}" for position, entry in enumerate(report) if (problem := entry_problem(entry, no_port_keys))]
    show("valid entries", problems, len(report))
    valid = [entry for entry in report if entry_problem(entry, no_port_keys) is None]

    # 3. Against your own predictions.csv: one entry per DROP or DENY packet, with fields that follow from your results.
    predictions = pd.read_csv(args.output / "predictions.csv", keep_default_na=False)
    flagged = predictions[predictions["final_action"].isin(["DROP", "DENY"])]
    by_index = {}
    for entry in valid:
        by_index.setdefault(entry["stix"]["objects"][0]["packet_index"], entry)
    print(f"\nAgainst your own predictions.csv ({len(flagged)} DROP or DENY packets):")
    listed = set(by_index)
    expected_ids = set(flagged["packet_id"].astype(int))
    missing, extra = sorted(expected_ids - listed), sorted(listed - expected_ids)
    listing = [f"packet_id {pid}: no valid entry" for pid in missing] + [f"packet_index {pid}: listed, but this packet is PERMIT" for pid in extra]
    print(f"{'entries listed':<28} {len(expected_ids & listed)} of {len(expected_ids)} DROP/DENY packets ({len(extra)} extra)")
    for problem in listing[:SHOWN_PROBLEMS]:
        print(f"    {problem}")
    checks = {"verdict": [], "category": [], "policy_rule": [], "severity": [], "packet fields": []}
    matched = 0
    for row in flagged.to_dict("records"):
        pid = int(row["packet_id"])
        entry = by_index.get(pid)
        if entry is None:
            continue
        matched += 1
        traffic, indicator = entry["stix"]["objects"]
        verdict = row["final_action"].lower()
        if entry["verdict"] != verdict:
            checks["verdict"].append(f"packet_id {pid}: verdict {entry['verdict']!r}, but final_action is {row['final_action']}")
        predicted = same_category(row["attack_cat_pred"]) if row["attack_cat_pred"] != "" else None
        category = indicator["category"]
        # The category is the predicted attack category on a drop entry. A deny entry's is always null, which the format
        # check above already requires.
        if verdict == "deny":
            pass
        elif predicted is None:
            checks["category"].append(f"packet_id {pid}: category {category!r}, but the packet was not classified")
        elif same_category(category) != predicted:
            checks["category"].append(f"packet_id {pid}: category {category!r}, but attack_cat_pred is {predicted!r}")
        wanted_rule = rule_set(row["violated_policy"]) if verdict == "deny" else frozenset()
        if rule_set(indicator["policy_rule"]) != wanted_rule:
            checks["policy_rule"].append(f"packet_id {pid}: policy_rule {indicator['policy_rule']!r}, but violated_policy is {row['violated_policy']!r}")
        if indicator["severity"] != expected_severity(entry["verdict"], same_category(category)):
            checks["severity"].append(f"packet_id {pid}: severity {indicator['severity']!r} does not follow the README table for a {entry['verdict']} {category} entry")
        packet = packets.iloc[pid]
        fields = {"src_ip": str(packet["srcip"]), "dst_ip": str(packet["dstip"]), "protocol": str(packet["proto"]), "timestamp": str(packet["timestamp"])}
        wrong = [name for name, value in fields.items() if str(traffic[name]) != value.strip()]
        wrong += [name for name, column in (("src_port", "sport"), ("dst_port", "dsport")) if traffic[name] != as_port(packet[column])]
        if wrong:
            checks["packet fields"].append(f"packet_id {pid}: {', '.join(wrong)} do not match the input row")
    for title, found in checks.items():
        show(title, found, matched)
    print("\nThis check is not a grade on the quality of your IOC report: it shows only that the report is well formed and "
          "consistent with your own predictions. The IOC report is graded only on the portal.")
