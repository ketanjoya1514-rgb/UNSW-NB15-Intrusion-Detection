"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/build_test_sets.py - builds labelled local test sets (NOT uploaded) in the dataset format
(all feature columns + Label, attack_cat, verdict) into dev/testsets/:

    normal.csv       every normal record (Label 0) of the course 30k CSV (includes normal packets that break a policy -> DENY)
    attack.csv       every attack record (Label 1) of the course 30k CSV
    realistic.csv    10,000 records, about 87% normal / 13% attack (the normal share of the full UNSW-NB15 data set)
    small_*.csv      1,000-row versions of the three sets, for quick runs
    edge_cases.csv   hand-made rows for the tricky formats: hexadecimal / float / padded ports, "-" ports,
                     port-range edges, two policies at once, upper-case proto, blank numeric cells,
                     unknown proto/state/service values, "Backdoors" and space-padded attack_cat values
    empty.csv        header only (0 packets)
    one_row.csv      a single packet

Usage (from the Final-Project-Assignment-main folder):
    venv312\\Scripts\\python.exe dev\\build_test_sets.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "UNSW_NB15_final_project_30k.csv"
OUT = Path(__file__).resolve().parent / "testsets"
SEED = 2026
REALISTIC_ROWS = 10000
REALISTIC_NORMAL_SHARE = 0.87


def save(frame: pd.DataFrame, name: str) -> None:
    frame = frame.reset_index(drop=True)
    frame["packet_id"] = np.arange(1, len(frame) + 1)  # labelled files carry their own 1-based packet_id
    frame.to_csv(OUT / name, index=False)
    print(f"{name:<18} {len(frame):>6} rows  verdicts {frame['verdict'].value_counts().to_dict()}")


def edge_cases(data: pd.DataFrame) -> pd.DataFrame:
    """Rows copied from real records, with the port / proto / value formats changed. The verdict follows the README rules."""
    rng = np.random.default_rng(SEED)
    normal_tcp = data[(data["Label"] == 0) & (data["proto"] == "tcp") & (data["verdict"] == "PERMIT")]
    attack_tcp = data[(data["Label"] == 1) & (data["proto"] == "tcp") & (data["verdict"] == "DROP")]
    normal_udp = data[(data["Label"] == 0) & (data["proto"] == "udp") & (data["verdict"] == "PERMIT")]
    arp = data[data["proto"] == "arp"]

    def pick(pool):
        return pool.iloc[int(rng.integers(len(pool)))].copy()

    rows = []

    def add(base, verdict, **changes):
        row = base.copy()
        for key, value in changes.items():
            row[key] = value
        row["verdict"] = verdict
        rows.append(row)

    ok_normal = lambda r: "PERMIT"   # noqa: E731
    ok_attack = lambda r: "DROP"     # noqa: E731
    # Policy hits in every port format
    add(pick(normal_tcp), "DENY", sport="0x0015", dsport="40000")          # hex source port 21 -> POL-1
    add(pick(normal_tcp), "DENY", sport="51000", dsport="0x1a0b")          # hex 6667 -> POL-2
    add(pick(attack_tcp), "DENY", sport="51001", dsport="0X0014")          # upper-case hex 20 -> POL-1
    add(pick(normal_tcp), "DENY", sport="51002", dsport="6660")            # range start
    add(pick(normal_tcp), "DENY", sport="51003", dsport="6669")            # range end
    add(pick(normal_tcp), "DENY", sport="6697", dsport="51004")            # single port as source
    add(pick(normal_tcp), "DENY", sport="51005", dsport=" 110 ")           # padded -> POL-4
    add(pick(normal_tcp), "DENY", sport="51006", dsport="995.0")           # float text -> POL-4
    add(pick(normal_udp), "DENY", sport="51007", dsport="161")             # UDP -> POL-3
    add(pick(normal_udp), "DENY", sport="0x00a2", dsport="51008")          # hex 162 source -> POL-3
    add(pick(normal_tcp), "DENY", sport="110", dsport="21")                # two policies -> POL-1;POL-4
    add(pick(normal_tcp), "DENY", sport="-", dsport="21")                  # "-" source, policy port destination
    add(pick(normal_tcp), "DENY", proto="TCP", sport="51009", dsport="20")  # upper-case proto
    # Near misses: must NOT be denied
    b = pick(normal_tcp); add(b, ok_normal(b), sport="51010", dsport="6659")   # just below the range
    b = pick(normal_tcp); add(b, ok_normal(b), sport="51011", dsport="6670")   # just above the range
    b = pick(normal_tcp); add(b, ok_normal(b), sport="51012", dsport="161")    # SNMP port but TCP
    b = pick(normal_udp); add(b, ok_normal(b), sport="51013", dsport="21")     # FTP port but UDP
    b = pick(normal_tcp); add(b, ok_normal(b), sport="51014", dsport="0x0016")  # hex 22 (ssh) is allowed
    b = pick(normal_tcp); add(b, ok_normal(b), sport="51015", dsport="2100")   # contains "21" as text only
    for _ in range(3):
        b = pick(arp); add(b, ok_normal(b) if b["Label"] == 0 else ok_attack(b), sport="-", dsport="-")   # ARP, no ports
    b = pick(attack_tcp); add(b, ok_attack(b), sport="-", dsport="-")          # TCP attack with "-" ports
    b = pick(attack_tcp); add(b, ok_attack(b), sport="0x0000", dsport="0x0050")  # hex 0 and 80
    # Odd values in feature columns (must not crash)
    b = pick(normal_tcp); add(b, ok_normal(b), ct_ftp_cmd=" ", is_ftp_login="", ct_flw_http_mthd=" ")
    b = pick(attack_tcp); add(b, ok_attack(b), service="-", state="ZZZ")
    b = pick(normal_udp); add(b, ok_normal(b), proto="brand-new-proto")
    b = pick(attack_tcp); add(b, ok_attack(b), attack_cat=" " + str(b["attack_cat"]) + " ")
    backdoor = data[(data["attack_cat"] == "Backdoor") & (data["verdict"] == "DROP")]
    b = pick(backdoor); add(b, "DROP", attack_cat="Backdoors")
    frame = pd.DataFrame(rows)
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE, low_memory=False, keep_default_na=False, dtype=str)
    data["Label"] = data["Label"].astype(int)
    normal, attack = data[data["Label"] == 0], data[data["Label"] == 1]
    save(normal.copy(), "normal.csv")
    save(attack.copy(), "attack.csv")
    n_normal = int(REALISTIC_ROWS * REALISTIC_NORMAL_SHARE)
    realistic = pd.concat([normal.sample(n_normal, random_state=SEED), attack.sample(REALISTIC_ROWS - n_normal, random_state=SEED)])
    save(realistic.sample(frac=1, random_state=SEED), "realistic.csv")          # shuffled
    save(normal.sample(1000, random_state=SEED), "small_normal.csv")
    save(attack.sample(1000, random_state=SEED), "small_attack.csv")
    save(realistic.sample(1000, random_state=SEED), "small_realistic.csv")
    save(edge_cases(data), "edge_cases.csv")
    save(data.iloc[:0].copy(), "empty.csv")
    save(data.iloc[[1]].copy(), "one_row.csv")


if __name__ == "__main__":
    main()
