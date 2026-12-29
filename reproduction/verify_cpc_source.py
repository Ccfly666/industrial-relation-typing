"""Check the archived CPC 2 to SITC 4 source table without exporting records."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

SOURCE_SHA256 = "1f114ab025c3b708df2858d6dfd4db05f3850710b2b4f3936e476782eafb6514"
EXCLUDED_SOURCES = {"41320", "38250"}
FIELDNAMES = ["CPC2code", "CPC2part", "SITC4code", "SITC4part"]
LABELS = {"00": "=", "10": ">", "01": "<", "11": "~"}


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source bytes differ from the archived UN correspondence")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDNAMES:
            raise ValueError("Unexpected CPC–SITC schema")
        original = list(reader)
    kept = [r for r in original if r["CPC2code"] not in EXCLUDED_SOURCES]
    keys = {(r["CPC2code"], r["SITC4code"]) for r in kept}
    if (len(original), len(kept), len(keys)) != (3324, 3320, 3320):
        raise ValueError("Dataset or distinct-pair count differs")
    source = Counter(s for s, _ in keys)
    target = Counter(t for _, t in keys)
    supports = Counter()
    section4 = Counter()
    for r in kept:
        flags = r["CPC2part"] + r["SITC4part"]
        s, t = r["CPC2code"], r["SITC4code"]
        if flags != f"{int(source[s] > 1)}{int(target[t] > 1)}":
            raise ValueError("Full-pool degree audit does not agree with the supplied flags")
        label = LABELS[flags]
        supports[label] += 1
        if s.startswith("4"):
            section4[label] += 1
    overall = [supports[label] for label in "=><~"]
    subset = [section4[label] for label in "=><~"]
    if overall != [598, 2177, 253, 292] or subset != [215, 849, 38, 74]:
        raise ValueError("Class supports differ")
    print(f"PASS: 3,324 supplied pairs, 3,320 retained; (=, >, <, ~) = {overall}.")
    print(f"CPC section 4: 1,176 retained; supports = {subset}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="Authorized local CPCv2_SITCr4.txt")
    verify(parser.parse_args().table)
