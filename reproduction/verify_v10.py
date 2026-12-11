"""Check the public V10 tables and the complete comparison index."""
import csv
from collections import Counter
from hashlib import file_digest
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, mean
import json

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v10"
SOURCES = (
    "original54_interval_verification.csv",
    "controlled_budget_intervals.csv",
    "expanded160/intervals.csv",
    "v92/s24/intervals.csv",
)


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify_files():
    hashes = rows("sha256.csv")
    listed_files = [row["file"] for row in hashes]
    indexed_files = [row["file"] for row in rows("index.csv")]
    actual_files = {
        path.relative_to(RESULTS).as_posix()
        for path in RESULTS.rglob("*")
        if path.is_file()
    } - {"index.csv", "sha256.csv"}
    for declared in (listed_files, indexed_files):
        require(len(declared) == len(set(declared)), "Repeated file entries")
        require(set(declared) == actual_files, "File coverage differs from the public index")
    for row in hashes:
        with (RESULTS / row["file"]).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        require(digest == row["sha256"], f"SHA-256 mismatch: {row['file']}")
    return len(hashes)


def comparison_key(name, row):
    contrast = row["comparison"] if "comparison" in row else f"{row['candidate']}-{row['reference']}"
    return name, row["task"], row["family"], contrast


def close(actual, expected, key, quantity):
    require(isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-13), f"{quantity} mismatch: {key}")


def verify_comparisons():
    original = rows("All_110_Comparisons.csv")
    current = rows("All_114_Comparisons.csv")
    require(len(original) == 110 and len(current) == 114 and current[:110] == original,
            "Original comparison rows differ")
    families = Counter(row["family"] for row in current)
    require(len(families) == 11, "Number of comparison families differs")
    table_keys = [comparison_key(row["file"], row) for row in current]
    source_rows = [(comparison_key(path, row), row) for path in SOURCES for row in rows(path)]
    require(len(table_keys) == len(set(table_keys)) == len(source_rows),
            "Repeated or missing comparison rows")
    source = dict(source_rows)
    require(set(table_keys) == source.keys(), "Index and source comparison identities differ")

    for key, row in zip(table_keys, current):
        matching = source[key]
        family_size = families[row["family"]]
        require(int(matching["family_size"]) == int(row["family_size"]) == family_size,
                f"Family size mismatch: {key}")
        for bound in ("estimate", "lo", "hi"):
            close(float(row[bound]), float(matching[bound]), key, bound)
        require(matching["status"] == "ESTIMATED_ASSUMPTION_CONDITIONAL",
                f"Interval status differs: {key}")
        estimate = float(matching["estimate"])
        variance = float(matching["variance"])
        require(isfinite(variance) and variance >= 0, f"Invalid reported variance: {key}")
        se = sqrt(variance)
        critical = NormalDist().inv_cdf(1 - 0.05 / (2 * family_size))
        halfwidth = se * critical
        close(se, float(matching["se"]), key, "Standard error")
        close(halfwidth, float(matching["halfwidth"]), key, "Half-width")
        close(estimate - halfwidth, float(matching["lo"]), key, "Lower interval endpoint")
        close(estimate + halfwidth, float(matching["hi"]), key, "Upper interval endpoint")
        if "seed_deltas" in matching:
            close(mean(json.loads(matching["seed_deltas"])), estimate, key, "Mean paired delta")

    return len(current), len(families)


if __name__ == "__main__":
    files = verify_files()
    comparisons, families = verify_comparisons()
    print(f"PASS: {files} public result files, {comparisons} comparisons, {families} families.")
    print("Verified source table identities and interval arithmetic from saved aggregate variances.")
