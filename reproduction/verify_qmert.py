"""Verify the Q-MERT V13.3 public aggregate records and optionally the author OR2 ZIP."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev
from zipfile import ZipFile

import verify_v10

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v13.3"
OR2_SHA256 = "3450fc3be1669cce5e0eea804b0a364ece8deac7a31fb3b63953d63a8dd65ff0"
INDEX = "All_127_Comparisons.csv"
HISTORICAL = "All_114_Comparisons.csv"
S4 = "V11/main/AB_S4_PAIRED_CONTRASTS.csv"
CPC = "V11/cpc_sitc/paired_contrasts.csv"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y, context):
    require(isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-11),
            f"Value mismatch for {context}: {x} vs {y}")


def verify_files(archive):
    sources = rows("or2_sources.csv")
    by_path = {r["file"]: r["sha256"] for r in sources}
    actual = {p.relative_to(RESULTS).as_posix() for p in RESULTS.rglob("*") if p.is_file()}
    require(len(sources) == len(by_path) and actual == set(by_path) | {INDEX, "or2_sources.csv"},
            "Missing, duplicate or unexpected aggregate files")
    for path, digest in by_path.items():
        require(sha256((RESULTS / path).read_bytes()).hexdigest() == digest, path)
    print(f"PASS: {len(by_path)} OR2 source files match their saved SHA-256 checksums.")
    if archive is None:
        return
    require(sha256(archive.read_bytes()).hexdigest() == OR2_SHA256, "V13.3 OR2 ZIP identity differs")
    with ZipFile(archive) as z:
        index = z.read("sha256.csv").decode("utf-8-sig")
        manifest = list(csv.DictReader(io.StringIO(index)))
        entries = {r["file"]: r["sha256"] for r in manifest}
        require(len(manifest) == len(entries) == len(z.namelist()) - 1 == 154
                and set(z.namelist()) == set(entries) | {"sha256.csv"}, "OR2 inventory differs")
        for path, digest in entries.items():
            require(sha256(z.read(path)).hexdigest() == digest, path)
        require(all(entries.get(path) == digest for path, digest in by_path.items()),
                "The public extracts and full OR2 differ")
    print("PASS: OR2 ZIP identity and all 154 internal files.")


def verify_comparisons():
    verify_v10.verify_files()
    verify_v10.verify_comparisons()
    historic = rows(HISTORICAL)
    require(historic == verify_v10.rows(HISTORICAL), "Historical rows changed")

    expected = []
    paired = {}
    for path in (S4, CPC):
        for record in rows(path):
            is_s4 = path == S4
            task = record["task"] if is_s4 else "CPC-SITC"
            family = "ABR_minus_AB_S4" if is_s4 else "external_" + record["family"]
            comparison = "ABR-(AB+S4)" if is_s4 else (
                f'{record["left"]}-({record["right"]})' if "+" in record["right"]
                else f'{record["left"]}-{record["right"]}'
            )
            estimate = record["estimate"] if is_s4 else record["delta"]
            number = int(record["family_size"])
            var = float(record["variance"])
            require(isfinite(var) and var >= 0, f"Invalid variance for {task}/{comparison}")
            radius = NormalDist().inv_cdf(1 - .05 / (2 * number)) * sqrt(var)
            close(float(estimate) - radius, record["lo"], comparison)
            close(float(estimate) + radius, record["hi"], comparison)
            key = (task, family, "ABR", "AB+S4") if is_s4 else (
                task, family, record["left"], record["right"])
            paired[key] = (estimate, record)
            expected.append(dict(file=path, task=task, family=family, comparison=comparison,
                                 family_size=record["family_size"], estimate=estimate,
                                 lo=record["lo"], hi=record["hi"]))
    index = rows(INDEX)
    require(index == historic + expected and len(index) == 127, "Comparison index differs")
    family_counts = Counter(r["family"] for r in index)
    require(len(family_counts) == 14 and len(paired) == 13, "Family or comparison count differs")
    require(all(family_counts[r["family"]] == int(r["family_size"]) for r in index),
            "A correction family differs")
    require({k: family_counts[k] for k in ("ABR_minus_AB_S4", "external_main", "external_mechanism")}
            == {"ABR_minus_AB_S4": 4, "external_main": 4, "external_mechanism": 5},
            "Post hoc or external family membership differs")
    print("PASS: 127 comparisons, 14 families, 254 endpoints from supplied variances.")
    return historic, paired


def macro(matrix):
    """Rows are true classes; an optional fifth column records invalid predictions."""
    require(len(matrix) == 4 and len({len(row) for row in matrix}) == 1
            and len(matrix[0]) in (4, 5), "Unexpected confusion shape")
    return mean(
        2 * matrix[i][i] / denominator if denominator else 0
        for i in range(4)
        for denominator in [sum(matrix[i]) + sum(r[i] for r in matrix)]
    )


def verify_scores(historic, paired, experiment):
    collected = defaultdict(list)
    records = rows("V11/verification/score_replay.csv")
    require(len(records) == 916, "The aggregate score replay differs")
    for r in records:
        matrix = json.loads(r["confusion"])
        close(sum(map(sum, matrix)), r["n"], r["model"])
        score = macro(matrix)
        close(score, r["macro_f1"], r["model"])
        collected[r["task"], r["group"], r["model"], r["contract"], r["subset"]].append(score)

    def scores(task, group, model, mode="operational", sub="all"):
        return collected[task, group, model, mode, sub]

    if experiment in ("all", "industrial"):
        for r in rows("V11/main/AB_S4_MAIN_RESULTS.csv"):
            cells = scores(r["task"], "main", r["method"])
            require(len(cells) == 3, "Expected three industrial heads")
            close(mean(cells), r["macro_f1_mean"], r["method"])
            close(stdev(cells), r["macro_f1_sd"], r["method"])
        for r in rows("V11/main/STRUCTURAL_RULE_COMPARISON.csv"):
            if r["task"] in "ECUG":
                for model in ("Rule", "Rule_Fallback"):
                    close(mean(scores(r["task"], "structure", model)), r[model], model)
    if experiment in ("all", "modernbert"):
        for r in rows("V11/modernbert/modernbert_results.csv"):
            cells = scores(r["task"], "text", "ModernBERT-" + r["model"], "all")
            require(len(cells) == 1, "Expected one ModernBERT head")
            close(cells[0], r["macro_f1"], r["model"])
    if experiment in ("all", "qwen"):
        for r in rows("V11/qwen/same_sample_metrics.csv"):
            matrix = json.loads(r["confusion"])
            close(sum(map(sum, matrix)), r["total_weight"], r["method"])
            close(macro(matrix), r["macro_f1"], r["method"])
    if experiment in ("all", "cpc"):
        for r in rows("V11/cpc_sitc/main_results.csv"):
            for sub in ("all", "section4"):
                for mode in ("raw", "operational"):
                    cells = scores("CPC-SITC", "external", r["model"], mode, sub)
                    prefix = f"{mode}_{sub}_macro_f1"
                    close(mean(cells), r[prefix + "_mean"], r["model"])
                    if len(cells) > 1:
                        close(stdev(cells), r[prefix + "_sd"], r["model"])

    old = {(r["task"], r["family"], r["comparison"]): r for r in historic}
    intervals = rows("V11/verification/interval_replay.csv")
    require(len(intervals) == 61, "The interval replay differs")
    for r in intervals:
        task, family, left, right = (r[k] for k in ("task", "family", "left", "right"))
        if (task, family, left, right) in paired:
            estimate, reference = paired[task, family, left, right]
        else:
            reference = old[task, family, left + "-" + right]
            estimate = reference["estimate"]
        def group(arm):
            if task == "CPC-SITC":
                return "external"
            return "main" if arm in ("AB", "AB+S4", "ABR", "Full") else "representation"

        effect = mean(scores(task, group(left), left)) - mean(scores(task, group(right), right))
        close(effect, r["estimate"], family)
        close(effect, estimate, family)
        count = int(r["family_size"])
        require(count == int(reference["family_size"]), "The supplied interval family differs")
        radius = NormalDist().inv_cdf(1 - .05 / (2 * count)) * sqrt(float(r["variance"]))
        close(effect - radius, reference["lo"], family)
        close(effect + radius, reference["hi"], family)
        close(reference["lo"], r["lo"], family)
        close(reference["hi"], r["hi"], family)
    print(f"PASS: 916 overlapping score rows, 61 interval replays, {experiment} result-table checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--or2", type=Path, help="Optional authorized local V13.3 ESM_2.zip")
    parser.add_argument("--experiment", choices=("all", "industrial", "modernbert", "qwen", "cpc"),
                        default="all", help="Choose extra result-table checks")
    args = parser.parse_args()
    verify_files(args.or2)
    historical, new = verify_comparisons()
    verify_scores(historical, new, args.experiment)
