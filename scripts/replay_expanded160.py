"""Replay the 32 expanded-160 contrasts from per-fold operational probabilities."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_stats import influence, interval, structure, variances

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2026111601, 2026111602, 2026111603)
CLUSTERS = ("source", "target", "pair", "fact")


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def dependencies(path):
    data = load(path)
    rows = data["rows"]
    if len(np.unique(rows)) != len(rows) or not np.isin(data["y"], range(4)).all():
        raise ValueError("Invalid query identities or reference labels")
    return data, {int(row): i for i, row in enumerate(rows)}


def predicted_classes(data, lookup, task, arm, seed, directory, expected):
    n = len(lookup)
    pred = np.full(n, -1, dtype=np.int64)
    for fold in range(5):
        name = f"{task}_o{fold}_{arm}_{seed}.npz"
        path = directory / name
        if not path.is_file() and expected is None:
            path = directory / f"{task}_o{fold}_{arm}" / f"seed{seed}" / "prediction.npz"
        if expected is not None:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected[name]:
                    raise ValueError(f"Archive checksum mismatch: {name}")
        archive = load(path)
        try:
            ix = np.array([lookup[int(row)] for row in archive["rows"]])
        except KeyError as exc:
            raise ValueError(f"Unexpected row identity in {path}") from exc
        if len(np.unique(ix)) != len(ix) or np.any(pred[ix] >= 0):
            raise ValueError(f"Duplicate query identity in {path}")
        if np.any(data["fold"][ix] != fold):
            raise ValueError(f"Outer fold mismatch in {path}")
        prob = archive["probabilities"]
        if (prob.shape != (len(ix), 4) or not np.isfinite(prob).all()
                or np.any(prob < 0) or np.max(np.abs(prob.sum(1) - 1)) >= 1e-6):
            raise ValueError(f"Invalid operational probabilities in {path}")
        pred[ix] = prob.argmax(1)
    if np.any(pred < 0):
        raise ValueError(f"Incomplete OOF predictions: {task} {arm} {seed}")
    return pred


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies", type=Path, required=True,
                        help="Directory containing E.npz, C.npz, U.npz, G.npz as needed.")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="Task prediction directories, in --tasks order, or one shared directory.")
    parser.add_argument("--tasks", nargs="+", choices=list("ECUG"), default=list("ECUG"))
    parser.add_argument("--archived", action="store_true",
                        help="Require the 480 archived prediction hashes for the selected tasks.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or len(args.predictions) not in (1, len(args.tasks)):
        parser.error("Specify unique tasks and one shared prediction directory or one per task.")

    config = json.loads((ROOT / "configs/expanded160.json").read_text(encoding="utf-8"))
    families = config["comparison_families"]
    arms = sorted({arm for group in families.values() for pair in group["comparisons"]
                   for arm in pair})
    expected = None
    if args.archived:
        with (ROOT / "manifests/expanded160_prediction_hashes.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            expected = {r["file"]: r["sha256"] for r in csv.DictReader(stream)}
    intervals, paired, diagnostics = [], [], []
    for i, task in enumerate(args.tasks):
        directory = args.predictions[i] if len(args.predictions) > 1 else args.predictions[0]
        data, lookup = dependencies(args.dependencies / f"{task}.npz")
        y = data["y"]
        scores, effects, correct = {}, {}, {}
        for arm in arms:
            for seed in SEEDS:
                key = arm, seed
                classes = predicted_classes(data, lookup, task, arm, seed, directory, expected)
                scores[key], effects[key] = influence(y, classes)
                correct[key] = classes == y
        for family, group in families.items():
            width = group["family_size"]
            for candidate, reference in group["comparisons"]:
                keys = dict(task=task, family=family, candidate=candidate, reference=reference)
                changes, contrast = [], []
                for seed in SEEDS:
                    a, b = (candidate, seed), (reference, seed)
                    delta = float(scores[a] - scores[b])
                    changes.append(delta)
                    contrast.append(effects[a] - effects[b])
                    repair = int((correct[a] & ~correct[b]).sum())
                    harm = int((~correct[a] & correct[b]).sum())
                    paired.append(dict(**keys, seed=seed, delta=delta, repair=repair,
                                       harm=harm, net=repair - harm))
                psi = np.mean(contrast, axis=0)
                estimate = float(np.mean(changes))
                band = interval(estimate, variances(psi, data)["two_way"], .05 / width)
                intervals.append(dict(**keys, estimate=estimate, seed_deltas=json.dumps(changes),
                                      family_size=width, **band))
                for cluster in CLUSTERS:
                    diag = structure(data[cluster], psi)
                    diag["size_quantiles"] = json.dumps(diag["size_quantiles"].tolist())
                    diagnostics.append(dict(**keys, cluster=cluster, **diag))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("intervals", intervals), ("paired_deltas", paired),
                       ("cluster_diagnostics", diagnostics)]:
        write_csv(args.out / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
