"""Check the two G cases in Online Resource 2 against authorized retained inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--records",type=Path,required=True,help="Extracted ESM_2/cases/case_records.json")
parser.add_argument("--benchmark",type=Path,required=True)
parser.add_argument("--manifest",type=Path,required=True)
parser.add_argument("--predictions",type=Path,required=True)
parser.add_argument("--evidence",type=Path,required=True)
args=parser.parse_args()
require(sha(args.records)=="1e5aa3508346d166df5dd317f44b697ff7dc46bbbe160569bc364adf5d9a31e1","Case records SHA-256")
receipt=json.loads(args.records.read_text(encoding="utf8"))
protocol=receipt["protocol"]
labels=protocol["labels"]
require(sha(args.benchmark)==receipt["benchmark_sha256"],"Benchmark SHA-256")
require(sha(args.manifest)==protocol["manifest_sha256"],"Manifest SHA-256")
with ZipFile(args.benchmark) as archive:
    original=archive.read(receipt["reference_member"])
require(hashlib.sha256(original).hexdigest()==receipt["reference_sha256"],"G RDF SHA-256")
root=ElementTree.fromstring(original)
gold=[next(child.text.strip() for child in element if child.tag.rsplit("}",1)[-1]=="relation")
      for element in root.iter() if element.tag.rsplit("}",1)[-1]=="Cell"]
with args.manifest.open(encoding="utf-8-sig",newline="") as stream:
    manifest={int(r["row_id"]):r for r in csv.DictReader(stream) if r["role"] in {"train","development"}}
for kind,case in receipt["cases"].items():
    row=manifest[case["row_id"]]
    require(int(row["outer"])==case["fold"] and int(row["cell_index"])==case["cell_index"],"Query identity")
    require(gold[case["cell_index"]]==case["reference"]==protocol["gold"],"Reference relation")
    for arm in ("Q24","QS48"):
        item=case["sources"][arm]
        path=args.predictions/item["file"]
        require(sha(path)==item["sha256"],f"{arm} original prediction SHA-256")
        with np.load(path,allow_pickle=False) as data:
            ix=np.flatnonzero(data["rows"]==case["row_id"])
            require(len(ix)==1,"Unique prediction row")
            probabilities=data["probabilities"][int(ix[0])]
        np.testing.assert_array_equal(probabilities,case["probabilities"][arm])
        require(labels[int(probabilities.argmax())]==case[arm],f"{arm} predicted label")
    require([case["Q24"],case["QS48"]]==protocol[kind],"Fixed transition")
    require(sha(args.evidence)==case["cache_sha256"],"Evidence cache SHA-256")
    with np.load(args.evidence,allow_pickle=False) as data:
        fit_count=int(data["fit_count"])
        cache_rows=data["rows"]
        ix=np.flatnonzero(cache_rows==case["row_id"])
        require(len(ix)==1 and int(ix[0])>=fit_count,"Evaluation-side cache row")
        at=int(ix[0])
        fit_index={int(f):n for n,f in enumerate(cache_rows[:fit_count])}
        degree=data["degree"][at]
        raw=data["raw"][at]
        fit_y=data["fit_y"]
    for j,side in enumerate(case["sides"]):
        counts=np.zeros(4,int)
        for fact in side["fit_cells"]:
            row_id=fact["row_id"]
            retained=manifest[row_id]
            require(int(retained["cell_index"])==fact["cell_index"],"Fit Cell identity")
            require(int(retained["outer"])!=case["fold"] and retained["group"]!=row["group"],"Fit-scope and fact-group separation")
            label=labels.index(gold[fact["cell_index"]])
            require(label==fit_y[fit_index[row_id]],"Global fit label")
            counts[label]+=1
        np.testing.assert_array_equal(counts,side["type_counts"])
        require(int(degree[j])==int(counts.sum()),"Side degree")
        for a,beta in enumerate(("1","5","10")):
            start=12*j+4*a
            expected=side["Q_and_S_by_beta"][beta]
            np.testing.assert_allclose(raw[start:start+4],expected["Q"],rtol=3e-6,atol=2e-8)
            np.testing.assert_allclose(raw[24+start:28+start],expected["S"],rtol=3e-6,atol=2e-8)
    print(f"{kind}: row {case['row_id']}, fold {case['fold']}, prediction and admissible evidence verified")
