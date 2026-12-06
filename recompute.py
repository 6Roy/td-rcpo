"""Reproduce the three custom tables, six public scores, and paired OOD intervals."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
data = root / "results/final_suite"

def read(path):
    return json.loads(path.read_text())

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, path = line.split("  ", 1)
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path

bench = read(data / "public_geneval/benchmark.json")
final = read(data / "completed.json")
paired = read(data / "paired_bootstrap.json")
groups = defaultdict(dict)
with (data / "per_prompt_metrics.csv").open() as f:
    for r in csv.DictReader(f):
        groups[r["split"],r["arm"]][r["id"]] = r

for arm, summary in bench["metrics"].items():
    task = defaultdict(list)
    for line in (data / "public_geneval" / arm / "scores.jsonl").open():
        r = json.loads(line)
        task[r["tag"]].append(r["correct"])
    for k, values in task.items():
        close(np.mean(values), summary[k])
    close(np.mean([np.mean(v) for v in task.values()]), summary["overall"])
    assert sum(map(len, task.values())) == summary["n_images"]

for (split, arm), rows in groups.items():
    target = final["metrics"][split][arm]
    for k in target:
        if k != "n_images":
            close(np.mean([float(r[k]) for r in rows.values()]), target[k])

for split, comparisons in paired["comparisons"].items():
    ids = [json.loads(x)["id"] for x in (root / "src/dataset/hard_counting" / (split+".jsonl")).open()]
    index = np.random.default_rng(paired["seed"]).integers(len(ids),size=(paired["resamples"],len(ids)))
    for arm, measurements in comparisons.items():
        for k, ref in measurements.items():
            a = groups[split,"e4"]
            b = groups[split,arm]
            diff = np.array([float(a[i][k])-float(b[i][k]) for i in ids])
            close(diff.mean(), ref["delta"])
            close(np.quantile(diff[index].mean(axis=1),[.025,.975]),ref["ci95"])

for split in ("test_comp_ood","test_count_ood"):
    meta = {r["id"]:r for r in map(json.loads,(root/"src/dataset/hard_counting"/(split+".jsonl")).open())}
    path = data / "e4/eval/step_400" / split / "paired-detectors.jsonl"
    boxes, goals = [], []
    for r in map(json.loads,path.open()):
        boxes.append([len(group) for group in r["geneval_boxes"]])
        goals.append(meta[r["id"]]["counts"])
    boxes,goals = np.array(boxes),np.array(goals)
    print(split,"E4",len(boxes),"both categories detected",int((boxes>0).all(axis=1).sum()),
          "both categories under target",int((boxes<goals).all(axis=1).sum()),
          "mean detections",boxes.sum(axis=1).mean(),"mean requested",goals.sum(axis=1).mean())
print("Verified all public aggregates, custom split means, and paired OOD intervals.")
