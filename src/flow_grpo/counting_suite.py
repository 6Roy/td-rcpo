"""File layout and fixed evaluation cohorts for the 400-step experiment."""

import hashlib
import json
from pathlib import Path


METHODS = {"e1": "flow_grpo", "e2": "gardo", "e3": "uniform_rcpo", "e4": "td_rcpo", "e5": "reversed_td_rcpo"}
ARMS = ("e0", *METHODS)
SPLITS = {"val_id": (100, 4), "test_comp_ood": (200, 2), "test_count_ood": (200, 2)}
STEPS = (100, 200, 300, 400)
ACCURACY = ("count_acc", "rel_acc", "joint_acc")


def load(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prompts(root, split):
    rows = lines(root / "src/dataset/hard_counting" / (split + ".jsonl"))
    assert len({s["id"] for s in rows}) == len(rows) == SPLITS[split][0]
    return rows


def image_run(root, arm, step=400):
    if arm == "e0":
        return root / "results/phase12/e0"
    return root / "results/final_suite" / arm / "eval" / f"step_{step}"


def seeds_for(prompt_id, n):
    return [int(prompt_id[:12], 16) + idx for idx in range(n)]
