"""Build split-disjoint dual-category counting tasks using unordered category pairs."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

PLURALS = dict(apple="apples", orange="oranges", banana="bananas", carrot="carrots",
               dog="dogs", cat="cats", horse="horses", cow="cows", zebra="zebras",
               elephant="elephants", bird="birds", bear="bears", chair="chairs",
               bottle="bottles", cup="cups", bowl="bowls")
PHRASES = {"left": "to the left of", "right": "to the right of", "above": "above", "below": "below"}
INVERSE = {"left": "right", "right": "left", "above": "below", "below": "above"}


def row(key, rng):
    a, b, n, m, rel = key
    if rng.randrange(2):
        a, b, n, m, rel = b, a, m, n, INVERSE[rel]
    return {"id": hashlib.sha256(repr(key).encode()).hexdigest()[:16],
            "prompt": f"{n} {PLURALS[a]} {PHRASES[rel]} {m} {PLURALS[b]}",
            "classes": [a, b], "counts": [n, m], "relation": rel, "tag": "counting",
            "include": [{"class": b, "count": m}, {"class": a, "count": n,
                        "position": [{"left": "left of", "right": "right of"}.get(rel, rel), 0]}],
            "exclude": [{"class": a, "count": n + 1}, {"class": b, "count": m + 1}]}


def build(seed, n_train):
    rng = random.Random(seed)
    pairs = list(itertools.combinations(sorted(PLURALS), 2))
    rng.shuffle(pairs)
    held, seen = pairs[:24], pairs[24:]
    def pool(pairs, counts):
        keys = [(a, b, n, m, rel) for a, b in pairs for n, m, rel in itertools.product(counts, counts, PHRASES)]
        rng.shuffle(keys)
        return keys
    id_keys = pool(seen, range(2, 6))
    if not 1 <= n_train <= len(id_keys) - 100:
        raise ValueError("Training size exceeds the unique ID population or is empty")
    splits = dict(train=id_keys[100:100+n_train], val_id=id_keys[:100],
                  test_comp_ood=pool(held, range(2, 6))[:200],
                  test_count_ood=pool(seen, range(6, 9))[:200])
    seen_train = {k[:2] for k in splits["train"]}
    assert all(k[:2] in seen_train for name in ("val_id", "test_count_ood") for k in splits[name])
    assert all(k[:2] not in seen_train for k in splits["test_comp_ood"])
    assert {c for p in seen_train for c in p} == set(PLURALS)
    flat = [k for keys in splits.values() for k in keys]
    assert len(set(flat)) == len(flat)
    return {name: [row(key, rng) for key in keys] for name, keys in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dataset/hard_counting"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=4096)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in build(args.seed, args.train_size).items():
        data = "".join(json.dumps(item) + "\n" for item in rows).encode()
        (args.output / f"{name}.jsonl").write_bytes(data)
        print(name, len(rows), hashlib.sha256(data).hexdigest())
