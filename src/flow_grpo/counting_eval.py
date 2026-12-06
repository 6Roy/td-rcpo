"""Hard-counting accuracy using GenEval's size-aware relative-position rule."""
import numpy as np


def accuracies(boxes, row):
    a, b = [[np.asarray(box[:4], dtype=np.float64).reshape(2, 2) for box in group] for group in boxes]
    axis, sign = {"left": (0, -1), "right": (0, 1), "above": (1, -1), "below": (1, 1)}[row["relation"]]

    def in_position(first, second):
        delta = first.mean(0) - second.mean(0)
        sizes = abs(first[1] - first[0]) + abs(second[1] - second[0])
        revised = np.sign(delta) * np.maximum(abs(delta) - 0.1 * sizes, 0.)
        return bool(revised[axis] * sign > 0.5 * np.linalg.norm(delta) and np.max(np.abs(revised)) >= 1e-3)

    count = [len(a), len(b)] == row["counts"]
    relation = bool(a and b and all(in_position(x, y) for x in a for y in b))
    return dict(count_acc=int(count), rel_acc=int(relation), joint_acc=int(count and relation))
