"""Frozen dual-category rewards and the timestep-dependent constrained objective."""
from dataclasses import dataclass
import torch

METHODS = ("flow_grpo", "gardo", "uniform_rcpo", "td_rcpo", "reversed_td_rcpo")
CONSTRAINED = METHODS[2:]


def noise_levels(scheduler):
    timesteps = scheduler.timesteps
    indices = [int(scheduler.index_for_timestep(t)) for t in timesteps]
    levels = scheduler.sigmas[indices].float()
    assert len(levels) >= 2 and len(levels) + 1 == len(scheduler.sigmas)
    assert torch.isfinite(levels).all() and torch.all(levels[:-1] > levels[1:])
    assert 0.95 <= levels[0] <= 1 and 0 < levels[-1] <= 0.05, levels.tolist()
    assert scheduler.sigmas[-1] == 0, "The terminal zero is not a sampled transition"
    return levels


def weights(method, levels, tau=0.5, gamma=0.1):
    if method not in METHODS or gamma <= 0:
        raise ValueError("Invalid method or gate width")
    ones = torch.ones_like(levels)
    if method in METHODS[:2]:
        return ones, torch.zeros_like(levels)
    if method == "uniform_rcpo":
        return ones, ones
    sign = -1 if method == "reversed_td_rcpo" else 1
    counting = torch.sigmoid(sign * (levels - tau) / gamma)
    return counting, 1 - counting


def group_normalize(values, ids):
    result = torch.empty_like(values)
    for group in ids.unique():
        selected = ids == group
        scores = values[selected]
        if scores.numel() < 2:
            raise ValueError("Prompt group needs at least two independent images")
        result[selected] = (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-4)
    return result


def routed_advantage(method, counting, quality, wc, wq, eta):
    if method not in CONSTRAINED:
        return counting[:, None] * wc
    quality_weight = eta * wq
    return (counting[:, None] * wc + quality[:, None] * quality_weight) / (wc + quality_weight + 1e-8)


@dataclass
class Dual:
    eta: float = 0.1
    ema: float = 0.
    epsilon: float = 0.5
    beta: float = 0.1
    alpha_i: float = 0.01
    alpha_p: float = 0.02
    eta_max: float = 2.

    def update(self, q_bar):
        self.ema = (1 - self.beta) * self.ema + self.beta * q_bar
        increment = self.alpha_i * (-self.epsilon - self.ema) + self.alpha_p * max(0., -self.epsilon - q_bar)
        self.eta = min(self.eta_max, max(0., self.eta + increment))


def box_scores(first, second, target_counts, relation):
    a, b = target_counts
    counts = [len(first), len(second)]
    r_count = 0.5 * sum(max(0., 1 - abs(n - gt) / gt) for n, gt in zip(counts, (a, b)))
    axis = {"left": 0, "right": 0, "above": 1, "below": 1}[relation]
    direction = 1 if relation in ("left", "above") else -1
    pairs = [(x[axis] + x[axis+2] - y[axis] - y[axis+2]) * direction < 0 for x in first for y in second]
    r_rel = sum(pairs) / len(pairs) if pairs else 0.
    exact = counts == [a, b]
    return dict(r_count=r_count, r_rel=r_rel, r_c=(r_count + r_rel) / 2,
                count_acc=int(exact), rel_acc=int(r_rel == 1), joint_acc=int(exact and r_rel == 1))


class FrozenRewards:
    def __init__(self, models, owl, device):
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
        from flow_grpo.pickscore_scorer import PickScoreScorer
        self.device = device
        self.processor = OwlViTProcessor.from_pretrained(owl)
        self.owl = OwlViTForObjectDetection.from_pretrained(owl).to(device).eval().requires_grad_(False)
        self.pick = PickScoreScorer(device=device, processor_path=models / "pick_processor",
                                     model_path=models / "pick").eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, images, rows):
        from torchvision.ops import batched_nms
        labels = [[f"a photo of a {c}" for c in r["classes"]] for r in rows]
        batch = self.processor(images=images, text=labels, return_tensors="pt").to(self.device)
        sizes = torch.tensor([(im.height, im.width) for im in images], device=self.device)
        results = self.processor.image_processor.post_process_object_detection(
            self.owl(**batch), threshold=0.1, target_sizes=sizes)
        quality = self.pick([r["prompt"] for r in rows], images).float().tolist()
        samples = []
        for det, row, score in zip(results, rows, quality, strict=True):
            keep = batched_nms(det["boxes"], det["scores"], det["labels"], 0.5)
            boxes = [det["boxes"][keep[det["labels"][keep] == k]].tolist() for k in (0, 1)]
            samples.append({**box_scores(*boxes, row["counts"], row["relation"]), "pick": score,
                            "owl_boxes": boxes})
        return samples
