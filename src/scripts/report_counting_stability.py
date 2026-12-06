"""Verify the 400 paired validation images and the E1 gate before comparing E3/E4."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flow_grpo.counting import Dual
from report_counting_val200 import ACCURACY, METRICS, digest, evaluate_rows, lines, load


FIELDS = (*METRICS, "r_c")
E1_LABELS = ("e1-kl004", "e1-kl001")


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)


def measured(directory, ids, cal):
    matrix, means = evaluate_rows(directory, ids, cal, epsilon=.5, include_owl_reward=True)
    assert all((directory / pid / f"{i}.png").is_file() for pid in ids for i in range(4))
    successes = {key: int(matrix[:, :, j].sum()) for j, key in enumerate(ACCURACY)}
    return matrix, dict(**means, successes=successes, n_images=len(ids) * 4)


def training(directory, method, beta):
    verified = load(directory / "verified.json")
    config = load(directory / "training_config.json")
    records = lines(directory / "steps.jsonl")
    steps = 50 if method == "flow_grpo" else 200
    assert verified["method"] == config["method"] == method and verified["steps"] == steps
    assert config["beta_kl"] == beta and config["lr"] == 1e-4 and config["warmup_steps"] == 10
    assert config["num_inner_epochs"] == 1 and config["reference"] == "frozen_pretrained"
    assert (config["adv_clip_max"], config["max_grad_norm"], config["clip_range"]) == (5., 1., 1e-4)
    world = config["world_size"]
    assert world in ((1, 2, 4) if method == "flow_grpo" else (4,))
    assert (config["prompt_groups"], config["group"], config["rollout_steps"], config["seed"]) == (4, 4, 10, 42)
    assert world * config["groups_per_rank"] == config["prompt_groups"]
    assert config["lora_rank"] == 32 and config["lora_alpha"] == 64 and config["cfg"]
    assert config["guidance_scale"] == 4.5 and config["noise_level"] == .7
    assert (config["tau"], config["gamma"]) == (.5, .1)
    dual = Dual(eta=0.) if method == "flow_grpo" else Dual()
    assert config["dual"] == vars(dual)
    assert [r["step"] for r in records] == list(range(1, steps + 1))
    for r in records:
        assert r["method"] == method and r["beta_kl"] == beta
        assert r["global_batch"] == 16 and r["transition_ratios"] == 160 and len(r["peak_allocated_bytes"]) == world
        assert math.isclose(r["lr"], 1e-4 * min(1., r["step"] / 10))
        assert math.isfinite(r["grad_norm"]) and r["kl"] >= 0 and math.isfinite(r["kl"])
        assert r["ratio_max_abs_error"] <= 1e-4 and abs(r["ratio_mean"] - 1) <= 1e-4 and 0 <= r["ratio_std"] <= 1e-4
        assert math.isclose(r["eta_k"], dual.eta, abs_tol=1e-9)
        if method != "flow_grpo":
            dual.update(r["q_bar_k"])
        assert math.isclose(r["eta_next"], dual.eta, abs_tol=1e-9)
    assert max(r["kl"] for r in records) > 0 and max(r["grad_norm"] for r in records) > 0
    rc = np.asarray([r["r_c"] for r in records])
    eta = [records[0]["eta_k"], *(r["eta_next"] for r in records)]
    return records, eta, dict(gpu=verified["gpu"], torch=verified["torch_version"], cuda=verified["cuda"],
        steps=steps, beta_kl=beta, lr=config["lr"], world_size=world, groups_per_rank=config["groups_per_rank"],
        global_batch=16, kl_step_1=records[0]["kl"], kl_final=records[-1]["kl"],
        kl_max=max(r["kl"] for r in records), grad_max=max(r["grad_norm"] for r in records),
        ratio_max_abs_error=max(r["ratio_max_abs_error"] for r in records),
        rc_first10=float(rc[:10].mean()), rc_last10=float(rc[-10:].mean()), rc_mean=float(rc.mean()),
        rc_windows_10=rc.reshape(-1, 10).mean(axis=1).tolist(),
        rc_slope_per_step=float(np.polyfit(np.arange(1, steps+1), rc, 1)[0]),
        eta_after={str(s): eta[s] for s in range(0, steps+1, 50)}, eta_min=min(eta), eta_max=max(eta),
        eta_at_cap_steps=eta[1:].count(dual.eta_max),
        adapter_sha256=digest(directory / f"step_{steps}" / "adapter_model.safetensors"))


def preview(root, destination, columns):
    with (root / "results/val200/forensics_step1/pixel_stats.csv").open(newline="") as f:
        examples = [r for r in csv.DictReader(f) if r["method"] == "E0"]
    assert len({r["prompt_id"] for r in examples}) == len(examples) == 4
    side, gap, row_label, header = 320, 12, 30, 34
    canvas = Image.new("RGB", (gap + len(columns)*(side+gap), header + 4*(row_label+side+gap)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for j, (label, directory) in enumerate(columns):
        x = gap+j*(side+gap)
        draw.text((x, 6), label, font=font, fill="black")
        for i, row in enumerate(examples):
            y = header + i*(row_label+side+gap)
            pid, slot = row["prompt_id"], int(row["seed_slot"])
            assert load(directory / pid / "seeds.json")[slot] == int(row["seed"])
            if j == 0:
                draw.text((x, y+4), row["prompt"], font=font, fill="black")
            with Image.open(directory / pid / f"{slot}.png") as img:
                assert img.size == (512, 512)
                canvas.paste(img.convert("RGB").resize((side, side), Image.Resampling.LANCZOS), (x, y + row_label))
    canvas.save(destination)


def e1_gate(root, label):
    results, e0, ids, cal = inputs(root)
    dest = results / label
    beta = .04 if label == E1_LABELS[0] else .01
    _, _, train = training(dest, "flow_grpo", beta)
    _, baseline = measured(e0 / "val_id", ids, cal)
    _, scores = measured(dest / "validation/val_id", ids, cal)
    assert math.isclose(baseline["pick"], cal["mean"]) and baseline["successes"]["count_acc"] == 14
    criteria = dict(training_rc_up=train["rc_last10"] > train["rc_first10"],
                    training_rc_above_038=train["rc_last10"] > .38,
                    geneval_count_above_e0=scores["successes"]["count_acc"] > baseline["successes"]["count_acc"],
                    geneval_joint_above_e0=scores["successes"]["joint_acc"] > baseline["successes"]["joint_acc"],
                    pick_above_078=scores["pick"] > .78)
    preview(root, dest / "preview.png", [("E0", e0 / "val_id"), (f"E1 / step 50 / KL {beta}", dest / "validation/val_id")])
    if label == E1_LABELS[1]:
        preview(root, results / "e1-paired-preview.png", [
            ("E0", e0 / "val_id"),
            ("E1 / step 50 / KL 0.04", results / E1_LABELS[0] / "validation/val_id"),
            ("E1 / step 50 / KL 0.01", dest / "validation/val_id"),
        ])
    outcome = dict(candidate=label, beta_kl=beta, split="val_id", prompts=len(ids), seeds_per_prompt=4,
        epsilon_std=.5, pick_below=cal["mean"]+(cal["q0"]-.5)*cal["std"], e0=baseline, e1=scores,
        training=train, criteria=criteria, numeric_pass=all(criteria.values()), preview_sha256=digest(dest / "preview.png"))
    save(dest / "gate.json", outcome)
    print(json.dumps(outcome), flush=True)


def checked_review(dest):
    gate = load(dest / "gate.json")
    review = load(dest / "visual-review.json")
    assert review["preview_sha256"] == gate["preview_sha256"] == digest(dest / "preview.png")
    assert review["candidate"] == gate["candidate"] and review["observation"] and type(review["recognizable"]) is bool
    return review["recognizable"]


def inputs(root):
    e0 = root / "results/phase12/e0"
    ids = [r["id"] for r in lines(root / "src/dataset/hard_counting/val_id.jsonl")]
    cal = load(e0 / "calibration.json")
    assert len(set(ids)) == len(ids) == 100 and cal["split"] == "val_id" and cal["n"] == 400
    return root / "results/stability_v1", e0, ids, cal


def compare(root, label):
    results, e0, ids, cal = inputs(root)
    gate = load(results / label / "gate.json")
    assert gate["numeric_pass"] and checked_review(results / label)
    fields = dict(e0=gate["e0"], e1=gate["e1"])
    traces = dict(e1=gate["training"])
    matrices, curves, records = {}, {}, {}
    for arm, method in (("e3", "uniform_rcpo"), ("e4", "td_rcpo")):
        directory = results / arm
        matrices[arm], fields[arm] = measured(directory / "validation/val_id", ids, cal)
        records[arm], curves[arm], traces[arm] = training(directory, method, gate["beta_kl"])
    assert all(traces["e3"][k] == traces["e4"][k] for k in ("gpu", "torch", "cuda"))
    if traces["e1"]["world_size"] == 4:
        assert all(traces["e3"][k] == traces["e1"][k] for k in ("gpu", "torch", "cuda"))
    diffs = (matrices["e4"] - matrices["e3"]).mean(axis=1)
    indices = np.random.default_rng(42).integers(len(ids), size=(1000, len(ids)))
    lower, upper = np.quantile(diffs[indices].mean(axis=1), [.025, .975], axis=0)
    intervals = {k: dict(delta=d, ci95=[lo, hi]) for k, d, lo, hi in zip(FIELDS, diffs.mean(axis=0), lower, upper, strict=True)}
    with (results / "eta-trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("completed_steps", "eta_e3", "eta_e4", "training_violation_e3", "training_violation_e4"))
        for s in range(201):
            writer.writerow([s, curves["e3"][s], curves["e4"][s],
                            *(records[a][s-1]["violation_rate"] if s else "" for a in ("e3","e4"))])
    columns = [("E0", e0 / "val_id"), ("E1 / step 50", results / label / "validation/val_id"),
               ("E3 / step 200", results / "e3/validation/val_id"), ("E4 / step 200", results / "e4/validation/val_id")]
    preview(root, results / "paired-preview.png", columns)
    outcome = dict(status="step3_complete", selected_e1=label, metrics=fields, training=traces, paired_e4_minus_e3=intervals,
                   epsilon_std=.5, pick_below=gate["pick_below"], bootstrap=dict(unit="prompt with four seeds", resamples=1000, seed=42))
    save(results / "completed.json", outcome)
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    for option in ("e1", "check-visual", "record-visual", "compare"):
        group.add_argument("--"+option, choices=E1_LABELS)
    group.add_argument("--finish-failed", action="store_true")
    p.add_argument("--recognizable", choices=("yes", "no"))
    p.add_argument("--preview-sha256")
    p.add_argument("--observation")
    args = p.parse_args()
    results = args.root / "results/stability_v1"
    if args.e1:
        e1_gate(args.root, args.e1)
    elif args.check_visual:
        print("accept" if checked_review(results / args.check_visual) else "reject")
    elif args.record_visual:
        dest = results / args.record_visual
        assert args.observation and args.recognizable and args.preview_sha256 == load(dest / "gate.json")["preview_sha256"]
        save(dest / "visual-review.json", dict(candidate=args.record_visual, preview_sha256=args.preview_sha256,
             recognizable=args.recognizable == "yes", observation=args.observation))
    elif args.compare:
        compare(args.root, args.compare)
    else:
        gates = {label: load(results / label / "gate.json") for label in E1_LABELS}
        assert all(not gate["numeric_pass"] or not checked_review(results / label) for label, gate in gates.items())
        save(results / "completed.json", dict(status="e1_gate_failed", candidates=gates))
