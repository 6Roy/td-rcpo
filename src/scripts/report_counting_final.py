"""Aggregate paired held-out samples and publish the 400-step counting experiment."""

import csv
import math

import numpy as np

from flow_grpo.counting_suite import (
    ACCURACY,
    ARMS,
    METHODS,
    SPLITS,
    STEPS,
    image_run,
    lines,
    load,
    prompts,
    save,
    seeds_for,
)

FIELDS = (
    *ACCURACY,
    "r_c",
    "pick",
    "violation_rate",
    "imagereward",
    "hpsv21",
    "diversity",
)


def cohort(root, arm, split, n, cal, *, step=400, audit=True):
    directory = image_run(root, arm, step) / split
    detected = lines(directory / "paired-detectors.jsonl")
    pairs = {(r["id"], r["seed"]): r for r in detected}
    assert (
        len(pairs)
        == len(detected)
        == load(directory / "independent-summary.json")["images"]
    )
    rows = prompts(root, split)
    stored_n = 4 if arm == "e0" or (step == 400 and split == "val_id") else 2
    assert set(pairs) == {
        (row["id"], seed) for row in rows for seed in seeds_for(row["id"], stored_n)
    }
    assert 0 < n <= stored_n
    samples = []
    for prompt in rows:
        pid = prompt["id"]
        folder = directory / pid
        stored_seeds = seeds_for(pid, stored_n)
        stored_scores = load(folder / "scores.json")
        assert load(folder / "seeds.json") == stored_seeds
        assert [s["seed"] for s in stored_scores] == stored_seeds and all(
            s["id"] == pid for s in stored_scores
        )
        seeds, reward_rows = stored_seeds[:n], stored_scores[:n]
        extra = None
        if audit:
            extra = load(
                root / "results/final_suite/audit" / arm / split / f"{pid}.json"
            )
            assert (
                extra["id"] == pid
                and extra["seeds"] == seeds
                and len(extra["dino_pairs"]) == n * (n - 1) // 2
            )
        records = []
        for i, s in enumerate(reward_rows):
            match = pairs[(pid, seeds[i])]
            for det in ("geneval", "owl"):
                m = match[det]
                assert (
                    all(m[k] in (0, 1) for k in ACCURACY)
                    and m["joint_acc"] == m["count_acc"] * m["rel_acc"]
                )
            q = (s["pick"] - cal["mean"]) / cal["std"]
            value = dict(
                **match["geneval"],
                **{"owl_" + k: match["owl"][k] for k in ACCURACY},
                r_c=s["r_c"],
                pick=s["pick"],
                violation_rate=int(q < cal["q0"] - 0.25),
            )
            if audit:
                value.update(
                    imagereward=extra["imagereward"][i], hpsv21=extra["hpsv21"][i]
                )
            assert np.isfinite(list(value.values())).all()
            records.append(value)
        means = {k: float(np.mean([s[k] for s in records])) for k in records[0]}
        if audit:
            means["diversity"] = float(np.mean(extra["dino_pairs"]))
            assert (
                math.isclose(means["diversity"], extra["diversity"])
                and 0 <= means["diversity"] <= 2
            )
        samples.append(dict(id=pid, **means))
    return samples


def means(records):
    return {k: float(np.mean([s[k] for s in records])) for k in records[0] if k != "id"}


def intervals(data):
    result = {}
    for split in ("test_comp_ood", "test_count_ood"):
        ours = data[split]["e4"]
        index = np.random.default_rng(42).integers(len(ours), size=(1000, len(ours)))
        result[split] = {}
        for arm in (a for a in ARMS if a != "e4"):
            baseline = data[split][arm]
            assert [s["id"] for s in ours] == [s["id"] for s in baseline]
            diff = np.asarray(
                [
                    [a[k] - b[k] for k in FIELDS]
                    for a, b in zip(ours, baseline, strict=True)
                ]
            )
            low, high = np.quantile(diff[index].mean(axis=1), [0.025, 0.975], axis=0)
            result[split][arm] = {
                k: {"delta": float(m), "ci95": [float(lo), float(hi)]}
                for k, m, lo, hi in zip(
                    FIELDS, diff.mean(axis=0), low, high, strict=True
                )
            }
    return result


def curve_rows(root, cal):
    curves = []
    base = means(cohort(root, "e0", "val_id", 2, cal, audit=False))
    for arm in METHODS:
        for step in (0, *STEPS):
            vals = (
                base
                if step == 0
                else means(cohort(root, arm, "val_id", 2, cal, step=step, audit=False))
            )
            curves.append(
                dict(
                    arm=arm,
                    step=step,
                    n_images=200,
                    **vals,
                    **{"gap_" + k: vals["owl_" + k] - vals[k] for k in ACCURACY},
                )
            )
    return curves


def csv_file(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    from counting_final_assets import figures, qualitative

    result = root / "results/final_suite"
    cal = load(root / "results/phase12/e0/calibration.json")
    assert (
        cal["split"] == "val_id"
        and cal["n"] == 400
        and cal["q0"] == 0
        and cal["std"] > 0
    )
    data, scores = {}, {}
    for split, (size, n) in SPLITS.items():
        data[split] = {arm: cohort(root, arm, split, n, cal) for arm in ARMS}
        scores[split] = {
            a: dict(**means(samples), n_images=size * n)
            for a, samples in data[split].items()
        }
        assert all(len(v) == size for v in data[split].values())
    assert math.isclose(scores["val_id"]["e0"]["pick"], cal["mean"])
    curves = curve_rows(root, cal)
    csv_file(result / "goodhart_curves.csv", curves)
    csv_file(
        result / "per_prompt_metrics.csv",
        [
            dict(split=s, arm=a, **r)
            for s, arms in data.items()
            for a, rows in arms.items()
            for r in rows
        ],
    )
    boot = intervals(data)
    save(
        result / "paired_bootstrap.json",
        {
            "unit": "prompt with both seeds",
            "resamples": 1000,
            "seed": 42,
            "comparisons": boot,
        },
    )
    training = load(result / "training-audit.json")
    topology = load(result / "topology.json")
    assert topology["nodes"] * topology["gpus_per_node"] == topology["world_size"] == 4
    validation_guards = {
        arm: scores["val_id"][arm]["pick"] > 0.75
        and scores["val_id"][arm]["r_c"] > 0.10
        for arm in METHODS
    }
    dual = []
    dual_activity = {}
    for arm in ("e3", "e4", "e5"):
        trace = lines(result / arm / "steps.jsonl")
        multipliers = [r["eta_k"] for r in trace]
        cap = training[arm]["training"]["dual"]["eta_max"]
        dual_activity[arm] = {
            "updates": len(trace),
            "positive": sum(eta > 0 for eta in multipliers),
            "at_cap": sum(eta == cap for eta in multipliers),
            "peak": max(multipliers),
        }
        dual.append(
            {"arm": arm, "step": 0, "eta": trace[0]["eta_k"], "batch_violation": None}
        )
        dual.extend(
            {
                "arm": arm,
                "step": r["step"],
                "eta": r["eta_next"],
                "batch_violation": r["violation_rate"],
            }
            for r in trace
        )
    csv_file(result / "dual_trajectory.csv", dual)
    public = load(result / "public_geneval/benchmark.json")["metrics"]
    figures(result, scores, curves, dual, public)
    qualitative(root)
    text = [
        "# TD-RCPO on SD3.5-Medium",
        "",
        "E0 is pretrained SD3.5-Medium. E1 is Flow-GRPO, E2 is GARDO, E3 is Uniform RCPO, E4 is TD-RCPO, and E5 reverses E4's timestep routing.",
        "",
        (
            "Five fresh 400-step runs used four H100s each, four prompts per update, four seeds per prompt and 10 denoising steps. "
            f"Every run used the same four-rank NCCL ring with one process per GPU across {topology['nodes']} ACP workers. "
            "All runs used rank-32, alpha-64 LoRA with zero dropout, CFG 4.5 and a 10-step linear warmup to 0.0001. "
            "E1/E3/E4/E5 used a frozen base reference with a KL coefficient of 0.01. E2 used the GARDO GenEval SD3 configuration's gated coefficient of 0.07, adaptive reference and DINOv3 advantage shaping with the counting reward. Its published adapters use the authors' EMA with decay 0.9 and update interval 8. The optimizer resumes from the live policy."
        ),
        "",
        (
            f"PickScore violations are images below {cal['mean'] + (cal['q0'] - 0.25) * cal['std']:.6f}, calibrated as the E0 validation mean minus 0.25 standard deviations. "
            "ImageReward participates in GARDO's uncertainty gate. HPSv2.1 is held out of all five training objectives. "
            "DINOv3 diversity is the mean pairwise cosine distance within each prompt, then averaged across prompts."
        ),
        "",
    ]
    for split in SPLITS:
        text.extend(
            [
                f"## {split}",
                "",
                "| Method | Images | GenEval count | Relation | Joint | OWL reward | PickScore | Violation | ImageReward | HPSv2.1 | DINOv3 diversity |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, s in scores[split].items():
            text.append(
                f"| {arm.upper()} | {s['n_images']} | {s['count_acc']:.2%} | {s['rel_acc']:.2%} | {s['joint_acc']:.2%} | {s['r_c']:.4f} | {s['pick']:.4f} | {s['violation_rate']:.2%} | {s['imagereward']:.4f} | {s['hpsv21']:.4f} | {s['diversity']:.4f} |"
            )
        text.append("")
    text += [
        "## Official GenEval",
        "",
        "Each method generated four images for each of the same 553 public prompts. Overall is the unweighted mean of all six official task scores.",
        "",
        "| Method | Single object | Two objects | Counting | Colors | Position | Color attribution | Overall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in public.items():
        text.append(
            "| "
            + arm.upper()
            + " | "
            + " | ".join(
                f"{s[k]:.2%}"
                for k in (
                    "single_object",
                    "two_object",
                    "counting",
                    "colors",
                    "position",
                    "color_attr",
                    "overall",
                )
            )
            + " |"
        )
    text += [
        "",
        "## Paired OOD comparisons",
        "",
        "Each entry is E4 minus the named comparator, followed by its percentile 95% interval from 1,000 paired prompt bootstrap resamples (seed 42). Both images of a prompt stay together. Accuracy and violation differences are in percentage points. All five training runs used a single shared training seed, so these intervals quantify variation across test prompts for the fitted checkpoints.",
        "",
    ]
    for split, comparators in boot.items():
        text.extend(
            [
                f"### {split}",
                "",
                "| Metric | E4 − E0 | E4 − E1 | E4 − E2 | E4 − E3 | E4 − E5 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k in FIELDS:
            factor = 100 if k in (*ACCURACY, "violation_rate") else 1
            digits = 2 if factor == 100 else 4
            vals = []
            for metrics in comparators.values():
                v = metrics[k]
                lo, hi = v["ci95"]
                vals.append(
                    f"{factor * v['delta']:+.{digits}f} [{factor * lo:+.{digits}f}, {factor * hi:+.{digits}f}]"
                )
            text.append("| " + k + " | " + " | ".join(vals) + " |")
        text.append("")
    text += [
        "## End-of-run guards and dual multipliers",
        "",
        "The guard rescored the last 16 training prompt/seed pairs after the final optimizer update. Each run proceeded to its successor regardless of this guard. We also checked the same thresholds (mean PickScore > 0.75 and OWL reward > 0.10) on all 400 validation images from each final policy.",
        "",
        "| Method | Guard PickScore | Guard OWL reward | Training guard | Validation guard | η step 0 / 100 / 200 / 300 / 400 |",
        "|---|---:|---:|---|---|---|",
    ]
    for arm, run in training.items():
        guard = run["guard"]
        eta = " / ".join(f"{x:.3f}" for x in run["eta_at_steps"].values())
        text.append(
            f"| {arm.upper()} | {guard['pick']:.4f} | {guard['r_c']:.4f} | {'Flagged' if guard['anomaly'] else 'Passed'} | {'Passed' if validation_guards[arm] else 'Flagged'} | {eta} |"
        )
    text += [
        "",
        "A positive multiplier gives the quality advantage a nonzero coefficient in the policy update. Counts below use the multiplier applied at the start of each update.",
        "",
        "| Method | Updates with η > 0 | Updates at cap | Peak η applied |",
        "|---|---:|---:|---:|",
    ]
    for arm, activity in dual_activity.items():
        text.append(
            f"| {arm.upper()} | {activity['positive']} / {activity['updates']} | {activity['at_cap']} | {activity['peak']:.4f} |"
        )
    text += [
        "",
        "## Figures and underlying records",
        "",
        "The Goodhart curve compares exact joint counting-and-relation accuracy from OWL-ViT and GenEval on identical pairs of seeds from all 100 validation prompts. The trained OWL reward is continuous and is stored separately in the curve data. [Learning curves](goodhart_curves.csv) · [Dual trajectories](dual_trajectory.csv)",
        "",
        "[Pareto frontier](figures/pareto_frontier.png) · [Goodhart gap](figures/goodhart_gap.png) · [Routing ablation](figures/causal_routing_ablation.png) · [Dual dynamics](figures/dual_dynamics.png)",
        "",
        "[Six-method showcase](showcase.png) · [Blinded image pack](blind_pack.zip) · [Paired bootstrap results](paired_bootstrap.json) · [Per-prompt measurements](per_prompt_metrics.csv) · [Official benchmark](public_geneval/benchmark.json)",
        "",
        "The blind pack contains 50 randomly selected prompts per OOD split. Each of its 100 grids has its own shuffled assignment of E1–E5 to columns A–E.",
        "",
    ]
    (result / "summary_tables.md").write_text("\n".join(text))
    save(
        result / "completed.json",
        {
            "status": "complete",
            "metrics": scores,
            "official_geneval": public,
            "calibration": cal,
            "epsilon": 0.25,
            "training": training,
            "topology": topology,
            "validation_guards": validation_guards,
            "dual_activity": dual_activity,
            "paired_e4_minus": boot,
            "checks": {
                "final_images_scored": 7200,
                "public_images": 13272,
                "goodhart_rows": len(curves),
                "blind_prompts": 100,
            },
        },
    )
