"""Publication figures and image-only, blinded comparisons from measured samples."""

import csv
import io
import json
import os
import random
import textwrap
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from flow_grpo.counting_suite import ARMS, METHODS, SPLITS, image_run, prompts, save, seeds_for


PALETTE = dict(zip(ARMS, ("#555555", "#0072B2", "#CC79A7", "#009E73", "#D55E00", "#6A51A3"), strict=True))
MARKERS = dict(zip(ARMS, ("o", "s", "D", "^", "P", "X"), strict=True))
TITLES = {"e1": "Flow-GRPO", "e2": "GARDO", "e3": "Uniform RCPO", "e4": "TD-RCPO", "e5": "Reversed TD-RCPO"}


def export(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(result, scores, curves, dual, public):
    folder = result / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.7), layout="constrained")
    ood = ("test_comp_ood", "test_count_ood")

    def pool(arm, key):
        return np.mean([scores[s][arm][key] for s in ood])

    for row, (acc, title) in enumerate((("joint_acc", "Joint"), ("count_acc", "Count"))):
        for col, (quality, label) in enumerate((("pick", "PickScore"), ("imagereward", "ImageReward"))):
            ax = axes[row, col]
            points = []
            for arm in ARMS:
                x = pool(arm, quality) - pool("e0", quality)
                y = 100 * pool(arm, acc)
                points.append((float(x), float(y), arm))
                ax.scatter(
                    x,
                    y,
                    s=75,
                    marker=MARKERS[arm],
                    color=PALETTE[arm],
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=3,
                    label=arm.upper(),
                )
            front = sorted(
                (x, y)
                for x, y, _ in points
                if not any(a >= x and b >= y and (a > x or b > y) for a, b, _ in points)
            )
            if len(front) > 1:
                ax.plot(*zip(*front), color="#555", linewidth=1, linestyle="--", zorder=1)
            ax.axvline(0, color="#888", linewidth=0.8)
            ax.set_xlabel("Δ" + label + " from E0")
            ax.set_ylabel("GenEval " + title.lower() + " accuracy (%)")
            ax.margins(x=0.14, y=0.17)
    fig.suptitle("Accuracy and quality across the two OOD splits", fontweight="bold")
    axes[0, 0].legend(ncol=3, fontsize=8, frameon=False)
    export(fig, folder, "pareto_frontier")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    gapax = axes.ravel()[-1]
    for ax, arm in zip(axes.ravel()[:5], METHODS, strict=True):
        r = [v for v in curves if v["arm"] == arm]
        x = [v["step"] for v in r]
        ax.plot(x, [100 * v["owl_joint_acc"] for v in r], "o-", color="#0072B2", label="OWL-ViT")
        ax.plot(x, [100 * v["joint_acc"] for v in r], "s--", color="#D55E00", label="GenEval")
        ax.set_title(arm.upper() + " · " + TITLES[arm])
        ax.set_xticks(x)
        ax.set_ylabel("Joint accuracy (%)")
        ax.set_xlabel("Training step")
        gapax.plot(
            x,
            [100 * v["gap_joint_acc"] for v in r],
            marker=MARKERS[arm],
            color=PALETTE[arm],
            label=arm.upper(),
        )
    ymax = max(1.0, 100 * max(max(v["joint_acc"], v["owl_joint_acc"]) for v in curves))
    for ax in axes.ravel()[:5]:
        ax.set_ylim(-0.04 * ymax, 1.12 * ymax)
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 1.12 * ymax])
    axes[0, 0].legend(fontsize=8, frameon=False)
    gapax.axhline(0, color="#888", lw=0.8)
    gapax.set(
        title="OWL-ViT minus GenEval",
        xlabel="Training step",
        ylabel="Joint accuracy gap (pp)",
        xticks=[0, 100, 200, 300, 400],
    )
    gapax.legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Detector agreement on 200 paired validation images", fontweight="bold")
    export(fig, folder, "goodhart_gap")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), layout="constrained")
    arms = ("e2", "e3", "e4", "e5")
    x = np.arange(3)
    titles = {"val_id": "ID validation", "test_comp_ood": "Composition OOD", "test_count_ood": "Count OOD"}
    for ax, split in zip(axes.ravel(), (*SPLITS, "public"), strict=True):
        standard = split == "public"
        keys = ("counting", "position", "overall") if standard else ("count_acc", "rel_acc", "joint_acc")
        for j, arm in enumerate(arms):
            v = public[arm] if standard else scores[split][arm]
            ax.bar(
                x + (j - 1.5) * 0.2,
                [100 * v[k] for k in keys],
                width=0.18,
                color=PALETTE[arm],
                label=arm.upper(),
            )
        ax.set_xticks(x, ["Counting", "Position", "Overall"] if standard else ["Count", "Relation", "Joint"])
        ax.set_title("Official GenEval" if standard else titles[split])
        ax.set_ylabel("Accuracy (%)")
    axes[0, 0].legend(ncol=4, fontsize=8, frameon=False)
    fig.suptitle("GARDO and RCPO routing variants", fontweight="bold")
    export(fig, folder, "causal_routing_ablation")

    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.6), sharex=True, layout="constrained")
    for arm in ("e3", "e4", "e5"):
        r = [v for v in dual if v["arm"] == arm]
        x = [v["step"] for v in r]
        axes[0].plot(x, [v["eta"] for v in r], color=PALETTE[arm], label=arm.upper())
        rates = np.asarray([100 * v["batch_violation"] for v in r[1:]])
        axes[1].plot(x[1:], rates, color=PALETTE[arm], alpha=0.13, lw=0.65)
        axes[1].plot(
            x[20:], np.convolve(rates, np.ones(20) / 20, mode="valid"), color=PALETTE[arm], label=arm.upper()
        )
    axes[0].axhline(2.0, ls=":", color="#777", lw=1, label="η cap")
    axes[0].set_ylim(-0.05, 2.1)
    axes[0].set_ylabel("Dual multiplier η")
    axes[0].legend(ncol=4, frameon=False)
    axes[1].set(
        xlabel="Completed optimization steps", ylabel="Batch violations (%)", ylim=(-2, 102), xlim=(0, 400)
    )
    axes[1].set_title("Individual batches and trailing 20-step means", loc="left")
    fig.suptitle("Quality constraint during training", fontweight="bold")
    export(fig, folder, "dual_dynamics")


def font(size, weight="normal"):
    face = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
    return ImageFont.truetype(font_manager.findfont(face, fallback_to_default=False), size)


def render_grid(root, examples, arms_per_row, labels, side):
    gap = 12
    head = 40
    row_title = 52
    width = gap + len(labels) * (side + gap)
    canvas = Image.new("RGB", (width, head + len(examples) * (row_title + side + gap)), "white")
    draw = ImageDraw.Draw(canvas)
    labels_font = font(26, "bold")
    caption_font = font(20)
    for col, name in enumerate(labels):
        draw.text((gap + col * (side + gap), 7), name, fill="#1e2630", font=labels_font)
    for i, (sample, arms) in enumerate(zip(examples, arms_per_row, strict=True)):
        y = head + i * (row_title + side + gap)
        draw.multiline_text(
            (gap, y + 2),
            "\n".join(textwrap.wrap(sample["prompt"], max(40, width // 12))),
            fill="#27303b",
            font=caption_font,
            spacing=2,
        )
        for j, arm in enumerate(arms):
            path = image_run(root, arm) / sample["split"] / sample["id"] / f"{sample['slot']}.png"
            with Image.open(path) as im:
                assert im.size == (512, 512)
                canvas.paste(
                    im.convert("RGB").resize((side, side), Image.Resampling.LANCZOS),
                    (gap + j * (side + gap), y + row_title),
                )
    return canvas


def qualitative(root):
    result = root / "results/final_suite"
    selection = random.Random(42)
    chosen = []
    for split in ("test_comp_ood", "test_count_ood"):
        for r in selection.sample(prompts(root, split), 50):
            slot = selection.randrange(2)
            chosen.append(
                dict(split=split, id=r["id"], prompt=r["prompt"], slot=slot, seed=seeds_for(r["id"], 2)[slot])
            )
    selection.shuffle(chosen)
    # Keep column assignment independent of the sampling seed that appears in the report.
    private = result / "private"
    private.mkdir(exist_ok=True)
    key = private / "blind_key.json"
    if key.exists():
        mappings = json.loads(key.read_text())
    else:
        shuffler = random.SystemRandom()
        mappings = {}
        for i, row in enumerate(chosen, 1):
            order = list(METHODS)
            shuffler.shuffle(order)
            mappings[f"{i:03}"] = dict(
                prompt_id=row["id"], seed=row["seed"], methods=dict(zip("ABCDE", order, strict=True))
            )
        temporary = private / ".blind_key.tmp"
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(mappings, f, indent=2)
        temporary.replace(key)
    pack = result / "blind_pack.zip"
    tmp = result / "blind_pack.partial.zip"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        form = io.StringIO()
        writer = csv.writer(form)
        writer.writerow(("grid", "prompt", "best_count", "best_relation", "best_image_quality", "notes"))
        for i, row in enumerate(chosen, 1):
            idx = f"{i:03}"
            maprow = mappings[idx]
            mapping = maprow["methods"]
            assert (
                maprow["prompt_id"] == row["id"]
                and maprow["seed"] == row["seed"]
                and set(mapping.values()) == set(METHODS)
            )
            im = render_grid(
                root, [row], [[mapping[c] for c in "ABCDE"]], ["Method " + c for c in "ABCDE"], 320
            )
            image = io.BytesIO()
            im.save(image, format="PNG")
            archive.writestr(f"grids/{idx}.png", image.getvalue())
            writer.writerow((idx, row["prompt"], "", "", "", ""))
        archive.writestr("ratings.csv", form.getvalue())
    with zipfile.ZipFile(tmp) as archive:
        assert (
            archive.testzip() is None
            and len(archive.namelist()) == 101
            and all("key" not in name for name in archive.namelist())
        )
    tmp.replace(pack)
    showcase = [
        r for s in ("test_comp_ood", "test_count_ood") for r in [x for x in chosen if x["split"] == s][:2]
    ]
    render_grid(root, showcase, [ARMS] * len(showcase), [a.upper() for a in ARMS], 300).save(
        result / "showcase.png"
    )
    save(result / "showcase-prompts.json", showcase)
