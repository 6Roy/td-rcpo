"""Generate the official 553-prompt benchmark and score with the pinned upstream evaluator."""

import argparse
import hashlib
import importlib.util
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from flow_grpo.counting_suite import ARMS, lines, load, save, sha256


PROMPT_HASH = "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13"
EVALUATOR_HASH = "c0fdeb8315f7d3ed72b56f466652afba5216f854109c6eeea339f9982474ea46"
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def benchmark(root):
    path = root / "runtime/official-geneval/prompts/evaluation_metadata.jsonl"
    assert sha256(path) == PROMPT_HASH
    rows = lines(path)
    assert len({r["prompt"] for r in rows}) == len(rows) == 553
    assert {r["tag"] for r in rows} == set(TAGS)
    return rows


def public_seeds(prompt):
    start = int(hashlib.sha256(prompt.encode()).hexdigest()[:12], 16)
    return [start + k for k in range(4)]


def generate(root, rows, output, rank):
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel
    from train_counting import rollout

    device = torch.device("cuda", torch.cuda.current_device())
    pipe = StableDiffusion3Pipeline.from_pretrained(
        root / "models/sd35", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    for arm in ARMS:
        if arm != "e0":
            checkpoint = root / "results/final_suite" / arm / "step_400"
            if arm == "e1":
                pipe.transformer = PeftModel.from_pretrained(
                    pipe.transformer, checkpoint, adapter_name=arm
                ).eval()
            else:
                pipe.transformer.load_adapter(checkpoint, adapter_name=arm)
                pipe.transformer.set_adapter(arm)
                pipe.transformer.eval()
        for i in range(rank, len(rows), 4):
            row, directory = rows[i], output / arm / f"{i:05d}"
            seeds = public_seeds(row["prompt"])
            if (directory / "seeds.json").is_file():
                assert load(directory / "metadata.jsonl") == row and load(directory / "seeds.json") == seeds
                assert all((directory / "samples" / f"{k:05d}.png").is_file() for k in range(4))
                continue
            (directory / "samples").mkdir(parents=True, exist_ok=True)
            images, *_ = rollout(pipe, [row] * 4, seeds, device)
            for k, im in enumerate(images):
                im.save(directory / "samples" / f"{k:05d}.png")
            (directory / "metadata.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n")
            save(directory / "seeds.json", seeds)
        dist.barrier()
        if rank == 0:
            print("PUBLIC_IMAGES", arm, 553 * 4, flush=True)


def detector(root, rank):
    import mmdet
    import mmcv.ops.multi_scale_deform_attn as deform_attn
    from mmdet.apis import init_detector
    import open_clip

    path = root / "runtime/official-geneval/evaluation/evaluate_images.py"
    assert sha256(path) == EVALUATOR_HASH
    spec = importlib.util.spec_from_file_location("official_geneval_eval", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    official.args = SimpleNamespace(options={})
    official.DEVICE = f"cuda:{rank}"
    official.THRESHOLD, official.COUNTING_THRESHOLD = 0.3, 0.9
    official.MAX_OBJECTS, official.NMS_THRESHOLD, official.POSITION_THRESHOLD = 16, 1.0, 0.1
    deform_attn.IS_CUDA_AVAILABLE = False
    cfg = (
        Path(mmdet.__file__).parent
        / ".mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
    )
    official.object_detector = init_detector(
        str(cfg), str(root / "models/geneval.pth"), device=official.DEVICE
    )
    official.clip_model, _, official.transform = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", device=official.DEVICE, cache_dir=str(root / "models/geneval-clip")
    )
    official.clip_model.eval()
    official.tokenizer = open_clip.get_tokenizer("ViT-L-14")
    official.classnames = (path.parent / "object_names.txt").read_text().splitlines()
    # Each DDP rank already has its own image loader. The upstream crop transform and tensors stay identical.
    loader = torch.utils.data.DataLoader

    def crop_loader(dataset, *args, **kwargs):
        if isinstance(dataset, official.ImageCrops):
            kwargs["num_workers"] = 0
        return loader(dataset, *args, **kwargs)

    torch.utils.data.DataLoader = crop_loader
    return official


def score(root, rows, output, rank):
    official = detector(root, torch.cuda.current_device())
    for arm in ARMS:
        for i in range(rank, len(rows), 4):
            row, directory = rows[i], output / arm / f"{i:05d}"
            cache = directory / "official-scores.json"
            seeds = public_seeds(row["prompt"])
            assert load(directory / "metadata.jsonl") == row and load(directory / "seeds.json") == seeds
            if cache.is_file():
                saved = load(cache)
                assert [s["seed"] for s in saved] == seeds and all(
                    s["prompt"] == row["prompt"] for s in saved
                )
                continue
            values = []
            for k, seed in enumerate(seeds):
                result = official.evaluate_image(str(directory / "samples" / f"{k:05d}.png"), row)
                values.append(dict(**result, prompt_index=i, seed=seed))
            save(cache, values)
        dist.barrier()
        if rank == 0:
            print("PUBLIC_SCORED", arm, len(rows) * 4, flush=True)


def summarize(root):
    rows = benchmark(root)
    output = root / "results/final_suite/public_geneval"
    metrics = {}
    for arm in ARMS:
        grouped = defaultdict(list)
        with (output / arm / "scores.jsonl").open("w") as file:
            for i, ref in enumerate(rows):
                scored = load(output / arm / f"{i:05d}" / "official-scores.json")
                assert [r["seed"] for r in scored] == public_seeds(ref["prompt"])
                for value in scored:
                    assert value["tag"] == ref["tag"] and value["prompt"] == ref["prompt"]
                    assert value["prompt_index"] == i and json.loads(value["metadata"]) == ref
                    grouped[value["tag"]].append(int(value["correct"]))
                    file.write(json.dumps(value, ensure_ascii=False) + "\n")
        assert sum(map(len, grouped.values())) == 2212 and set(grouped) == set(TAGS)
        task = {t: sum(grouped[t]) / len(grouped[t]) for t in TAGS}
        metrics[arm] = dict(**task, overall=sum(task.values()) / len(TAGS), n_images=2212)
    save(
        output / "benchmark.json",
        dict(
            prompts=553,
            seeds=4,
            source_commit="af4902f24d3ca90ebbb446dd9891a59e0f82725f",
            prompt_sha256=PROMPT_HASH,
            evaluator_sha256=EVALUATOR_HASH,
            metrics=metrics,
        ),
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("generate", "score", "summarize"))
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize(args.root)
    else:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        assert (
            dist.get_world_size() == 4
            and torch.cuda.device_count() == int(os.environ["LOCAL_WORLD_SIZE"])
            and "H100" in torch.cuda.get_device_name(local_rank)
        )
        action = generate if args.mode == "generate" else score
        action(args.root, benchmark(args.root), args.root / "results/final_suite/public_geneval", rank)
        dist.destroy_process_group()
