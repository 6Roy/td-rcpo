"""Score saved counting samples with the official GenEval Mask2Former Swin-S checkpoint."""
import argparse
import json
import os
import statistics
from pathlib import Path
import mmdet
import numpy as np
import torch
import torch.distributed as dist
from mmdet.apis import inference_detector, init_detector
import mmcv.ops.multi_scale_deform_attn as deform_attn
from flow_grpo.counting_eval import accuracies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run", type=Path)
    inputs.add_argument("--plan", type=Path, help="Score a list of runs while keeping the same detector loaded")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=("val_id", "test_comp_ood", "test_count_ood"),
                   default=("val_id", "test_comp_ood", "test_count_ood"))
    p.add_argument("--check-reference", type=Path,
                   help="Verify per-image metrics against existing H100 results and write the check here")
    args = p.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert int(os.environ["LOCAL_WORLD_SIZE"]) == torch.cuda.device_count() and world in (1, 2, 4)
    cfg = Path(mmdet.__file__).parent / ".mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
    # The pinned MMCV wheel lacks an sm90 deformable-attention kernel. Its
    # native PyTorch grid_sample implementation runs on the same CUDA tensors.
    deform_attn.IS_CUDA_AVAILABLE = False
    model = init_detector(str(cfg), str(args.checkpoint), device=f"cuda:{local_rank}")
    class_ids = {name: i for i, name in enumerate(model.CLASSES)}
    if args.plan:
        work = [(Path(entry["run"]), split) for entry in json.loads(args.plan.read_text()) for split in entry["splits"]]
    else:
        work = [(args.run, split) for split in args.splits]
    for run, split in work:
        if args.plan and (run / split / "independent-summary.json").is_file():
            continue
        score_split(args, run, split, rank, world, model, class_ids)
    dist.destroy_process_group()


def score_split(args, run, split, rank, world, model, class_ids):
    rows = [json.loads(line) for line in (args.dataset / f"{split}.jsonl").read_text().splitlines()]
    scores = []
    for row in rows[rank::world]:
        folder = run / split / row["id"]
        owl = json.loads((folder / "scores.json").read_text())
        for i, sample in enumerate(owl):
            result = inference_detector(model, str(folder / f"{i}.png"))
            bbox = result[0] if isinstance(result, tuple) else result
            groups = []
            for name in row["classes"]:
                boxes = bbox[class_ids[name]]
                order = np.argsort(boxes[:, 4])[::-1]
                groups.append(boxes[order[boxes[order, 4] > 0.9][:16], :4].tolist())
            scores.append(dict(id=row["id"], seed=sample["seed"], geneval=accuracies(groups,row),
                               owl=accuracies(sample["owl_boxes"], row), geneval_boxes=groups))
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(scores, gathered, dst=0)
    if rank == 0:
        all_scores = [s for shard in gathered for s in shard]
        assert len({(s["id"],s["seed"]) for s in all_scores}) == len(all_scores)
        assert {r["id"] for r in rows} == {s["id"] for s in all_scores}
        directory = run / split
        if args.check_reference:
            ref = {(s["id"], s["seed"]): s for s in map(json.loads, (directory / "paired-detectors.jsonl").read_text().splitlines())}
            assert len(ref) == len(all_scores)
            differences = {k: sum(s["geneval"][k] != ref[(s["id"], s["seed"])]["geneval"][k] for s in all_scores)
                           for k in ("count_acc", "rel_acc", "joint_acc")}
            check = dict(split=split, n=len(ref), metric_mismatches=differences,
                         gpu=torch.cuda.get_device_name(rank), peak_bytes_rank0=torch.cuda.max_memory_allocated(rank))
            args.check_reference.write_text(json.dumps(check, indent=2)+"\n")
            print("GENEVAL_REFERENCE", check, flush=True)
            assert not any(differences.values()), "New GPU/runtime disagrees with fixed H100 validation decisions"
            return
        (directory / "paired-detectors.jsonl").write_text("".join(json.dumps(s)+"\n" for s in all_scores))
        summary = {m: {k: statistics.mean(s[m][k] for s in all_scores)
                       for k in ("count_acc","rel_acc","joint_acc")} for m in ("geneval","owl")}
        summary["images"] = len(all_scores)
        temporary = directory / ".independent-summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2)+"\n")
        temporary.replace(directory / "independent-summary.json")
        print(split, summary, flush=True)


if __name__ == "__main__":
    main()
