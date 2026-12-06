"""Score fixed final images with ImageReward, HPSv2.1 and DINOv3 on four GPUs."""

import argparse
import os
from itertools import combinations
from pathlib import Path

import ImageReward
import timm
import torch
import torch.distributed as dist
from PIL import Image
from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

from flow_grpo.counting_suite import ARMS, SPLITS, image_run, load, prompts, save, seeds_for


class AuditModels:
    def __init__(self, models, device):
        hp = models / "hpsv2/HPS_v2.1_compressed.pt"
        self.hps, _, self.hps_transform = create_model_and_transforms(
            "ViT-H-14",
            pretrained=None,
            device="cpu",
            precision="amp",
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )
        self.hps.load_state_dict(
            torch.load(hp, map_location="cpu", weights_only=True)["state_dict"], strict=True
        )
        self.hps = self.hps.eval().requires_grad_(False).to(device)
        self.tokenize = get_tokenizer("ViT-H-14")
        self.dino = (
            timm.create_model(
                "vit_large_patch16_dinov3.lvd1689m",
                pretrained=True,
                pretrained_cfg_overlay={"file": str(models / "dino/model.safetensors")},
            )
            .eval()
            .to(device)
        )
        self.dino_transform = timm.data.create_transform(
            **timm.data.resolve_model_data_config(self.dino), is_training=False
        )
        self.ir = ImageReward.load(
            str(models / "imagereward/ImageReward.pt"),
            device=str(device),
            med_config=str(models / "imagereward/med_config.json"),
        ).eval()
        self.device = device

    @torch.inference_mode()
    def score(self, images, prompt):
        feats = self.dino(torch.stack([self.dino_transform(im) for im in images]).to(self.device)).float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        pairs = [
            float((1 - feats[a].dot(feats[b])).clamp(0, 2)) for a, b in combinations(range(len(images)), 2)
        ]
        with torch.autocast("cuda", dtype=torch.float16):
            data = self.hps(
                torch.stack([self.hps_transform(im) for im in images]).to(self.device),
                self.tokenize([prompt]).to(self.device),
            )
            hps = (data["image_features"] @ data["text_features"].T).flatten().float().cpu().tolist()
        ir = [float(self.ir.score(prompt, im)) for im in images]
        return dict(imagereward=ir, hpsv21=hps, dino_pairs=pairs, diversity=sum(pairs) / len(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    assert dist.get_world_size() == 4 and "H100" in torch.cuda.get_device_name(local_rank)
    assert torch.cuda.device_count() == int(os.environ["LOCAL_WORLD_SIZE"])
    asset = args.root / "results/final_suite/audit"
    model = AuditModels(args.root / "models", torch.device("cuda", local_rank))
    for arm in ARMS:
        for split, (_, count) in SPLITS.items():
            rows = prompts(args.root, split)
            for row in rows[rank::4]:
                pid = row["id"]
                directory = image_run(args.root, arm) / split / pid
                seeds = seeds_for(pid, count)
                assert load(directory / "seeds.json")[:count] == seeds
                output = asset / arm / split / f"{pid}.json"
                if output.is_file():
                    old = load(output)
                    assert old["seeds"] == seeds and old["id"] == pid and old["arm"] == arm
                    continue
                images = []
                for i in range(count):
                    with Image.open(directory / f"{i}.png") as im:
                        images.append(im.convert("RGB"))
                save(
                    output,
                    dict(arm=arm, split=split, id=pid, seeds=seeds, **model.score(images, row["prompt"])),
                )
            dist.barrier()
            if rank == 0:
                print("AUDIT", arm, split, len(rows) * count, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
