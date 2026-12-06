"""Train SD3.5 counting policies and evaluate them on matched prompt/seed pairs."""
import argparse
import contextlib
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from flow_grpo.counting import CONSTRAINED, METHODS, Dual, FrozenRewards, group_normalize, noise_levels, routed_advantage, weights
from flow_grpo.counting_checkpoint import restore, write_checkpoint
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.sd3_policy import RiskCompensator, compute_log_prob, transition_kl
from flow_grpo.stat_tracking import PerPromptStatTracker

GROUP = 4
PROMPTS_PER_STEP = 4
STEPS = 10
SEED = 42
WARMUP_STEPS = 10
ADV_CLIP_MAX = 5.
MAX_GRAD_NORM = 1.
CLIP_RANGE = 1e-4
EVAL_SPLITS = ("val_id", "test_comp_ood", "test_count_ood")
CFG = SimpleNamespace(train=SimpleNamespace(cfg=True), sample=SimpleNamespace(guidance_scale=4.5, noise_level=0.7))


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def gather(t):
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, t.contiguous())
    return torch.cat(parts)


def rollout(pipe, rows, seeds, device):
    prompts = [r["prompt"] for r in rows]
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        embeds, negative, pooled, pooled_neg = pipe.encode_prompt(
            prompt=prompts, prompt_2=None, prompt_3=None, device=device, max_sequence_length=128,
            do_classifier_free_guidance=True)
        images, latents, logs = pipeline_with_logprob(
            pipe, prompt_embeds=embeds, negative_prompt_embeds=negative, pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=pooled_neg, height=512, width=512, num_inference_steps=STEPS,
            guidance_scale=CFG.sample.guidance_scale, noise_level=CFG.sample.noise_level, max_sequence_length=128,
            generator=[torch.Generator(device=device).manual_seed(seed) for seed in seeds])
    sample = dict(latents=torch.stack(latents[:-1], 1), next_latents=torch.stack(latents[1:], 1),
                  timesteps=pipe.scheduler.timesteps.expand(len(rows), -1), old=torch.stack(logs, 1))
    return images, sample, torch.cat([negative, embeds]), torch.cat([pooled_neg, pooled])


def data(args, split):
    return [json.loads(line) for line in (args.dataset / f"{split}.jsonl").read_text().splitlines()]


def evaluate(args, pipe, device, rank):
    from PIL import Image
    if args.eval_adapter:
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, args.eval_adapter).eval()
    for split in args.eval_splits:
        prompts = data(args, split)
        for index in range(rank, len(prompts), dist.get_world_size()):
            row = prompts[index]
            folder = args.run / split / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            seeds = [int(row["id"][:12], 16) + k for k in range(args.eval_samples)]
            if (folder / "seeds.json").is_file():
                assert json.loads((folder / "seeds.json").read_text()) == seeds
                assert all((folder / f"{k}.png").is_file() for k in range(len(seeds)))
                continue
            width = max(len(seeds), args.eval_batch_width)
            render_seeds = [int(row["id"][:12], 16) + k for k in range(width)]
            images, *_ = rollout(pipe, [row] * width, render_seeds, device)
            for k, image in enumerate(images[:len(seeds)]):
                image.save(folder / f"{k}.png")
            save_json(folder / "seeds.json", seeds)
        dist.barrier()
        if rank == 0:
            print("IMAGES_READY", args.method, split, len(prompts)*args.eval_samples, flush=True)
    pipe.to("cpu")
    torch.cuda.empty_cache()
    rewards = FrozenRewards(args.models, args.owl, device)
    for split in args.eval_splits:
        prompts = data(args, split)
        directory = args.run / split
        directory.mkdir(exist_ok=True)
        for index in range(rank, len(prompts), dist.get_world_size()):
            row = prompts[index]
            folder = directory / row["id"]
            folder.mkdir(exist_ok=True)
            if (folder / "scores.json").is_file():
                continue
            seeds = [int(row["id"][:12], 16) + k for k in range(args.eval_samples)]
            rows = [row] * len(seeds)
            images = []
            for k in range(len(seeds)):
                with Image.open(folder / f"{k}.png") as image:
                    images.append(image.convert("RGB"))
            scores = rewards(images, rows)
            save_json(folder / "scores.json", [dict(**s, seed=seed, id=row["id"]) for s, seed in zip(scores, seeds)])
        dist.barrier()
        if rank == 0:
            scores = [s for r in prompts for s in json.loads((directory / r["id"] / "scores.json").read_text())]
            assert len(scores) == len(prompts) * args.eval_samples
            if split == "val_id" and args.method == "e0":
                raw = [s["pick"] for s in scores]
                mean, std = statistics.mean(raw), statistics.pstdev(raw)
                assert std > 0 and math.isfinite(std)
                save_json(args.run / "calibration.json", dict(mean=mean, std=std, q0=0., n=len(raw),
                          split=split, base=str(args.sd35), seed_rule="int(prompt_id[:12],16)+sample_index"))
            summary = {k: statistics.mean(s[k] for s in scores) for k in ("count_acc","rel_acc","joint_acc","pick")}
            save_json(directory / "owl_summary.json", dict(n=len(scores), **summary))
            print(split, summary, flush=True)


class Gardo:
    def __init__(self, models, device):
        import timm
        from flow_grpo.aesthetic_scorer import AestheticScorer
        import ImageReward
        self.risk = RiskCompensator()
        self.dino = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True,
                     pretrained_cfg_overlay={"file": str(models / "dino/model.safetensors")}).to(device).eval().requires_grad_(False)
        self.transform = timm.data.create_transform(**timm.data.resolve_model_data_config(self.dino), is_training=False)
        self.aesthetic = AestheticScorer(torch.float32, model_path=models / "aesthetic_clip").to(device).requires_grad_(False)
        # The ImageReward package resolves its Bert tokenizer relative to the current directory.
        self.image_reward = ImageReward.load(str(models / "imagereward/ImageReward.pt"), device=str(device),
                                             med_config=str(models / "imagereward/med_config.json")).eval().requires_grad_(False)
        self.reset = False
        self.last_reset = 0

    @torch.no_grad()
    def advantages(self, images, rows, counts, ids, device):
        features = gather(self.dino(torch.stack([self.transform(im) for im in images]).to(device)).float())
        aesthetic = gather(self.aesthetic(images).float())
        ir = gather(torch.tensor([self.image_reward.score(r["prompt"], im) for r, im in zip(rows, images)], device=device))
        ranks = [torch.argsort(torch.sort(v.cpu(), descending=True).indices) + 1 for v in (aesthetic, ir, counts)]
        discrepancy = (ranks[2] - (ranks[0]+ranks[1])/2).cpu().numpy()
        eligible = discrepancy[discrepancy >= 0]
        self.risk.update(eligible)
        gate = discrepancy > np.percentile(eligible, 100*(1-self.risk.beta))
        advantage = PerPromptStatTracker().update(ids.tolist(), counts[:, None].cpu().numpy(),
                                                  features.cpu().numpy(), type="gardo")
        return torch.as_tensor(advantage[:, 0], device=device).float(), torch.as_tensor(gate, device=device)


def adapter(pipe, method):
    modules = ["attn." + name for name in ("add_k_proj","add_q_proj","add_v_proj","to_add_out","to_k","to_out.0","to_q","to_v")]
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0., init_lora_weights="gaussian", target_modules=modules)
    pipe.transformer = get_peft_model(pipe.transformer.requires_grad_(False), cfg)
    if method == "gardo":
        pipe.transformer.add_adapter("old", cfg)
    pipe.transformer.set_adapter("default")
    for p in pipe.transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    pipe.transformer.enable_gradient_checkpointing()
    return pipe.transformer


@torch.no_grad()
def refresh(model):
    params = dict(model.named_parameters())
    for name, p in params.items():
        if ".old." in name:
            p.copy_(params[name.replace(".old.", ".default.")])


def replay_with_reference(policy, model, pipe, sample, j, embeds, pooled, reference):
    device_type = sample["latents"].device.type
    ref_mean = None
    # Separate autocast scopes keep the no-grad reference and its cached casts
    # out of the policy graph. Loss and backward run after both scopes close.
    if reference is not None:
        with torch.no_grad(), torch.autocast(device_type, dtype=torch.bfloat16):
            if reference == "frozen_pretrained":
                with model.disable_adapter():
                    ref_mean = compute_log_prob(model, pipe, sample, j, embeds, pooled, CFG)[2]
            elif reference == "old":
                model.set_adapter("old")
                try:
                    ref_mean = compute_log_prob(model, pipe, sample, j, embeds, pooled, CFG)[2]
                finally:
                    model.set_adapter("default")
            else:
                raise ValueError(f"Unknown reference {reference}")
    with torch.autocast(device_type, dtype=torch.bfloat16):
        _, logp, mean, std = compute_log_prob(policy, pipe, sample, j, embeds, pooled, CFG)
    return logp, mean, std, ref_mean


def train(args, pipe, rewards, device, rank):
    cal = json.loads(args.calibration.read_text())
    assert cal["split"] == "val_id" and cal["std"] > 0 and cal["q0"] == 0
    prompts = data(args, "train")
    model = adapter(pipe, args.method)
    ddp = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    active = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(active, lr=args.lr, weight_decay=1e-4)
    dual = Dual(eta=.1 if args.method in CONSTRAINED else 0., epsilon=args.epsilon)
    world = dist.get_world_size()
    groups_per_rank = PROMPTS_PER_STEP // world
    first_group = rank * groups_per_rank
    local_groups = range(first_group, first_group + groups_per_rank)
    transitions_per_rank = groups_per_rank * STEPS
    config = dict(method=args.method, lr=args.lr, warmup_steps=WARMUP_STEPS, beta_kl=args.beta_kl,
                  reference="adaptive_adapter_gated" if args.method == "gardo" else "frozen_pretrained",
                  adv_clip_max=ADV_CLIP_MAX, max_grad_norm=MAX_GRAD_NORM, clip_range=CLIP_RANGE,
                  num_inner_epochs=1, dual=asdict(dual), tau=.5, gamma=.1, lora_rank=32, lora_alpha=64,
                  world_size=world, prompt_groups=PROMPTS_PER_STEP, groups_per_rank=groups_per_rank,
                  group=GROUP, rollout_steps=STEPS, seed=SEED,
                  cfg=CFG.train.cfg, guidance_scale=CFG.sample.guidance_scale, noise_level=CFG.sample.noise_level)
    if args.checkpoint_every:
        config.update(lora_dropout=0., total_steps=args.steps, checkpoint_every=args.checkpoint_every,
                      recovery_every=20, backbone="stabilityai/stable-diffusion-3.5-medium",
                      nccl_algorithm=os.environ["NCCL_ALGO"], nccl_protocol=os.environ["NCCL_PROTO"],
                      nccl_channels=int(os.environ["NCCL_MAX_NCHANNELS"]))
        if args.method == "gardo":
            config.update(checkpoint_policy="official_ema", ema_decay=.9, ema_update_interval=8,
                          reference_reset_frequency=15, reference_kl_threshold=3e-4)
    if rank == 0:
        config_path = args.run / "training_config.json"
        if args.resume and config_path.is_file():
            assert json.loads(config_path.read_text()) == config, "Resume configuration differs from the original"
        else:
            save_json(config_path, config)
    gardo = Gardo(args.models, device) if args.method == "gardo" else None
    if gardo:
        refresh(model)
        if args.checkpoint_every:
            gardo.ema = EMAModuleWrapper(active, decay=.9, update_step_interval=8, device=device)
    trace = restore(args.run, model, optimizer, dual, gardo, config, device) if args.resume else []
    writer = SummaryWriter(args.run / "tensorboard", purge_step=len(trace)+1 if trace else None) if rank == 0 else None
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(len(trace), args.steps):
        dist.barrier()
        started = time.monotonic()
        lr = args.lr * min(1., (step + 1) / WARMUP_STEPS)
        for group in optimizer.param_groups:
            group["lr"] = lr
        choice = random.Random(SEED + step).sample(range(len(prompts)), PROMPTS_PER_STEP)
        model.eval()
        rollouts, scores = [], []
        for group_id in local_groups:
            rows = [prompts[choice[group_id]]] * GROUP
            seeds = [SEED + (step * PROMPTS_PER_STEP + group_id) * GROUP + k for k in range(GROUP)]
            images, sample, embeds, pooled = rollout(pipe, rows, seeds, device)
            rollouts.append((sample, embeds, pooled))
            scores.extend(rewards(images, rows))
        levels = noise_levels(pipe.scheduler).to(device)
        wc, wq = weights(args.method, levels)
        if args.method == "td_rcpo":
            assert wc[0] > .8 and wq[-1] > .8
        fields = ("r_count","r_rel","r_c","pick")
        global_scores = gather(torch.tensor([[s[f] for f in fields] for s in scores], device=device))
        counts = global_scores[:, 2]
        qs = (global_scores[:, 3] - cal["mean"]) / cal["std"]
        ids = torch.tensor(choice, device=device).repeat_interleave(GROUP)
        sl = slice(first_group * GROUP, local_groups.stop * GROUP)
        gate = torch.zeros_like(counts, dtype=torch.bool)
        if gardo:
            if gardo.reset or step - gardo.last_reset > 15:
                refresh(model)
                gardo.last_reset, gardo.reset = step, False
            ac, gate = gardo.advantages(images, rows, counts, ids, device)
        else:
            ac = group_normalize(counts, ids)
        eta = dual.eta if args.method in CONSTRAINED else 0.
        adv = routed_advantage(args.method, ac[sl], group_normalize(qs, ids)[sl], wc, wq, eta)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        kl_total = torch.zeros((), device=device)
        replay_deltas = []
        selected = gate[sl]
        reference = "frozen_pretrained" if gardo is None else ("old" if selected.any() else None)
        for transition in range(transitions_per_rank):
            group_index, j = divmod(transition, STEPS)
            sample, embeds, pooled = rollouts[group_index]
            group_slice = slice(group_index * GROUP, (group_index + 1) * GROUP)
            with ddp.no_sync() if transition+1 < transitions_per_rank else contextlib.nullcontext():
                logp, mean, std, ref_mean = replay_with_reference(ddp, model, pipe, sample, j, embeds, pooled, reference)
                delta = logp - sample["old"][:, j]
                replay_deltas.append(delta.detach())
                ratio = delta.exp()
                advantage = adv[group_slice, j].clamp(-ADV_CLIP_MAX, ADV_CLIP_MAX)
                loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1-CLIP_RANGE, 1+CLIP_RANGE)).mean()
                if ref_mean is not None:
                    if gardo:
                        mean, ref_mean, std = mean[selected], ref_mean[selected], std[selected]
                    kl = transition_kl(mean, ref_mean, std)
                    kl_total += kl.detach() / transitions_per_rank
                    loss = loss + args.beta_kl * kl
                (loss / transitions_per_rank).backward()
        all_deltas = gather(torch.cat(replay_deltas))
        ratios = all_deltas.exp().double()
        ratio_error = (ratios - 1.).abs().max().item()
        if not math.isfinite(ratio_error) or ratio_error > 1e-4:
            raise RuntimeError(f"Step {step+1}: on-policy replay ratio differs from 1 by {ratio_error}")
        grad = torch.nn.utils.clip_grad_norm_(active, MAX_GRAD_NORM, error_if_nonfinite=True)
        optimizer.step()
        dist.all_reduce(kl_total)
        kl_total /= dist.get_world_size()
        if gardo:
            gardo.reset = kl_total.item() > 3e-4
            if args.checkpoint_every:
                gardo.ema.step(active, step+1)
        q_bar = qs.mean().item()
        if args.method in CONSTRAINED:
            dual.update(q_bar)
        else:
            dual.ema = (1 - dual.beta) * dual.ema + dual.beta * q_bar
        torch.cuda.synchronize()
        elapsed = gather(torch.tensor([time.monotonic()-started], device=device)).max().item()
        memory = gather(torch.tensor([torch.cuda.max_memory_allocated(device)], device=device)).tolist()
        record = dict(step=step+1, method=args.method, sec_per_step=elapsed, peak_allocated_bytes=memory,
                      global_batch=counts.numel(), transition_ratios=ratios.numel(),
                      t_noise=levels.tolist(), grad_norm=grad.item(), eta_k=eta, eta_next=dual.eta if args.method in CONSTRAINED else 0.,
                      q_bar_k=q_bar, q_ema=dual.ema,
                      violation_rate=(qs < -dual.epsilon).float().mean().item(), w_c_early_mean=wc[levels>.5].mean().item(),
                      w_q_late_mean=wq[levels<=.5].mean().item(), wc_first=wc[0].item(), wq_last=wq[-1].item(),
                      lr=lr, beta_kl=args.beta_kl, kl=kl_total.item(), gated_samples=gate.sum().item(),
                      replay_logprob_max_abs=all_deltas.abs().max().item(), ratio_mean=ratios.mean().item(),
                      ratio_std=ratios.std(unbiased=False).item(), ratio_max_abs_error=ratio_error,
                      **{f:global_scores[:,i].mean().item() for i,f in enumerate(fields)})
        trace.append(record)
        if gardo:
            record.update(gardo_gate_fraction=float(gardo.risk.beta), gardo_reference_step=gardo.last_reset,
                          gardo_reset_next=bool(gardo.reset))
        if rank == 0:
            with (args.run / "steps.jsonl").open("a") as out:
                out.write(json.dumps(record, allow_nan=False)+"\n")
            for name, value in record.items():
                if isinstance(value, (int,float)):
                    writer.add_scalar(name, value, step+1)
            print(json.dumps(record, allow_nan=False), flush=True)
        if args.checkpoint_every and ((step+1) % 20 == 0 or (step+1) % args.checkpoint_every == 0):
            write_checkpoint(args.run, step+1, args.checkpoint_every, model, optimizer, dual, gardo,
                             trace, config, device)
    assert any(v["grad_norm"] > 0 for v in trace)
    if args.method in CONSTRAINED and not args.checkpoint_every:
        assert any(v["eta_next"] != v["eta_k"] for v in trace), "PI multiplier stayed fixed"
    if args.checkpoint_every:
        # Measure the saved policy after its final optimizer update using the same 16 training seeds.
        if gardo:
            gardo.ema.copy_ema_to(active, store_temp=False)
        step = args.steps - 1
        choice = random.Random(SEED + step).sample(range(len(prompts)), PROMPTS_PER_STEP)
        model.eval()
        guard_scores = []
        for group_id in local_groups:
            rows = [prompts[choice[group_id]]] * GROUP
            seeds = [SEED + (step * PROMPTS_PER_STEP + group_id) * GROUP + k for k in range(GROUP)]
            images, *_ = rollout(pipe, rows, seeds, device)
            guard_scores.extend((s["pick"], s["r_c"]) for s in rewards(images, rows))
        observed = gather(torch.tensor(guard_scores, device=device)).mean(0).tolist()
        if rank == 0:
            pick, rc = observed
            guard = dict(step=args.steps, n=16, batch="final train prompts and seeds after the update",
                         pick=pick, r_c=rc, pick_above_075=pick>.75, rc_above_010=rc>.10,
                         anomaly=not (pick>.75 and rc>.10))
            save_json(args.run / "guard.json", guard)
            print("GUARD", json.dumps(guard), flush=True)
    if rank == 0:
        writer.close()
        checkpoint = args.run / (f"step_{args.steps}" if args.save_training_state else "adapter")
        if not args.checkpoint_every:
            model.save_pretrained(checkpoint, selected_adapters=["default"])
        if args.save_training_state and not args.checkpoint_every:
            torch.save(dict(method=args.method, completed_steps=args.steps, optimizer=optimizer.state_dict(),
                            dual=asdict(dual), seed=SEED, config=config), checkpoint / "training_state.pt")
        save_json(args.run / "verified.json", dict(method=args.method, steps=len(trace), max_gpu_allocated_bytes=max(max(r["peak_allocated_bytes"]) for r in trace),
                  gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__), cuda=torch.version.cuda))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("e0", *METHODS), required=True)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta-kl", type=float, default=.04)
    p.add_argument("--epsilon", type=float, default=.5)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--sd35", type=Path, required=True)
    p.add_argument("--owl", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--eval-batch-width", type=int, default=0, help="Keep the generation batch shape fixed when retaining fewer seeds")
    p.add_argument("--eval-splits", nargs="+", choices=EVAL_SPLITS, default=EVAL_SPLITS)
    p.add_argument("--eval-adapter", type=Path, help="Evaluate this saved PEFT adapter with the E0 seed rule")
    p.add_argument("--save-training-state", action="store_true", help="Keep the final step's optimizer and PI state")
    p.add_argument("--gpu-family", choices=("h100", "rtx5090"), default="h100")
    args = p.parse_args()
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.beta_kl) and args.beta_kl > 0):
        p.error("Learning rate and KL coefficient must be finite and positive")
    if args.method == "e0" and args.eval_adapter is not None:
        p.error("E0 uses the pretrained base model")
    evaluation = args.method == "e0" or args.eval_adapter is not None
    if args.resume or args.checkpoint_every:
        if evaluation or not args.save_training_state or args.checkpoint_every <= 0 or args.steps % args.checkpoint_every:
            p.error("Resume and periodic checkpoints require a training run with a divisible checkpoint interval")
        os.environ.update(NCCL_ALGO="Ring", NCCL_PROTO="Simple", NCCL_MIN_NCHANNELS="1", NCCL_MAX_NCHANNELS="1",
                          CUDA_DEVICE_ORDER="PCI_BUS_ID")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        props = torch.cuda.get_device_properties(device)
        world = dist.get_world_size()
        assert int(os.environ["LOCAL_WORLD_SIZE"]) == torch.cuda.device_count()
        assert world == 4 or (world in (1, 2) and args.method == "flow_grpo" and args.gpu_family == "h100")
        if args.gpu_family == "h100":
            assert "H100" in props.name and props.total_memory > 70*2**30, props
        else:
            assert "5090" in props.name and props.total_memory > 28*2**30 and torch.cuda.is_bf16_supported(), props
        args.run.mkdir(parents=True, exist_ok=True)
        if args.checkpoint_every:
            assert world == 4 and args.gpu_family == "h100"
        if not evaluation and not args.resume and (args.run / "steps.jsonl").exists():
            raise FileExistsError("Use a fresh run directory for each training attempt")
        dist.barrier()
        if rank == 0:
            print("hardware", props.name, props.total_memory, "x", dist.get_world_size(), flush=True)
        torch.manual_seed(SEED)
        pipe = StableDiffusion3Pipeline.from_pretrained(args.sd35, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
        pipe.set_progress_bar_config(disable=True)
        pipe.scheduler.set_timesteps(STEPS, device=device)
        noise_levels(pipe.scheduler)
        if evaluation:
            evaluate(args, pipe, device, rank)
        else:
            train(args, pipe, FrozenRewards(args.models, args.owl, device), device, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
