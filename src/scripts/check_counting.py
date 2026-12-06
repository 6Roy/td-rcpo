"""Regression assertions for genuine SD3 scheduler orientation and objective wiring."""
import argparse
import math
import json
from pathlib import Path
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from flow_grpo.counting import CONSTRAINED, Dual, box_scores, group_normalize, noise_levels, routed_advantage, weights


def check(path):
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler")
    scheduler.set_timesteps(10)
    t = noise_levels(scheduler)
    wc, wq = weights("td_rcpo", t)
    rev, _ = weights("reversed_td_rcpo", t)
    assert wc[0] > 0.8 and wq[-1] > 0.8 and torch.allclose(wq, rev, atol=1e-6)
    uniform = weights("uniform_rcpo", t)
    assert all(torch.equal(v, torch.ones_like(t)) for v in uniform)
    scheduler.timesteps = scheduler.timesteps.flip(0)
    # The scheduler's own index lookup uses its timesteps, so permute both to
    # construct the invalid physical schedule the orientation check must reject.
    scheduler.sigmas = torch.cat([scheduler.sigmas[:-1].flip(0), scheduler.sigmas[-1:]])
    try:
        noise_levels(scheduler)
    except AssertionError:
        pass
    else:
        raise AssertionError("Inverted scheduler accepted")
    values = group_normalize(torch.tensor([0.,3.,0.,5.]), torch.tensor([0,1,0,1]))
    assert torch.isfinite(values).all() and values[0] == values[2] == 0 and values[1] < 0 < values[3]
    left, right = [[0,0,1,1]], [[2,0,3,1]]
    assert box_scores(left,right,[1,1],"left")["r_c"] == 1
    assert box_scores(right,left,[1,1],"left")["r_rel"] == 0
    assert box_scores([],right,[2,2],"above")["r_rel"] == 0
    pi = Dual()
    pi.update(-1.)
    assert math.isclose(pi.ema,-0.1) and math.isclose(pi.eta,0.106)
    ac, aq = torch.tensor([-1., 2.]), torch.tensor([2., -1.])
    for method in CONSTRAINED:
        wc_test, wq_test = weights(method, t)
        for eta in (0., .1, 2.):
            adv = routed_advantage(method, ac, aq, wc_test, wq_test, eta)
            expected = (wc_test * ac[:, None] + eta * wq_test * aq[:, None]) / (wc_test + eta * wq_test + 1e-8)
            torch.testing.assert_close(adv, expected)
            assert adv.min() >= -1.000001 and adv.max() <= 2.000001
    assert torch.equal(routed_advantage("flow_grpo", ac, aq, *weights("flow_grpo", t), 0), ac[:, None].expand(-1, len(t)))
    print("scheduler and objective assertions passed", dict(t_noise=t.tolist(), wc_first=wc[0].item(), wq_last=wq[-1].item()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sd35")
    p.add_argument("--replay-prompt-file", type=Path, help="Also check a real rollout, replay and LoRA backward on CUDA")
    p.add_argument("--replay-device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    check(args.sd35)
    if args.replay_prompt_file:
        from diffusers import StableDiffusion3Pipeline
        from train_counting import adapter, rollout, replay_with_reference
        from flow_grpo.sd3_policy import transition_kl
        device = torch.device(args.replay_device)
        torch.manual_seed(42)
        pipe = StableDiffusion3Pipeline.from_pretrained(args.sd35, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
        pipe.set_progress_bar_config(disable=True)
        model = adapter(pipe, "flow_grpo")
        row = json.loads(args.replay_prompt_file.read_text().splitlines()[0])
        model.eval()
        images, sample, embeds, pooled = rollout(pipe, [row], [42], device)
        assert images[0].size == (512, 512)
        pipe.text_encoder = pipe.text_encoder_2 = pipe.text_encoder_3 = None
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=1e-4)
        refs = {}
        for j in (0, 9):
            logp, mean, std, refs[j] = replay_with_reference(model, model, pipe, sample, j, embeds, pooled, "frozen_pretrained")
            ratio = (logp - sample["old"][:, j]).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-4, rtol=0.)
            assert transition_kl(mean.detach(), refs[j], std).item() == 0.
            (-ratio.mean() / 2).backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        assert norm > 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        penalties = []
        for j in (0, 9):
            _, mean, std, reference = replay_with_reference(model, model, pipe, sample, j, embeds, pooled, "frozen_pretrained")
            torch.testing.assert_close(reference, refs[j], atol=0., rtol=0.)
            kl = transition_kl(mean, reference, std)
            penalties.append(kl.item())
            (.04 * kl / 2).backward()
        anchor_grad = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True).item()
        assert max(penalties) > 0 and anchor_grad > 0, f"Missing KL gradient: {penalties=}, {anchor_grad=}"
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        print("E1 SD3 reference and replay verified", {"kl_early_late": penalties, "anchor_grad": anchor_grad}, flush=True)
