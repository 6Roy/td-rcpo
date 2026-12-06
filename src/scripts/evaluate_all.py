"""Run the paired final suite, intermediate Goodhart curves and official GenEval on four H100s."""

import argparse
import math
import os
from pathlib import Path

from flow_grpo.counting import CONSTRAINED, Dual
from flow_grpo.counting_suite import METHODS, SPLITS, STEPS, image_run, lines, load, save, sha256
from counting_suite_workers import launch as launch_group


def verify_training(root):
    result = root / "results/final_suite"
    runs = {}
    for arm, method in METHODS.items():
        directory = result / arm
        verified, cfg = load(directory / "verified.json"), load(directory / "training_config.json")
        beta = 0.07 if method == "gardo" else 0.01
        fields = dict(
            method=method,
            world_size=4,
            groups_per_rank=1,
            prompt_groups=4,
            group=4,
            seed=42,
            lr=1e-4,
            beta_kl=beta,
            warmup_steps=10,
            adv_clip_max=5,
            max_grad_norm=1,
            lora_rank=32,
            lora_alpha=64,
            lora_dropout=0,
            cfg=True,
            guidance_scale=4.5,
            rollout_steps=10,
            total_steps=400,
            checkpoint_every=100,
            nccl_algorithm="Ring",
            nccl_protocol="Simple",
            nccl_channels=1,
            tau=0.5,
            gamma=0.1,
            reference="adaptive_adapter_gated" if arm == "e2" else "frozen_pretrained",
        )
        if arm == "e2":
            fields.update(
                checkpoint_policy="official_ema",
                ema_decay=0.9,
                ema_update_interval=8,
                reference_reset_frequency=15,
                reference_kl_threshold=3e-4,
            )
        assert all(cfg[k] == v for k, v in fields.items()) and verified["method"] == method
        assert verified["steps"] == 400 and "H100" in verified["gpu"]
        dual = Dual(eta=0.1 if method in CONSTRAINED else 0.0, epsilon=0.25)
        assert cfg["dual"] == vars(dual)
        records = lines(directory / "steps.jsonl")
        assert [r["step"] for r in records] == list(range(1, 401))
        for r in records:
            assert (
                r["global_batch"] == 16
                and r["transition_ratios"] == 160
                and len(r["peak_allocated_bytes"]) == 4
            )
            assert r["method"] == method and r["beta_kl"] == beta and r["ratio_max_abs_error"] <= 1e-4
            assert math.isclose(r["lr"], 1e-4 * min(1.0, r["step"] / 10))
            assert math.isfinite(r["grad_norm"]) and r["kl"] >= 0 and math.isfinite(r["kl"])
            assert math.isclose(dual.eta, r["eta_k"], abs_tol=1e-9)
            assert 0 < sum(x > 0.5 for x in r["t_noise"]) < 10
            if method in CONSTRAINED:
                dual.update(r["q_bar_k"])
            assert math.isclose(dual.eta, r["eta_next"], abs_tol=1e-9)
        hashes = {}
        for step in STEPS:
            checkpoint = directory / f"step_{step}"
            assert load(checkpoint / "complete.json")["completed_steps"] == step
            assert (checkpoint / "training_state.pt").stat().st_size > 0
            hashes[str(step)] = sha256(checkpoint / "adapter_model.safetensors")
        guard = load(directory / "guard.json")
        assert (
            guard["n"] == 16
            and guard["step"] == 400
            and guard["anomaly"] == (guard["pick"] <= 0.75 or guard["r_c"] <= 0.10)
        )
        runs[arm] = dict(
            training=cfg,
            runtime=verified,
            guard=guard,
            checkpoint_hashes=hashes,
            max_replay_error=max(r["ratio_max_abs_error"] for r in records),
            eta_at_steps={
                str(i): records[i - 1]["eta_next"] if i else records[0]["eta_k"] for i in (0, *STEPS)
            },
        )
    assert len({v["checkpoint_hashes"]["400"] for v in runs.values()}) == len(METHODS)
    assert (
        len(
            {
                (v["runtime"]["gpu"], v["runtime"]["torch_version"], v["runtime"]["cuda"])
                for v in runs.values()
            }
        )
        == 1
    )
    save(result / "training-audit.json", runs)
    return runs


def evaluate(root):
    runs = verify_training(root)
    result, scripts, runtime = root / "results/final_suite", root / "src/scripts", root / "runtime"
    py, detector = runtime / "td-train/bin/python", runtime / "td-geneval/bin/python"

    def launch(name, python, script, args, env_override=None):
        save(result / "phase4-status.json", {"stage": name})
        env = dict(os.environ)
        env.update(env_override or {})
        print("PHASE4", name, flush=True)
        launch_group(python, scripts / script, args, env)

    common = [
        "--models",
        root / "models",
        "--sd35",
        root / "models/sd35",
        "--owl",
        os.environ.get("TD_OWL_MODEL", root / "models/owlvit-base-patch32"),
        "--dataset",
        root / "src/dataset/hard_counting",
        "--eval-batch-width",
        4,
    ]
    plan = []
    for arm, method in METHODS.items():
        for step in (400, 100, 200, 300):
            run = image_run(root, arm, step)
            identity = dict(
                method=method,
                step=step,
                adapter_sha256=runs[arm]["checkpoint_hashes"][str(step)],
                render_batch_width=4,
                inference_steps=10,
                guidance_scale=4.5,
                noise_level=0.7,
            )
            if (run / "identity.json").is_file():
                assert load(run / "identity.json") == identity
            else:
                save(run / "identity.json", identity)
            folds = list(SPLITS) if step == 400 else ["val_id"]
            for n in (4, 2):
                pending = [
                    s
                    for s in folds
                    if (SPLITS[s][1] if step == 400 else 2) == n
                    and not (run / s / "owl_summary.json").is_file()
                ]
                if pending:
                    launch(
                        f"generate {arm} step {step} {' '.join(pending)}",
                        py,
                        "train_counting.py",
                        [
                            *common,
                            "--method",
                            method,
                            "--eval-adapter",
                            result / arm / f"step_{step}",
                            "--run",
                            run,
                            "--eval-samples",
                            n,
                            "--eval-splits",
                            *pending,
                        ],
                    )
            plan.append(dict(run=str(run), splits=folds))
    save(result / "detector-plan.json", plan)
    legacy_env = {
        "LD_LIBRARY_PATH": str(runtime / "td-geneval/lib/python3.10/site-packages/torch/lib")
        + ":"
        + os.getenv("LD_LIBRARY_PATH", "")
    }
    if any(
        not (Path(p["run"]) / s / "independent-summary.json").is_file() for p in plan for s in p["splits"]
    ):
        launch(
            "independent Mask2Former",
            detector,
            "score_counting_geneval.py",
            [
                "--dataset",
                root / "src/dataset/hard_counting",
                "--checkpoint",
                root / "models/geneval.pth",
                "--plan",
                result / "detector-plan.json",
            ],
            legacy_env,
        )
    if not (result / "audit/done.json").is_file():
        launch(
            "ImageReward HPSv2.1 DINOv3",
            py,
            "score_counting_audit.py",
            [root],
            {
                "PYTHONPATH": str(root / "src") + ":" + str(runtime / "audit-extra"),
                "HPS_ROOT": str(root / "cache/hps"),
            },
        )
        save(result / "audit/done.json", dict(arms=6, images=7200))
    if not (result / "public_geneval/benchmark.json").is_file():
        if not (result / "public_geneval/images-done.json").is_file():
            launch("official GenEval generation", py, "counting_public_geneval.py", [root, "generate"])
            save(result / "public_geneval/images-done.json", dict(arms=6, prompts=553, seeds=4, images=13272))
        launch(
            "official GenEval scoring",
            detector,
            "counting_public_geneval.py",
            [root, "score"],
            {**legacy_env, "PYTHONPATH": str(root / "src") + ":" + str(runtime / "phase4-site")},
        )
        from counting_public_geneval import summarize

        summarize(root)
    from report_counting_final import report

    report(root)
    save(result / "phase4-status.json", dict(stage="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    evaluate(args.root.resolve())
