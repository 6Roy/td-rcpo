# Timestep-Disentangled Constrained Flow-GRPO

Code and supporting measurements for ME2502 final project on compositional image generation. TD-RCPO assigns more of the counting and spatial-relation reward to early denoising steps and more of the image-preference reward to later steps. Five methods trained for 400 updates each on Stable Diffusion 3.5 Medium with four H100 GPUs.

TD-RCPO scored **56.6%** on official GenEval, compared with **53.2%** for the pretrained model. On held-out object combinations it produced the exact counts in 13 of 400 images. Across the three custom splits, none of its 1,200 images satisfied both exact counts and the requested relation. The [results tables](results/final_suite/summary_tables.md) give the metrics for all six policies.

## Code and evidence

| Resource | Contents |
| --- | --- |
| [Training](src/scripts/train_counting.py) and [reward routing](src/flow_grpo/counting.py) | Flow-GRPO (E1), GARDO (E2), uniform RCPO (E3), TD-RCPO (E4), and reversed routing (E5). E0 is the pretrained reference. |
| [Training and evaluation prompts](src/dataset/hard_counting) | Training, ID validation, held-out category combinations, and higher-count tests. |
| [Independent evaluation](src/scripts/evaluate_all.py) | Mask2Former, official GenEval, preference metrics, diversity, and checkpoint evaluation. |
| [Official GenEval records](results/final_suite/public_geneval) | Task scores for 553 prompts and four seeds per policy, with individual image decisions. |
| [Per-prompt scores](results/final_suite/per_prompt_metrics.csv) and [bootstrap intervals](results/final_suite/paired_bootstrap.json) | Measurements and 1,000-resample paired intervals on the two OOD splits. |
| [Learning curves](results/final_suite/goodhart_curves.csv) and [dual trajectories](results/final_suite/dual_trajectory.csv) | Checkpoint accuracy and per-update multiplier records. |
| [Qualitative figure manifest](results/final_suite/showcase-prompts.json) | Prompts, shared seeds, image hashes, and evaluator decisions for all 54 selected tiles across Figures 5 and 6. |
| [Pilot records](results/stability) and [collapse diagnostics](results/val200/forensics_step1) | The two 50-step KL comparisons, earlier training traces, and pixel statistics. |

## Recompute the reported results

From the repository root, use Python 3 with NumPy installed.

```sh
python3 -m pip install numpy
python3 recompute.py
```

The script checks the file digests, recomputes the six official task means and overall scores, verifies custom split means and 90 paired OOD confidence intervals, and summarizes E4’s detected boxes. This check runs on CPU using only the published text records.

## Training environment

The [training settings](results/final_suite/e4/training_config.json) and [hardware record](results/final_suite/topology.json) describe the final runs. The code under `src/` is an overlay for [GARDO at the experiment revision](https://github.com/tinnerhrhe/GARDO/tree/ea6e560c4c6a359f0dca1bcc887a937333af124c). To assemble a training checkout in a separate directory, run the following from this repository.

```sh
git clone https://github.com/tinnerhrhe/GARDO.git ../td-rcpo-run/src
git -C ../td-rcpo-run/src checkout ea6e560c4c6a359f0dca1bcc887a937333af124c
cp -R src/. ../td-rcpo-run/src/
```

The [four-GPU launcher](src/scripts/single_node/counting_final_suite.sh) documents the training and evaluation commands. It expects a shared run directory with the training and independent detector environments, staged model weights, and an E0 calibration file. Stage the published [E0 calibration](results/final_suite/e0/calibration.json) at `results/phase12/e0/calibration.json` under the run directory. Obtain [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and the scorer weights from their upstream distributors. The [model preparation script](src/scripts/prepare_counting_models.py) lists the scorer dependencies. The official evaluator is [GenEval at the experiment revision](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f).

`TD_PROJECT_ROOT` selects the shared run directory, and `TD_OWL_MODEL` can override its `models/owlvit-base-patch32` directory. The [original source manifest](results/final_suite/source-manifest.json) records the experiment revisions. The public checkout uses portable paths in the launcher, worker, evaluation entry point, and result records. [SHA256SUMS](SHA256SUMS) covers this release.
