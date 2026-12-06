# TD-RCPO on SD3.5-Medium

E0 is pretrained SD3.5-Medium. E1 is Flow-GRPO, E2 is GARDO, E3 is Uniform RCPO, E4 is TD-RCPO, and E5 reverses E4's timestep routing.

Five fresh 400-step runs used four H100s each, four prompts per update, four seeds per prompt and 10 denoising steps. Every run used the same four-rank NCCL ring with one process per GPU across 4 ACP workers. All runs used rank-32, alpha-64 LoRA with zero dropout, CFG 4.5 and a 10-step linear warmup to 0.0001. E1/E3/E4/E5 used a frozen base reference with a KL coefficient of 0.01. E2 used the GARDO GenEval SD3 configuration's gated coefficient of 0.07, adaptive reference and DINOv3 advantage shaping with the counting reward. Its published adapters use the authors' EMA with decay 0.9 and update interval 8. The optimizer resumes from the live policy.

PickScore violations are images below 0.811789, calibrated as the E0 validation mean minus 0.25 standard deviations. ImageReward participates in GARDO's uncertainty gate. HPSv2.1 is held out of all five training objectives. DINOv3 diversity is the mean pairwise cosine distance within each prompt, then averaged across prompts.

## val_id

| Method | Images | GenEval count | Relation | Joint | OWL reward | PickScore | Violation | ImageReward | HPSv2.1 | DINOv3 diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 400 | 3.50% | 9.75% | 0.75% | 0.3668 | 0.8202 | 44.25% | 0.0790 | 0.2593 | 0.3104 |
| E1 | 400 | 2.00% | 8.75% | 0.25% | 0.4100 | 0.8255 | 36.50% | 0.2630 | 0.2595 | 0.2541 |
| E2 | 400 | 2.50% | 10.75% | 0.00% | 0.3964 | 0.8231 | 42.25% | 0.1656 | 0.2617 | 0.2778 |
| E3 | 400 | 0.00% | 2.25% | 0.00% | 0.1569 | 0.7709 | 90.25% | -1.3449 | 0.1889 | 0.3251 |
| E4 | 400 | 2.75% | 8.00% | 0.00% | 0.4219 | 0.8294 | 33.00% | 0.2567 | 0.2651 | 0.2683 |
| E5 | 400 | 2.50% | 8.00% | 0.50% | 0.3601 | 0.8210 | 45.50% | 0.0481 | 0.2557 | 0.2859 |

## test_comp_ood

| Method | Images | GenEval count | Relation | Joint | OWL reward | PickScore | Violation | ImageReward | HPSv2.1 | DINOv3 diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 400 | 2.75% | 7.25% | 0.75% | 0.3442 | 0.8255 | 39.75% | 0.1117 | 0.2581 | 0.3512 |
| E1 | 400 | 2.25% | 9.50% | 0.75% | 0.3495 | 0.8303 | 34.50% | 0.2571 | 0.2560 | 0.2998 |
| E2 | 400 | 2.00% | 9.25% | 0.50% | 0.3934 | 0.8284 | 36.50% | 0.2947 | 0.2605 | 0.3188 |
| E3 | 400 | 0.00% | 0.75% | 0.00% | 0.1142 | 0.7771 | 87.00% | -1.3850 | 0.1895 | 0.3464 |
| E4 | 400 | 3.25% | 8.00% | 0.00% | 0.3880 | 0.8359 | 28.75% | 0.3483 | 0.2645 | 0.3013 |
| E5 | 400 | 2.25% | 7.00% | 0.25% | 0.3866 | 0.8283 | 36.75% | 0.1335 | 0.2540 | 0.3101 |

## test_count_ood

| Method | Images | GenEval count | Relation | Joint | OWL reward | PickScore | Violation | ImageReward | HPSv2.1 | DINOv3 diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 400 | 0.00% | 4.75% | 0.00% | 0.3187 | 0.8163 | 48.50% | 0.1609 | 0.2570 | 0.3100 |
| E1 | 400 | 0.00% | 3.50% | 0.00% | 0.3654 | 0.8221 | 39.25% | 0.4111 | 0.2582 | 0.2604 |
| E2 | 400 | 0.00% | 6.00% | 0.00% | 0.3623 | 0.8190 | 45.00% | 0.3634 | 0.2602 | 0.2670 |
| E3 | 400 | 0.00% | 0.25% | 0.00% | 0.0979 | 0.7616 | 95.50% | -1.4005 | 0.1818 | 0.3335 |
| E4 | 400 | 0.25% | 7.50% | 0.00% | 0.3831 | 0.8246 | 37.00% | 0.3949 | 0.2639 | 0.2608 |
| E5 | 400 | 0.00% | 5.75% | 0.00% | 0.3328 | 0.8159 | 49.25% | 0.1220 | 0.2533 | 0.2822 |

## Official GenEval

Each method generated four images for each of the same 553 public prompts. Overall is the unweighted mean of all six official task scores.

| Method | Single object | Two objects | Counting | Colors | Position | Color attribution | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 95.31% | 56.06% | 38.44% | 72.61% | 21.00% | 35.75% | 53.19% |
| E1 | 90.31% | 54.80% | 40.00% | 68.62% | 20.00% | 34.00% | 51.29% |
| E2 | 95.00% | 57.32% | 42.50% | 75.80% | 20.00% | 37.50% | 54.69% |
| E3 | 48.44% | 4.80% | 7.50% | 32.98% | 2.50% | 3.00% | 16.54% |
| E4 | 93.44% | 66.16% | 45.62% | 71.01% | 23.25% | 40.00% | 56.58% |
| E5 | 90.62% | 49.75% | 35.62% | 69.95% | 16.50% | 28.50% | 48.49% |

## Paired OOD comparisons

Each entry is E4 minus the named comparator, followed by its percentile 95% interval from 1,000 paired prompt bootstrap resamples (seed 42). Both images of a prompt stay together. Accuracy and violation differences are in percentage points. All five training runs used a single shared training seed, so these intervals quantify variation across test prompts for the fitted checkpoints.

### test_comp_ood

| Metric | E4 − E0 | E4 − E1 | E4 − E2 | E4 − E3 | E4 − E5 |
|---|---:|---:|---:|---:|---:|
| count_acc | +0.50 [-1.50, +2.75] | +1.00 [-0.75, +2.75] | +1.25 [-0.75, +3.25] | +3.25 [+1.75, +5.00] | +1.00 [-0.75, +2.76] |
| rel_acc | +0.75 [-2.00, +3.50] | -1.50 [-4.75, +1.25] | -1.25 [-4.50, +1.50] | +7.25 [+4.25, +10.25] | +1.00 [-2.25, +4.00] |
| joint_acc | -0.75 [-1.75, +0.00] | -0.75 [-1.75, +0.00] | -0.50 [-1.25, +0.00] | +0.00 [+0.00, +0.00] | -0.25 [-0.75, +0.00] |
| r_c | +0.0437 [+0.0159, +0.0736] | +0.0385 [+0.0120, +0.0669] | -0.0055 [-0.0343, +0.0234] | +0.2737 [+0.2412, +0.3058] | +0.0014 [-0.0248, +0.0294] |
| pick | +0.0104 [+0.0080, +0.0129] | +0.0056 [+0.0029, +0.0082] | +0.0075 [+0.0051, +0.0101] | +0.0588 [+0.0551, +0.0628] | +0.0076 [+0.0050, +0.0104] |
| violation_rate | -11.00 [-14.75, -7.50] | -5.75 [-9.75, -2.00] | -7.75 [-12.25, -3.50] | -58.25 [-63.50, -52.99] | -8.00 [-12.25, -3.99] |
| imagereward | +0.2366 [+0.1456, +0.3351] | +0.0912 [-0.0148, +0.2089] | +0.0536 [-0.0411, +0.1568] | +1.7333 [+1.5834, +1.8866] | +0.2147 [+0.1098, +0.3277] |
| hpsv21 | +0.0063 [+0.0042, +0.0086] | +0.0085 [+0.0062, +0.0109] | +0.0040 [+0.0019, +0.0063] | +0.0749 [+0.0713, +0.0784] | +0.0105 [+0.0084, +0.0129] |
| diversity | -0.0499 [-0.0670, -0.0319] | +0.0015 [-0.0171, +0.0187] | -0.0175 [-0.0354, -0.0008] | -0.0450 [-0.0692, -0.0230] | -0.0088 [-0.0273, +0.0084] |

### test_count_ood

| Metric | E4 − E0 | E4 − E1 | E4 − E2 | E4 − E3 | E4 − E5 |
|---|---:|---:|---:|---:|---:|
| count_acc | +0.25 [+0.00, +0.75] | +0.25 [+0.00, +0.75] | +0.25 [+0.00, +0.75] | +0.25 [+0.00, +0.75] | +0.25 [+0.00, +0.75] |
| rel_acc | +2.75 [-0.01, +5.50] | +4.00 [+1.25, +6.75] | +1.50 [-1.51, +4.50] | +7.25 [+4.75, +10.00] | +1.75 [-1.25, +4.75] |
| joint_acc | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| r_c | +0.0644 [+0.0375, +0.0897] | +0.0177 [-0.0065, +0.0416] | +0.0208 [-0.0036, +0.0451] | +0.2852 [+0.2574, +0.3147] | +0.0503 [+0.0254, +0.0737] |
| pick | +0.0083 [+0.0058, +0.0107] | +0.0025 [+0.0001, +0.0050] | +0.0056 [+0.0033, +0.0079] | +0.0630 [+0.0586, +0.0674] | +0.0087 [+0.0066, +0.0110] |
| violation_rate | -11.50 [-16.75, -6.50] | -2.25 [-7.00, +2.75] | -8.00 [-12.50, -3.00] | -58.50 [-64.00, -52.99] | -12.25 [-17.00, -7.75] |
| imagereward | +0.2339 [+0.1289, +0.3429] | -0.0162 [-0.1197, +0.0965] | +0.0314 [-0.0786, +0.1308] | +1.7954 [+1.6527, +1.9442] | +0.2728 [+0.1621, +0.3928] |
| hpsv21 | +0.0068 [+0.0044, +0.0091] | +0.0057 [+0.0034, +0.0082] | +0.0036 [+0.0018, +0.0055] | +0.0821 [+0.0779, +0.0863] | +0.0105 [+0.0085, +0.0127] |
| diversity | -0.0492 [-0.0697, -0.0284] | +0.0004 [-0.0189, +0.0200] | -0.0063 [-0.0215, +0.0104] | -0.0728 [-0.0959, -0.0471] | -0.0214 [-0.0388, -0.0027] |

## End-of-run guards and dual multipliers

The guard rescored the last 16 training prompt/seed pairs after the final optimizer update. Each run proceeded to its successor regardless of this guard. We also checked the same thresholds (mean PickScore > 0.75 and OWL reward > 0.10) on all 400 validation images from each final policy.

| Method | Guard PickScore | Guard OWL reward | Training guard | Validation guard | η step 0 / 100 / 200 / 300 / 400 |
|---|---:|---:|---|---|---|
| E1 | 0.8330 | 0.5135 | Passed | Passed | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 |
| E2 | 0.8261 | 0.4181 | Passed | Passed | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 |
| E3 | 0.7733 | 0.1576 | Passed | Passed | 0.100 / 0.000 / 0.000 / 0.000 / 0.559 |
| E4 | 0.8397 | 0.4695 | Passed | Passed | 0.100 / 0.053 / 0.454 / 0.555 / 0.090 |
| E5 | 0.8254 | 0.3789 | Passed | Passed | 0.100 / 0.000 / 0.006 / 0.000 / 0.000 |

A positive multiplier gives the quality advantage a nonzero coefficient in the policy update. Counts below use the multiplier applied at the start of each update.

| Method | Updates with η > 0 | Updates at cap | Peak η applied |
|---|---:|---:|---:|
| E3 | 189 / 400 | 0 | 0.5308 |
| E4 | 400 / 400 | 0 | 0.6284 |
| E5 | 165 / 400 | 0 | 0.1229 |

## Figures and underlying records

The Goodhart curve compares exact joint counting-and-relation accuracy from OWL-ViT and GenEval on identical pairs of seeds from all 100 validation prompts. The trained OWL reward is continuous and is stored separately in the curve data. [Learning curves](goodhart_curves.csv) · [Dual trajectories](dual_trajectory.csv)

[Paired bootstrap results](paired_bootstrap.json) · [Per-prompt measurements](per_prompt_metrics.csv) · [Official benchmark](public_geneval/benchmark.json) · [Figure 5 prompts and evaluator records](showcase-prompts.json)
