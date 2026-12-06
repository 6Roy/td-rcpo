#!/usr/bin/env bash
# Four-H100 production suite. The shared run directories also serve a restarted worker.
set -euo pipefail
root="${TD_PROJECT_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
export TD_PROJECT_ROOT="$root"
src="$root/src"
result="$root/results/final_suite"
mkdir -p "$result"
cd "$root/runtime"
export PYTHONPATH="$src" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$root/runtime/tmp" XDG_CACHE_HOME="$root/cache"
export HF_HOME="$root/cache/huggingface" TORCH_HOME="$root/cache/torch" TRITON_CACHE_DIR="$root/cache/triton"
export CUDA_CACHE_PATH="$root/cache/cuda" MPLCONFIGDIR="$root/cache/matplotlib" WANDB_MODE=disabled
py="$root/runtime/td-train/bin/python"
if [[ -z "${TD_SUITE_CONTROL:-}" ]]; then
    exec python3 "$src/scripts/counting_suite_workers.py" worker
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee -a "$result/hardware.log"
for ((attempt=0; attempt<180; attempt++)); do
    [[ -s "$result/training.ready" ]] && break
    sleep 5
done
test -s "$result/training.ready"
launcher=(python3 "$src/scripts/counting_suite_workers.py" launch)
"${launcher[@]}" "$py" "$src/scripts/counting_suite_workers.py" verify
common=(--models "$root/models" --sd35 "$root/models/sd35" --owl "${TD_OWL_MODEL:-$root/models/owlvit-base-patch32}"
        --dataset "$src/dataset/hard_counting" --calibration "$root/results/phase12/e0/calibration.json"
        --steps 400 --lr 1e-4 --epsilon 0.25 --checkpoint-every 100 --resume --save-training-state)
methods=(flow_grpo gardo uniform_rcpo td_rcpo reversed_td_rcpo)
for index in "${!methods[@]}"; do
    run="$result/e$((index+1))"
    mkdir -p "$run"
    [[ -s "$run/verified.json" && -s "$run/guard.json" ]] && continue
    beta=0.01
    [[ "${methods[index]}" == gardo ]] && beta=0.07
    "${launcher[@]}" "$py" "$src/scripts/train_counting.py" \
        "${common[@]}" --method "${methods[index]}" --beta-kl "$beta" --run "$run" 2>&1 | tee -a "$run/console.log"
    test -s "$run/verified.json" && test -s "$run/guard.json"
done
test -s "$src/scripts/evaluate_all.py"
exec "$py" "$src/scripts/evaluate_all.py" "$root" 2>&1 | tee -a "$result/phase4.log"
