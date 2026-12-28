#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-0}"
AUTO_SHUTDOWN="${2:-}"
CONFIG="configs/autodl_a800_1b.yaml"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

source .venv/bin/activate
SAVE_DIR=$(python -c "import yaml; print(yaml.safe_load(open('${CONFIG}')).get('save_dir', 'runs/autodl_1b'))")

CKPTS=()
for ALGO in ppo_rnn ppo_ssm ppo_hierarchical ppo_rnn_goexplore; do
    bash autodl/run_experiment.sh "${ALGO}" "${CONFIG}" "${SEED}"
    CKPTS+=("${SAVE_DIR}/${ALGO}_seed${SEED}/best")
done

python -m rl.eval_agent \
    --checkpoints "${CKPTS[@]}" \
    --episodes 64 \
    --max-steps 10000 \
    --out "${SAVE_DIR}/eval_comparison_seed${SEED}.png"

python -m rl.plot_results \
    --runs-dir "${SAVE_DIR}" \
    --out "${SAVE_DIR}/train_comparison_seed${SEED}.png" \
    --eval-out "${SAVE_DIR}/eval_comparison_seed${SEED}.png"

if [ "${AUTO_SHUTDOWN}" = "--auto-shutdown" ]; then
    /usr/bin/shutdown || shutdown -h now
fi
