#!/usr/bin/env bash
set -euo pipefail

ALGO="${1:-ppo_rnn}"
CONFIG="${2:-configs/autodl_a800_1b.yaml}"
SEED="${3:-0}"
AUTO_SHUTDOWN="${4:-}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

source .venv/bin/activate

export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export PYTHONUNBUFFERED=1

mkdir -p logs
python -m "rl.${ALGO}" --config "${CONFIG}" --seed "${SEED}" 2>&1 | tee "logs/${ALGO}_seed${SEED}.log"

SAVE_DIR=$(python -c "import yaml; print(yaml.safe_load(open('${CONFIG}')).get('save_dir', 'runs/autodl_1b'))")
RUN_DIR="${SAVE_DIR}/${ALGO}_seed${SEED}"

python -m rl.eval_agent \
    --checkpoints "${RUN_DIR}/best" \
    --episodes 64 \
    --max-steps 10000 \
    --out "${RUN_DIR}/eval_plots.png"

if [ "${AUTO_SHUTDOWN}" = "--auto-shutdown" ]; then
    /usr/bin/shutdown || shutdown -h now
fi
