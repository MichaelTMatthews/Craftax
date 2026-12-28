#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
fi

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -U "jax[cuda12]"
pip install -e "." matplotlib pyyaml

python -c "import jax; devs = jax.devices(); print(devs); assert any(d.platform == 'gpu' for d in devs)"
