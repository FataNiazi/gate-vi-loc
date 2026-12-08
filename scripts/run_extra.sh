#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-config/default.yaml}"
WORKERS="${WORKERS:-6}"
SWEEP_FLIGHTS="${SWEEP_FLIGHTS:-flight-05a-ellipse flight-05p-ellipse flight-08a-lemniscate flight-08p-lemniscate flight-14a-trackRATM flight-14p-trackRATM}"

python scripts/pnp_common_frames.py --config "$CONFIG"
python scripts/run_experiments.py --config "$CONFIG" --exp noise outliers dropout \
    --flights $SWEEP_FLIGHTS --no-batch --seeds 0 1 2 --workers "$WORKERS"
python scripts/make_figures.py --config "$CONFIG"
