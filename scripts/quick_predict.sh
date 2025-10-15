#!/usr/bin/env bash
set -euo pipefail
python -m src.motif_localizer.predict --ckpt runs/tata128/best.keras --n 5 --seq-len 128
