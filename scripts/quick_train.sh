#!/usr/bin/env bash
set -euo pipefail
python -m src.motif_localizer.train --seq-len 128 --motif TATAAA \
  --samples 20000 --val-samples 4000 --epochs 10 --batch-size 128 \
  --save-dir runs/tata128
