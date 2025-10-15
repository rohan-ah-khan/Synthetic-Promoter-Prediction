# Synthetic-Promoter-Prediction

## Overview
- Generates **synthetic DNA sequences** of length `L`.
- Trains a compact **1D CNN** to learn two things simultaneously:
  1) **Presence** — does the sequence contain the motif (default: TATA box `TATAAA`)? (`0/1`)
  2) **Position** — where the **start index** of the motif occurs (per-base map).
- Evaluates and saves models; runs a small inference demo that prints predictions and windows around the predicted start.

---

**Key options**
- `--seq-len INT` (default: `128`) — sequence length `L`.
- `--motif STR` (default: `TATAAA`) — motif string to plant.
- `--samples INT` (default: `20000`) — number of training examples.
- `--val-samples INT` (default: `4000`) — number of validation examples.
- `--insertion-prob FLOAT` (default: `0.5`) — probability a sequence contains the motif.
- `--jitter INT` (default: `1`) — max positional offset added to the sampled start.
- `--batch-size INT` (default: `128`)
- `--epochs INT` (default: `10`)
- `--lr FLOAT` (default: `1e-3`)
- `--presence-weight FLOAT` (default: `1.0`) — loss weight for presence head.
- `--position-weight FLOAT` (default: `1.0`) — loss weight for position head.
- `--save-dir PATH` (default: `runs/exp1`) — where to save checkpoints and logs.

**Example**
```bash
python -m src.motif_localizer.train \
--seq-len 128 --motif TATAAA --samples 20000 --val-samples 4000 \
--insertion-prob 0.6 --jitter 2 --epochs 12 --batch-size 128 \
--presence-weight 1.0 --position-weight 1.0 --save-dir runs/tata128
```

### Inference
```bash
python -m src.motif_localizer.predict --ckpt runs/tata128/best.keras --n 8 --seq-len 128
```
**Options**
- `--ckpt PATH` (required) — path to a saved `.keras` model file.
- `--n INT` (default: `5`) — number of sequences to test.
- `--seq-len INT` (default: `128`) — sequence length used for generation.
- `--motif STR` (default: `TATAAA`) — motif to plant in the demo sequences.

---

## Outputs you should expect
- After training (`train.py`):
  - `runs/…/best.keras` — best-performing model (recommended for inference).
  - `runs/…/final.keras` — last epoch snapshot.
  - `runs/…/history.txt` — one line per metric with the full time-series (can be plotted).
- During inference (`predict.py`): printed table-like logs per sequence:
  - `has_motif(true)=0/1`, `start(true)=index|-1`, `presence(pred)=p`, `start_idx(pred)=i`.
  - full sequence and a local window around `start_idx(pred)` for quick sanity checks.

## Run Locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train on synthetic data
python -m src.motif_localizer.train --seq-len 128 --motif TATAAA \
  --samples 20000 --val-samples 4000 --epochs 10 --batch-size 128 \
  --save-dir runs/tata128

# Predict with the best checkpoint
python -m src.motif_localizer.predict --ckpt runs/tata128/best.keras --n 8 --seq-len 128
```
