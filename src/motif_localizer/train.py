import argparse
import os
import numpy as np
import tensorflow as tf
from .data import generate_dataset
from .model import build_model, compile_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--motif", type=str, default="TATAAA")
    p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--val-samples", type=int, default=4000)
    p.add_argument("--insertion-prob", type=float, default=0.5)
    p.add_argument("--jitter", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--presence-weight", type=float, default=1.0)
    p.add_argument("--position-weight", type=float, default=1.0)
    p.add_argument("--save-dir", type=str, default="runs/exp1")
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print("Generating data…")
    Xtr, ytr_p, ytr_pos = generate_dataset(args.samples, args.seq_len, args.motif,
                                           args.insertion_prob, args.jitter, seed=1337)
    Xva, yva_p, yva_pos = generate_dataset(args.val_samples, args.seq_len, args.motif,
                                           args.insertion_prob, args.jitter, seed=2025)

    model = build_model(args.seq_len)
    model = compile_model(model, lr=args.lr,
                          w_presence=args.presence_weight,
                          w_position=args.position_weight)

    ckpt_path = os.path.join(args.save_dir, "best.keras")
    ckpt = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_presence_out_auc",
                                             mode="max", save_best_only=True)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_presence_out_auc", mode="max",
                                         patience=3, restore_best_weights=True)

    history = model.fit(
        Xtr, {"presence_out": ytr_p, "pos_flat": ytr_pos},
        validation_data=(Xva, {"presence_out": yva_p, "pos_flat": yva_pos}),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=[ckpt]
    )

    model.save(os.path.join(args.save_dir, "final.keras"))
    with open(os.path.join(args.save_dir, "history.txt"), "w") as f:
        for k, v in history.history.items():
            f.write(f"{k}\t{v}\n")
    print(f"Saved best to {ckpt_path}")

if __name__ == "__main__":
    main()

