import argparse
import numpy as np
import tensorflow as tf
from .data import generate_dataset
from .utils import argmax_or_minus1, decode_onehot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--motif", type=str, default="TATAAA")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.ckpt, compile=False)

    X, y_p, y_pos = generate_dataset(args.n, args.seq_len, args.motif, seed=7)
    preds = model.predict(X, verbose=0)
    p_presence = preds["presence_out"].ravel()
    p_map = preds["pos_flat"]

    for i in range(args.n):
        seq = decode_onehot(X[i])
        true_has = int(y_p[i, 0])
        true_start = int(np.argmax(y_pos[i])) if true_has == 1 else -1
        pred_has = float(p_presence[i])
        pred_start = int(np.argmax(p_map[i]))
        print("-" * 80)
        print(f"Seq[{i}] has_motif(true)={true_has} start(true)={true_start}")
        print(f"Pred: presence={pred_has:.3f} start_idx={pred_start}")
        print(seq)
        # Show 20bp window around prediction
        L = len(seq)
        s = max(0, pred_start - 10)
        e = min(L, pred_start + 10)
        print("window:", seq[s:e])

if __name__ == "__main__":
    main()

