import numpy as np
from typing import Tuple

DNA = np.array(list("ACGT"))
BASE_TO_IDX = {b: i for i, b in enumerate("ACGT")}


def random_background(seq_len: int) -> np.ndarray:
    return np.random.choice(DNA, size=seq_len)


def plant_motif(seq: np.ndarray, motif: str, allow: bool, jitter: int = 0) -> Tuple[np.ndarray, int]:
    if not allow:
        return seq, -1
    L = len(seq)
    m = len(motif)
    if m >= L:
        return seq, -1
    start = np.random.randint(0, L - m + 1)
    if jitter > 0:
        start = int(np.clip(start + np.random.randint(-jitter, jitter + 1), 0, L - m))
    seq[start:start + m] = list(motif)
    return seq, start


def one_hot_encode(seq: np.ndarray) -> np.ndarray:
    X = np.zeros((len(seq), 4), dtype=np.float32)
    for i, ch in enumerate(seq):
        X[i, BASE_TO_IDX[str(ch)]] = 1.0
    return X


def generate_dataset(n: int,
                     seq_len: int = 128,
                     motif: str = "TATAAA",
                     insertion_prob: float = 0.5,
                     jitter: int = 1,
                     seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, seq_len, 4), dtype=np.float32)
    y_presence = np.zeros((n, 1), dtype=np.float32)
    y_pos = np.zeros((n, seq_len), dtype=np.float32)

    for i in range(n):
        seq = random_background(seq_len)
        allow = rng.random() < insertion_prob
        seq, start = plant_motif(seq, motif, allow, jitter=jitter)
        X[i] = one_hot_encode(seq)
        if start >= 0:
            y_presence[i, 0] = 1.0
            y_pos[i, start] = 1.0
    return X, y_presence, y_pos

