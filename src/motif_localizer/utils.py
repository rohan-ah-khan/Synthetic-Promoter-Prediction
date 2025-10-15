import numpy as np

def decode_onehot(Xrow: np.ndarray) -> str:
    idx_to_base = np.array(list("ACGT"))
    return "".join(idx_to_base[np.argmax(Xrow, axis=-1)])


def argmax_or_minus1(arr: np.ndarray) -> int:
    idx = int(np.argmax(arr))
    return idx

