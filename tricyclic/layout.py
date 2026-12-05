"""Tricyclic slot layout, mirroring Lawrence's ``src/tricyclic_encoding.cpp``.

Slot k of a ciphertext holds T[k mod d0][k mod d1][k mod d2]. With the
dimensions pairwise coprime this is a bijection over k < d0*d1*d2 (CRT).
Slots past the layout's end hold zeros.

Example, shape (2, 3): slot 0..5 hold (0,0) (1,1) (0,2) (1,0) (0,1) (1,2).
"""

from math import gcd, prod

import numpy as np

SLOTS = 32768

# BERT-base shapes (tricycle include/transformer_params.h:6-17, transformer.cpp).
TOKENS_PER_BLOCK = 33          # MAX_TOKENS_PER_BLK
N_TOKEN_BLOCKS = 4             # 128 tokens padded to 132
D_MODEL = 768
D_MODEL_TRICYC = 769           # 768 features + 1 zero pad feature
N_HEAD = 12
N_HEAD_TRICYC = 13             # 12 heads + 1 zero pad head
ATTENTION_RESHAPE = 2          # structural pad keys per key block
HIDDEN = (1, TOKENS_PER_BLOCK, D_MODEL_TRICYC)                         # 25,377 slots
SCORES = (N_HEAD_TRICYC, TOKENS_PER_BLOCK, TOKENS_PER_BLOCK + ATTENTION_RESHAPE)  # 15,015
QKV = (N_HEAD_TRICYC, TOKENS_PER_BLOCK, 34)                            # D_K_TRICYC


def check_shape(shape, slots=SLOTS):
    """Raise unless dims are pairwise coprime and the layout fits in `slots`.

    Stricter than Lawrence's ``are_coprime``, which only checks that the gcd
    of all dims together is 1: (2, 4, 3) passes there but repeats entries.
    """
    shape = tuple(int(d) for d in shape)
    if any(d < 1 for d in shape):
        raise ValueError(f"dims must be positive: {shape}")
    for i in range(len(shape)):
        for j in range(i + 1, len(shape)):
            if gcd(shape[i], shape[j]) != 1:
                raise ValueError(f"dims {shape[i]} and {shape[j]} of {shape} are not coprime")
    if prod(shape) > slots:
        raise ValueError(f"layout {shape} has {prod(shape)} entries, more than {slots} slots")
    return shape


def index_arrays(shape):
    """For each layout slot k, the tuple of index arrays (k mod d for d in shape)."""
    shape = check_shape(shape)
    k = np.arange(prod(shape))
    return tuple(k % d for d in shape)


def slot_of(index, shape):
    """The slot k holding entry `index` (CRT)."""
    shape = check_shape(shape)
    n = prod(shape)
    k = 0
    for i, d in zip(index, shape):
        if not 0 <= i < d:
            raise IndexError(f"index {index} out of range for {shape}")
        m = n // d
        k += i * m * pow(m, -1, d)
    return k % n


def index_of(slot, shape):
    """The entry index held by slot `slot`."""
    shape = check_shape(shape)
    if not 0 <= slot < prod(shape):
        raise IndexError(f"slot {slot} is outside layout {shape}")
    return tuple(slot % d for d in shape)


def encode(tensor, slots=SLOTS):
    """Tensor of a coprime shape -> slot vector of length `slots`, zeros past the layout."""
    tensor = np.asarray(tensor)
    idx = index_arrays(tensor.shape)
    out = np.zeros(slots, dtype=np.result_type(tensor.dtype, np.float64))
    out[: idx[0].size] = tensor[idx]
    return out


def decode(vec, shape):
    """Slot vector -> tensor of `shape` (reads only the layout slots)."""
    idx = index_arrays(shape)
    vec = np.asarray(vec)
    out = np.zeros(shape, dtype=vec.dtype)
    out[idx] = vec[: idx[0].size]
    return out


def layout_mask(shape, keep=None, slots=SLOTS):
    """1.0 on layout slots, 0.0 elsewhere.

    `keep`, if given, is called with the index arrays and returns a boolean
    array; only those entries get 1.0 (e.g. real features only, no pad).
    """
    idx = index_arrays(shape)
    on = np.ones(idx[0].size, dtype=bool) if keep is None else np.asarray(keep(*idx), dtype=bool)
    out = np.zeros(slots)
    out[: idx[0].size] = on
    return out


# --- BERT-base packing -------------------------------------------------------

def pack_hidden(x):
    """Hidden state (n_tokens <= 132, 768) -> 4 slot vectors, one per 33-token block.

    Block b, entry (0, t, f) holds x[33b + t, f]. The pad feature 768 and pad
    tokens are zero. A token's features sit every 33 slots.
    """
    x = np.asarray(x)
    n, d = x.shape
    if d != D_MODEL or n > TOKENS_PER_BLOCK * N_TOKEN_BLOCKS:
        raise ValueError(f"expected (<= 132, 768), got {x.shape}")
    padded = np.zeros((TOKENS_PER_BLOCK * N_TOKEN_BLOCKS, D_MODEL_TRICYC), dtype=x.dtype)
    padded[:n, :D_MODEL] = x
    return [encode(padded[b * TOKENS_PER_BLOCK:(b + 1) * TOKENS_PER_BLOCK][None])
            for b in range(N_TOKEN_BLOCKS)]


def unpack_hidden(cts, n_tokens):
    blocks = [decode(ct, HIDDEN)[0] for ct in cts]
    return np.concatenate(blocks)[:n_tokens, :D_MODEL]


def pack_scores(s):
    """Attention scores (12, n, n), n <= 132 -> grid[qb][kb] of slot vectors in SCORES.

    Entry (h, q, k) of ciphertext (qb, kb) holds s[h, 33qb + q, 33kb + k].
    Pad head 12, pad tokens and the 2 structural pad keys (k = 33, 34) are zero.
    """
    s = np.asarray(s)
    h, n, m = s.shape
    if h != N_HEAD or n != m or n > TOKENS_PER_BLOCK * N_TOKEN_BLOCKS:
        raise ValueError(f"expected (12, n, n) with n <= 132, got {s.shape}")
    t = TOKENS_PER_BLOCK
    full = np.zeros((N_HEAD, t * N_TOKEN_BLOCKS, t * N_TOKEN_BLOCKS), dtype=s.dtype)
    full[:, :n, :n] = s
    grid = []
    for qb in range(N_TOKEN_BLOCKS):
        row = []
        for kb in range(N_TOKEN_BLOCKS):
            blk = np.zeros(SCORES, dtype=s.dtype)
            blk[:N_HEAD, :, :t] = full[:, qb * t:(qb + 1) * t, kb * t:(kb + 1) * t]
            row.append(encode(blk))
        grid.append(row)
    return grid


def unpack_scores(grid, n):
    t = TOKENS_PER_BLOCK
    full = np.zeros((N_HEAD, t * N_TOKEN_BLOCKS, t * N_TOKEN_BLOCKS), dtype=np.asarray(grid[0][0]).dtype)
    for qb, row in enumerate(grid):
        for kb, ct in enumerate(row):
            full[:, qb * t:(qb + 1) * t, kb * t:(kb + 1) * t] = decode(ct, SCORES)[:N_HEAD, :, :t]
    return full[:, :n, :n]
