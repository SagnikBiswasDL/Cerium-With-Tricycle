import numpy as np
import pytest

from tricyclic import layout as L


def cpp_encode(tensor):
    """Literal port of the C++ loop in tricyclic_encoding.cpp:encode."""
    shape = tensor.shape
    idx = [0] * len(shape)
    out = []
    for _ in range(int(np.prod(shape))):
        out.append(tensor[tuple(idx)])
        idx = [(i + 1) % d for i, d in zip(idx, shape)]
    return np.array(out)


def test_tiny_example_matches_docstring():
    t = np.arange(6).reshape(2, 3)  # value = 3*i + j
    v = L.encode(t, slots=8)
    assert [L.index_of(k, (2, 3)) for k in range(6)] == [(0, 0), (1, 1), (0, 2), (1, 0), (0, 1), (1, 2)]
    assert list(v) == [0, 4, 2, 3, 1, 5, 0, 0]


@pytest.mark.parametrize("shape", [(2, 3, 5), (3, 4, 7), L.SCORES, L.QKV])
def test_matches_cpp_loop(shape):
    t = np.random.default_rng(0).standard_normal(shape)
    n = int(np.prod(shape))
    assert np.array_equal(L.encode(t)[:n], cpp_encode(t))


@pytest.mark.parametrize("shape", [(2, 3, 5), L.HIDDEN, L.SCORES, L.QKV])
def test_roundtrip_and_zero_tail(shape):
    t = np.random.default_rng(1).standard_normal(shape)
    v = L.encode(t)
    assert np.array_equal(L.decode(v, shape), t)
    assert not v[int(np.prod(shape)):].any()


def test_slot_of_inverts_index_of():
    rng = np.random.default_rng(2)
    for shape in [L.HIDDEN, L.SCORES]:
        for k in rng.integers(0, np.prod(shape), 200):
            assert L.slot_of(L.index_of(int(k), shape), shape) == k


def test_rejects_non_pairwise_coprime():
    # gcd(2, 4, 3) == 1, so Lawrence's are_coprime accepts this; it is not a bijection.
    with pytest.raises(ValueError):
        L.check_shape((2, 4, 3))
    with pytest.raises(ValueError):
        L.check_shape((1, 33, 1000))  # too many slots


def test_cyclic_shift_moves_one_dim():
    """Inside the layout (length n), shifting by s moves index i_d to i_d + s mod d."""
    shape = L.SCORES
    n = int(np.prod(shape))
    t = np.random.default_rng(3).standard_normal(shape)
    v = L.encode(t)[:n]
    # shift that moves only the key index by +1: s = 0 mod 13, 0 mod 33, 1 mod 35
    s = L.slot_of((0, 0, 1), shape)
    assert s == 1716
    shifted = L.decode(np.roll(v, -s), shape)
    assert np.allclose(shifted, np.roll(t, -1, axis=2))


def test_key_and_feature_strides():
    # Rotating by 429 = 13*33 keeps (head, query) and moves the key by 429 mod 35 = 9,
    # so the 35 rotations 429*j visit every key of a row once.
    keys = {L.index_of((429 * j) % 15015, L.SCORES) for j in range(35)}
    assert keys == {(0, 0, k) for k in range(35)}
    feats = {L.index_of(33 * j, L.HIDDEN) for j in range(769)}
    assert feats == {(0, 0, f) for f in range(769)}


def test_hidden_pack_roundtrip():
    x = np.random.default_rng(4).standard_normal((128, 768))
    cts = L.pack_hidden(x)
    assert len(cts) == 4
    assert np.array_equal(L.unpack_hidden(cts, 128), x)
    blk = L.decode(cts[3], L.HIDDEN)[0]
    assert not blk[:, 768].any()        # pad feature
    assert not blk[128 - 99:].any()     # tokens 128..131 of block 3 (local 29..32)


def test_scores_pack_roundtrip():
    s = np.random.default_rng(5).standard_normal((12, 128, 128))
    grid = L.pack_scores(s)
    assert len(grid) == 4 and all(len(r) == 4 for r in grid)
    assert np.array_equal(L.unpack_scores(grid, 128), s)
    blk = L.decode(grid[0][0], L.SCORES)
    assert not blk[12].any() and not blk[:, :, 33:].any()


def test_layout_mask_real_features():
    m = L.layout_mask(L.HIDDEN, keep=lambda h, t, f: f < 768)
    assert m.sum() == 33 * 768
    assert not m[25377:].any()
