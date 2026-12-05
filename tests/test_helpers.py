import numpy as np
import pytest

from tricyclic import helpers as H
from tricyclic import layout as L
from tricyclic import sim as S

N_SCORE = int(np.prod(L.SCORES))     # 15,015
N_HIDDEN = int(np.prod(L.HIDDEN))    # 25,377


def scores(n=128, seed=0):
    return np.random.default_rng(seed).uniform(0, 1, (12, n, n))


# --- plans match the numbers in CONTEXT.md -------------------------------------

def test_one_pass_plan_softmax():
    p = H.one_pass_plan(35, 429)
    assert len(p.rotation_amounts()) == 8
    assert (p.left_tail, p.right_tail) == (3, 2)


def test_reduce_plan_layernorm():
    p = H.reduce_plan(769, 33)
    assert len(p.rotation_amounts()) == 22
    assert len(set(p.rotation_amounts())) == 20


# --- softmax one-pass sum ----------------------------------------------------------

def run_softmax_sum(s_vals, sim, garbage=0.0):
    grid = L.pack_scores(s_vals)
    out = []
    for qb in range(4):
        cts = []
        for kb in range(4):
            v = grid[qb][kb].copy()
            v[N_SCORE:] = garbage
            cts.append(sim.encrypt(v, level=12))
        out.append(H.softmax_row_sum(cts))
    return out


def test_softmax_row_sum_correct_in_every_layout_slot():
    s_vals = scores()
    sim = S.Sim()
    out = run_softmax_sum(s_vals, sim)
    full = np.zeros((12, 132, 132))
    full[:, :128, :128] = s_vals
    rows = full.sum(axis=2)                       # (12, 132)
    for qb, ct in enumerate(out):
        assert ct.level() == 12                   # no level used
        got = L.decode(ct.decrypt().real, L.SCORES)
        expected = np.zeros(L.SCORES)
        expected[:12] = rows[:, qb * 33:(qb + 1) * 33, None]
        assert np.allclose(got, expected)
    # one rotation key set shared by all 4 query blocks: 8 amounts at level 12
    assert len(sim.stats.rotation_keys()) == 8
    assert sum(sim.stats.rotations.values()) == 4 * 8


def test_softmax_row_sum_needs_zeros_outside_layout():
    sim = S.Sim()
    out = run_softmax_sum(scores(), sim, garbage=1.0)
    clean = run_softmax_sum(scores(), S.Sim())
    diff = [np.abs(a.decrypt()[:N_SCORE] - b.decrypt()[:N_SCORE]).max() for a, b in zip(out, clean)]
    assert max(diff) > 1.0                        # garbage leaks into the sums


def test_softmax_row_sum_needs_zero_pad_keys():
    """Pad keys 33, 34 count if nonzero (after exp they are exp(0 - max) != 0)."""
    s_vals = scores()
    sim = S.Sim()
    grid = L.pack_scores(s_vals)
    blocks = []
    for kb in range(4):
        t = L.decode(grid[0][kb], L.SCORES)
        t[:12, :, 33:] = 1.0
        blocks.append(sim.encrypt(L.encode(t), level=12))
    bad = L.decode(H.softmax_row_sum(blocks).decrypt().real, L.SCORES)
    masked = [b * sim.plaintext(H.score_key_mask(kb), 0, 12, name="key_mask") for kb, b in enumerate(blocks)]
    good = L.decode(H.softmax_row_sum(masked).decrypt().real, L.SCORES)
    expected = s_vals[:, :33, :].sum(axis=2)
    assert np.allclose(bad[:12, :, 0], expected + 8)   # 2 pad keys x 4 blocks
    assert np.allclose(good[:12, :, 0], expected)


def test_score_key_mask_pad_tokens():
    m = L.decode(H.score_key_mask(3, n_tokens=128), L.SCORES)
    assert m[:12, :, :29].all() and not m[:, :, 29:].any() and not m[12].any()


# --- reduce and broadcast --------------------------------------------------------------

def hidden_cts(seed=0, garbage=0.0, level=10):
    x = np.random.default_rng(seed).standard_normal((128, 768))
    sim = S.Sim()
    cts = []
    for v in L.pack_hidden(x):
        v = v.copy()
        v[N_HIDDEN:] = garbage
        cts.append(sim.encrypt(v, level=level))
    return x, sim, cts


@pytest.mark.parametrize("garbage", [0.0, 5.0])
def test_reduce_then_broadcast_token_sums(garbage):
    x, sim, cts = hidden_cts(garbage=garbage)
    plan = H.reduce_plan(769, 33)
    sums = np.zeros(132)
    sums[:128] = x.sum(axis=1)
    for b, ct in enumerate(cts):
        mask = sim.plaintext(plan.mask_values(), 56, ct.level(), name="reduce_mask")
        r = H.reduce(ct, plan, mask).doubleRescale()
        assert r.level() == 8
        rv = r.decrypt().real
        assert np.allclose(rv[:33], sums[b * 33:(b + 1) * 33])
        assert not rv[33:].any()                              # all other slots zero
        out = H.broadcast(r, plan).decrypt().real
        got = L.decode(out, L.HIDDEN)[0]                      # (33, 769)
        assert np.allclose(got, sums[b * 33:(b + 1) * 33, None])
        assert not out[N_HIDDEN:].any()                       # zeros outside layout too
    stats = sim.stats
    assert sum(stats.rotations.values()) == 4 * 22
    assert len({amt for amt, _ in stats.rotation_keys()}) == 20
    assert len(stats.rotation_keys()) == 20                   # 11 at level 10, 9 at level 8
    assert stats.full_plaintexts == {("reduce_mask", 10)}


def test_layernorm_mean_and_variance_shape():
    """Mean and variance per token from reduce/broadcast, dividing by 768 not 769."""
    x, sim, cts = hidden_cts()
    plan = H.reduce_plan(769, 33)
    ct = cts[0]
    mask = sim.plaintext(plan.mask_values() / 768, 56, ct.level(), name="mean_mask")
    mean = H.broadcast(H.reduce(ct, plan, mask).doubleRescale(), plan)
    got = L.decode(mean.decrypt().real, L.HIDDEN)[0][:, :768]
    assert np.allclose(got, x[:33].mean(axis=1, keepdims=True))


# --- 4-way bootstrap ----------------------------------------------------------------------

def test_bootstrap4_roundtrip():
    sim = S.Sim()
    rng = np.random.default_rng(7)
    vals = []
    cts = []
    for i in range(4):
        v = np.zeros(S.SLOTS)
        v[:N_SCORE] = rng.uniform(-1, 1, N_SCORE)
        v[N_SCORE:] = rng.uniform(-1, 1, S.SLOTS - N_SCORE)   # garbage, e.g. after one_pass_sum
        vals.append(v)
        cts.append(sim.encrypt(v, level=6))
    out = H.bootstrap4(cts, 12)
    assert sim.stats.bootstraps == {"b35_2": 1}
    for v, o in zip(vals, out):
        assert o.level() == 12                      # 14 after bootstrap, minus 2 for unpack mask
        got = o.decrypt()
        assert np.allclose(got[: S.SLOTS // 2], v[: S.SLOTS // 2])
        assert not got[S.SLOTS // 2:].any()
    assert {amt for amt, _ in sim.stats.rotation_keys()} == {S.SLOTS // 2}


def test_bootstrap4_without_mask_mixes_halves():
    sim = S.Sim()
    v = np.ones(S.SLOTS)
    cts = [sim.encrypt(v, level=4) for _ in range(4)]
    out = H.bootstrap4(cts, 12, mask_input=False)
    assert np.allclose(out[0].decrypt()[:10], 2.0)      # c0 + c1's upper half collide
