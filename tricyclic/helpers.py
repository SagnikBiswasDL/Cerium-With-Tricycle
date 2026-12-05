"""Layout-dependent building blocks for the non-linear layers.

Ports of Lawrence's code in the SST-2 checkpoint (577411f):
- one_pass_*: ``sum_preprocess`` / ``sum_inplace`` / ``sum_multiple``
  (src/nonlinear_heaan.cpp:698-833). Sums along one strided dimension and
  leaves the sum in every slot of that dimension in one pass, no level used.
  Softmax row sums use it (n = 35 keys, stride 429).
- reduce / broadcast: ``sum_preprocess2`` / ``sum_inplace2_part1`` /
  ``_part2`` (:836-972). Reduce sums into the first `stride` slots and masks
  (1 multiply), broadcast copies those sums back to every slot of the
  dimension. LayerNorm uses them (n = 769 features, stride 33).
- bootstrap4: 4 ciphertexts per bootstrap, Lawrence's
  ``BootstrapInPlaceWith4WayCoalesce`` (src/bootstrap_heaan.cpp:196) recast
  on Cerium's ``b35_2``, which already packs 2 ciphertexts as real and
  imaginary parts.

Each function states its precondition (which slots must be zero) and its
postcondition (which slots are correct; the rest is garbage).
All rotation amounts are computed in Python, as Cerium's graph builder would.
"""

from dataclasses import dataclass, field
from math import floor, log2

import numpy as np

from . import layout as L
from .sim import SLOTS, BreakVector, MakeVector, bootstrap

HALF = SLOTS // 2


def rotate(ct, r):
    """Left rotation by r (any integer), written with the smaller of << and >>.

    Both directions use the same eval key, so this only affects readability.
    """
    r %= SLOTS
    if r == 0:
        return ct
    return ct << r if r <= HALF else ct >> (SLOTS - r)


def _ceil_log2(x):
    if x <= 0:
        return -1
    return (x - 1).bit_length()


# --- one-pass sum (softmax) ----------------------------------------------------

@dataclass
class OnePassPlan:
    n: int
    stride: int
    steps: list = field(default_factory=list)
    reverse: int = 0
    left_tail: int = -1
    left_loop: int = -1
    left_rot: int = -1
    right_tail: int = -1
    right_loop: int = -1
    right_rot: int = -1

    def rotation_amounts(self):
        rots = list(self.steps) + [self.reverse]
        if self.left_tail > 0:
            rots.append(self.left_rot)
        if self.right_tail > 0:
            rots.append(self.right_rot)
        return [r % SLOTS for r in rots]


def one_pass_plan(num_summations, stride, ignore=0):
    """Port of ``sum_preprocess`` (nonlinear_heaan.cpp:698)."""
    p = OnePassPlan(num_summations, stride)
    n = num_summations - ignore
    rounds = -1 if n <= 0 else floor(log2(n))
    left_bad = n - (1 << rounds)
    right_bad = left_bad - 1
    if left_bad > 0:
        p.left_tail = left_bad
        p.left_loop = _ceil_log2(left_bad)
        p.left_rot = ((1 << rounds) * stride) % SLOTS
    if right_bad > 0:
        p.right_tail = right_bad
        p.right_loop = _ceil_log2(right_bad)
        temp = 1 << p.right_loop
        p.right_rot = (-stride * ((num_summations - right_bad) + (temp - 1))) % SLOTS
    p.steps = [((1 << i) * stride) % SLOTS for i in range(rounds)]
    p.reverse = (-stride * (1 << rounds)) % SLOTS
    return p


def one_pass_sum(ct, plan):
    """Port of ``sum_inplace`` (nonlinear_heaan.cpp:758).

    Pre:  the input is zero outside the layout, and on any entries that must
          not count (pad keys).
    Post: every layout slot holds the sum over its strided dimension; slots
          outside the layout hold garbage. Uses no level.
    """
    left = ct if plan.left_loop == 0 else None
    right = ct if plan.right_loop == 0 else None
    for i, r in enumerate(plan.steps, start=1):
        ct = ct + rotate(ct, r)
        if plan.left_loop == i:
            left = ct
        if plan.right_loop == i:
            right = ct
    ct = ct + rotate(ct, plan.reverse)
    if plan.left_tail > 0:
        ct = ct + rotate(left, plan.left_rot)
    if plan.right_tail > 0:
        ct = ct + rotate(right, plan.right_rot)
    return ct


def softmax_row_sum(key_block_cts, plan=None):
    """Port of ``sum_multiple`` (nonlinear_heaan.cpp:821): add a query block's
    key-block ciphertexts, then one-pass sum over the 35 keys (stride 429).

    Pre/post as ``one_pass_sum``; the result holds each (head, query) row sum
    over all key blocks in every key slot of that row.
    """
    if plan is None:
        plan = one_pass_plan(L.SCORES[2], L.SCORES[0] * L.SCORES[1])
    total = key_block_cts[0]
    for ct in key_block_cts[1:]:
        total = total + ct
    return one_pass_sum(total, plan)


# --- reduce and broadcast (LayerNorm) --------------------------------------------

@dataclass
class ReducePlan:
    n: int
    stride: int
    ell: int
    forward: list
    fixup: list          # (i, rotation) pairs
    backward: list
    redistribute: list   # (i, rotation) pairs

    def rotation_amounts(self):
        return ([r for r in self.forward] + [r for _, r in self.fixup]
                + [r for r in self.backward] + [r for _, r in self.redistribute])

    def mask_values(self):
        """1 on the first `stride` slots: where reduce leaves the sums."""
        m = np.zeros(SLOTS)
        m[: self.stride] = 1.0
        return m


def reduce_plan(num_summations, stride):
    """Port of ``sum_preprocess2`` (nonlinear_heaan.cpp:836)."""
    n = num_summations
    ell = floor(log2(max(1, n))) + 1
    forward = [(stride * (1 << (i - 1))) % SLOTS for i in range(1, ell)]
    fixup = [(i, (stride * (n - n % (1 << (i + 1)))) % SLOTS)
             for i in range(ell - 1) if (n >> i) & 1]
    backward = [(-stride * (1 << (i - 1))) % SLOTS for i in range(1, ell)]
    redistribute = [(i, (-stride * (1 << i)) % SLOTS)
                    for i in range(ell - 2, -1, -1) if (n >> i) & 1]
    return ReducePlan(n, stride, ell, forward, fixup, backward, redistribute)


def reduce(ct, plan, mask):
    """Port of ``sum_inplace2_part1`` (nonlinear_heaan.cpp:917), without the rescale.

    Pre:  the entries of the summed dimension that must not count are zero
          (LayerNorm: the pad feature 768). Slots outside the layout may hold
          anything: the windows never leave the layout.
    Post: slot r < stride holds the sum for line r (LayerNorm: token r); all
          other slots are 0. The caller rescales (mask multiply = 1 level).
    `mask` is a plaintext of ``plan.mask_values()`` at ct's level.
    """
    U = [ct]
    u = ct
    for r in plan.forward:
        u = u + rotate(u, r)
        U.append(u)
    s = U[-1]
    for i, r in plan.fixup:
        s = s + rotate(U[i], r)
    return s * mask


def broadcast(ct, plan):
    """Port of ``sum_inplace2_part2`` (nonlinear_heaan.cpp:944).

    Pre:  values only in slots r < stride (as ``reduce`` leaves them).
    Post: every slot of line r, inside the layout, holds the value of slot r.
          Uses no level.
    """
    V = [ct]
    v = ct
    for r in plan.backward:
        v = v + rotate(v, r)
        V.append(v)
    t = V[-1]
    for i, r in plan.redistribute:
        t = rotate(t, r) + V[i]
    return t


# --- 4 ciphertexts per bootstrap ---------------------------------------------------

def half_mask():
    m = np.zeros(SLOTS)
    m[:HALF] = 1.0
    return m


def bootstrap_packed(cts, config, available_levels, in_mask=None, out_mask=None, scale=56):
    """Bootstrap ciphertexts whose payload fits in slots [0, 16384), packed.

    Pairs are packed into one ciphertext by rotating the second by 16,384.
    b35_2 then takes 2 packed ciphertexts per call (4 inputs per call);
    b33 takes 1 (2 inputs per call).
    in_mask (slot values, default the half mask) is multiplied in before
    packing: it must zero [16384, 32768) and may also zero pad entries.
    out_mask (default the half mask) is multiplied in after unpacking and may
    carry a scale factor. Each mask costs 2 primes.
    Returns the inputs, refreshed, in order.
    """
    per_call = {"b35_2": 4, "b33": 2, "b35": 2}[config]
    sim = cts[0].sim
    in_mask = half_mask() if in_mask is None else in_mask
    out_mask = half_mask() if out_mask is None else out_mask
    masks = in_mask if isinstance(in_mask, list) else [in_mask] * len(cts)
    cts = [(c * sim.plaintext(mk, scale, c.level(), name="pack_in_mask")).doubleRescale()
           for c, mk in zip(cts, masks)]
    out = []
    for g in range(0, len(cts), per_call):
        group = cts[g:g + per_call]
        while len(group) < per_call:
            group.append(group[0] * sim.plaintext(0.0, 0, group[0].level()))
        packed = [group[i] + (group[i + 1] >> HALF) for i in range(0, per_call, 2)]
        if config == "b35_2":
            fresh = BreakVector(bootstrap(MakeVector(packed), "b35_2", available_levels))
        else:
            fresh = [bootstrap(p, config, available_levels) for p in packed]
        for f in fresh:
            out.extend([f, f << HALF])
    out = out[: len(cts)]
    m = sim.plaintext(out_mask, scale, out[0].level(), name="pack_out_mask")
    return [(o * m).doubleRescale() for o in out]


def bootstrap4(cts, available_levels, mask_input=True, scale=56):
    """Bootstrap 4 ciphertexts with one ``b35_2`` call.

    a = c0 + (c1 rotated right by 16,384), b = c2 + (c3 rotated), then
    b35_2 bootstraps a and b together as real and imaginary parts.

    Pre:  each input's layout fits in slots [0, 16384) (scores: 15,015) and
          the inputs are real. With mask_input=False, the inputs must already
          be zero on [16384, 32768).
    Post: 4 ciphertexts equal to the inputs on [0, 16384), zero elsewhere.
    Levels: 2 primes before (input mask), 2 after (output mask). Rotation
    key 16,384 at two levels. Lawrence's version costs the same.
    """
    if len(cts) != 4:
        raise ValueError("bootstrap4 takes 4 ciphertexts")
    sim = cts[0].sim
    if mask_input:
        m = sim.plaintext(half_mask(), scale, cts[0].level(), name="pack4_half")
        cts = [(c * m).doubleRescale() for c in cts]
    a = cts[0] + (cts[1] >> HALF)
    b = cts[2] + (cts[3] >> HALF)
    out = BreakVector(bootstrap(MakeVector([a, b]), "b35_2", available_levels))
    m = sim.plaintext(half_mask(), scale, out[0].level(), name="unpack4_half")
    res = []
    for o in out:
        res.append((o * m).doubleRescale())
        res.append(((o << HALF) * m).doubleRescale())
    return res


# --- mask values built by the runner -------------------------------------------------

def score_key_mask(key_block, n_tokens=None):
    """1 on score entries that count in a softmax row sum, 0 elsewhere.

    Always excludes the pad head (12) and the 2 structural pad keys (33, 34).
    With `n_tokens`, also excludes PAD keys (global key index >= n_tokens);
    whether to do so is the open PAD decision.
    """
    t = L.TOKENS_PER_BLOCK

    def keep(h, q, k):
        ok = (h < L.N_HEAD) & (k < t)
        if n_tokens is not None:
            ok &= (key_block * t + k) < n_tokens
        return ok

    return L.layout_mask(L.SCORES, keep)


def hidden_feature_mask():
    """1 on the 768 real features of the hidden layout, 0 on the pad feature."""
    return L.layout_mask(L.HIDDEN, lambda h, t, f: f < L.D_MODEL)
