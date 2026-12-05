"""NumPy stand-in for Cerium's CKKS DSL, for checking non-linear layers on a CPU.

A ciphertext is a 32,768-slot complex vector plus Cerium's bookkeeping:
`level` in primes (each 28 bits) and `scale` in bits. Operators follow
Cerium's ``dsl.Expression`` (``x << k``, ``x.doubleRescale()``, ...) and
``bert_base/bootstrap.py`` (``bootstrap(x, "b35_2", 14)``), so code written
against this module should port with few edits.

What it checks: rotation amounts and direction, garbage slots, level and
scale agreement, relinearization, bootstrap counts and input ranges, and the
set of rotation keys (amount, level) a program needs.
What it does not model: real CKKS noise (only an optional Gaussian stand-in),
key sizes, or latency.

Rules taken from Cerium's source (bert_cerium.py, bootstrap.py, dsl/__init__.py):
- ``x << k`` is a left rotation: out[i] = x[i + k]. ``>>`` is the reverse.
- |k| must be below 32,768 (runtime/math/galois.cpp:92).
- add/sub need equal level and scale; ct*ct and ct*pt need equal level;
  multiply adds scales; ``rescale`` drops 1 level and 28 bits,
  ``doubleRescale`` 2 levels and 56 bits; ``modswitch`` drops 1 level only.
- bootstrap inputs are switched down to level 2; output level is
  availableLevels + 2 (b35/b35_2 at most 14, b33 at most 19), scale 56.
Assumptions (unverified): ct*ct needs relinearize before another ct*ct
multiply or a rotation; single-ciphertext b33/b35 keep only the real part
(Cerium cleans imaginary parts with ``y + y.conjugate()``).
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

SLOTS = 32768
PRIME_BITS = 28
BOOTSTRAP_MAX = {"b33": 19, "b35": 14, "b35_2": 14}


class LevelError(ValueError):
    pass


class ScaleError(ValueError):
    pass


@dataclass
class Stats:
    bootstraps: Counter = field(default_factory=Counter)   # config -> calls
    rotations: Counter = field(default_factory=Counter)    # (amount mod SLOTS, level) -> count
    ct_mults: int = 0
    pt_mults: int = 0
    bootstrap_input_max: float = 0.0    # largest |slot| seen entering a bootstrap
    imag_dropped_max: float = 0.0       # largest |imag| discarded by b33/b35
    full_plaintexts: set = field(default_factory=set)       # (name, level) of full-length plaintexts

    def rotation_keys(self):
        """Distinct (amount, level) pairs; Cerium needs an eval key for each."""
        return set(self.rotations)

    def summary(self):
        return {
            "bootstraps": dict(self.bootstraps),
            "bootstrap_calls": sum(self.bootstraps.values()),
            "rotations": sum(self.rotations.values()),
            "rotation_keys": len(self.rotations),
            "ct_mults": self.ct_mults,
            "pt_mults": self.pt_mults,
            "full_plaintexts": len(self.full_plaintexts),
        }


class Sim:
    """Holds stats and noise settings shared by every ciphertext it creates."""

    def __init__(self, bootstrap_noise=0.0, bootstrap_input_bound=None, seed=0):
        self.stats = Stats()
        self.bootstrap_noise = bootstrap_noise          # absolute Gaussian std added per bootstrap
        self.bootstrap_input_bound = bootstrap_input_bound
        self.rng = np.random.default_rng(seed)

    def encrypt(self, values, scale=2 * PRIME_BITS, level=16):
        return Ct(self, _slots(values), scale, level)

    def plaintext(self, value, scale, level, name=None):
        """Like PlaintextInput: a scalar or a full 32,768-slot vector.

        Full-length (non-scalar) plaintexts are recorded by (name, level),
        since each one costs GPU memory in Cerium.
        """
        if np.isscalar(value):
            return Pt(value, scale, level)
        self.stats.full_plaintexts.add((name, level))
        return Pt(_slots(value), scale, level)

    def periodic(self, pattern, scale, level, period):
        """Like PeriodicPlaintextInput: `pattern` repeated every `period` slots."""
        if period <= 0 or period & (period - 1) or period > SLOTS:
            raise ValueError(f"PeriodicPlaintextInput needs a power-of-two period, got {period}")
        pattern = np.asarray(pattern, dtype=complex)
        if pattern.shape != (period,):
            raise ValueError(f"pattern must have length {period}")
        return Pt(np.tile(pattern, SLOTS // period), scale, level)


def _slots(values):
    v = np.asarray(values, dtype=complex)
    if v.shape != (SLOTS,):
        raise ValueError(f"expected {SLOTS} slots, got shape {v.shape}")
    return v.copy()


@dataclass
class Pt:
    value: object          # complex scalar or (SLOTS,) array
    scale_: int
    level_: int

    def level(self):
        return self.level_

    def scale(self):
        return self.scale_

    def modswitch(self):
        return Pt(self.value, self.scale_, self.level_ - 1)


class Ct:
    def __init__(self, sim, values, scale, level, relinearized=True):
        if level < 0:
            raise LevelError(f"level {level} is below 0: out of levels")
        self.sim, self.values, self.scale_, self.level_ = sim, values, scale, level
        self.relinearized = relinearized

    def _new(self, values, scale=None, level=None, relinearized=True):
        return Ct(self.sim, values, self.scale_ if scale is None else scale,
                  self.level_ if level is None else level, relinearized)

    # --- bookkeeping ---
    def level(self):
        return self.level_

    def scale(self):
        return self.scale_

    def decrypt(self):
        return self.values.copy()

    def __repr__(self):
        return f"Ct(level={self.level_}, scale={self.scale_})"

    # --- arithmetic ---
    def _check_same(self, other, op):
        if other.level() != self.level_:
            raise LevelError(f"{op}: levels differ ({self.level_} vs {other.level()})")
        if op in ("add", "sub") and other.scale() != self.scale_:
            raise ScaleError(f"{op}: scales differ ({self.scale_} vs {other.scale()})")

    def __add__(self, other):
        if isinstance(other, Vec):
            return other.__radd__(self)
        self._check_same(other, "add")
        val = other.values if isinstance(other, Ct) else other.value
        relin = self.relinearized and (other.relinearized if isinstance(other, Ct) else True)
        return self._new(self.values + val, relinearized=relin)

    __radd__ = __add__

    def __neg__(self):
        return self._new(-self.values, relinearized=self.relinearized)

    def __sub__(self, other):
        if isinstance(other, Vec):
            return (-other).__radd__(self)
        return self + (-other if isinstance(other, Ct) else Pt(-other.value, other.scale_, other.level_))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, Vec):
            return other.__rmul__(self)
        self._check_same(other, "mul")
        if isinstance(other, Ct):
            if not (self.relinearized and other.relinearized):
                raise ValueError("ct*ct on a ciphertext that was not relinearized")
            self.sim.stats.ct_mults += 1
            return self._new(self.values * other.values, self.scale_ + other.scale_, relinearized=False)
        self.sim.stats.pt_mults += 1
        return self._new(self.values * other.value, self.scale_ + other.scale_, relinearized=self.relinearized)

    __rmul__ = __mul__

    def relinearize(self):
        return self._new(self.values, relinearized=True)

    def rescale(self):
        return self._drop(1, PRIME_BITS)

    def doubleRescale(self):
        return self._drop(2, 2 * PRIME_BITS)

    def modswitch(self):
        return self._drop(1, 0)

    def _drop(self, levels, bits):
        if self.scale_ - bits < 0:
            raise ScaleError(f"rescale below scale 0 (scale {self.scale_})")
        return self._new(self.values, self.scale_ - bits, self.level_ - levels, self.relinearized)

    def conjugate(self):
        return self._new(np.conj(self.values), relinearized=self.relinearized)

    # --- rotation ---
    def _rotate(self, k):
        k = int(k)
        if abs(k) >= SLOTS:
            raise ValueError(f"rotation {k}: |step| must be below {SLOTS} (galois.cpp:92)")
        if not self.relinearized:
            raise ValueError("rotation of a ciphertext that was not relinearized")
        if k % SLOTS:
            self.sim.stats.rotations[(k % SLOTS, self.level_)] += 1
        return self._new(np.roll(self.values, -k))

    def __lshift__(self, k):
        return self._rotate(k)

    def __rshift__(self, k):
        return self._rotate(-k)


class Vec:
    """Like Cerium's MakeVector: applies each op to every element."""

    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def _zip(self, other):
        if isinstance(other, Vec):
            if len(other) != len(self):
                raise ValueError("vector lengths differ")
            return zip(self.items, other.items)
        return ((a, other) for a in self.items)

    def __add__(self, o):
        return Vec(a + b for a, b in self._zip(o))

    def __radd__(self, o):
        return Vec(b + a for a, b in self._zip(o))

    def __sub__(self, o):
        return Vec(a - b for a, b in self._zip(o))

    def __rsub__(self, o):
        return Vec(b - a for a, b in self._zip(o))

    def __mul__(self, o):
        return Vec(a * b for a, b in self._zip(o))

    def __rmul__(self, o):
        return Vec(b * a for a, b in self._zip(o))

    def __neg__(self):
        return Vec(-a for a in self.items)

    def __lshift__(self, k):
        return Vec(a << k for a in self.items)

    def __rshift__(self, k):
        return Vec(a >> k for a in self.items)

    def _map(self, name):
        return Vec(getattr(a, name)() for a in self.items)

    def relinearize(self):
        return self._map("relinearize")

    def rescale(self):
        return self._map("rescale")

    def doubleRescale(self):
        return self._map("doubleRescale")

    def modswitch(self):
        return self._map("modswitch")

    def conjugate(self):
        return self._map("conjugate")

    def level(self):
        levels = {a.level() for a in self.items}
        if len(levels) != 1:
            raise LevelError(f"vector elements at different levels: {levels}")
        return levels.pop()

    def scale(self):
        return self.items[0].scale()


def MakeVector(items):
    return Vec(items)


def BreakVector(v):
    return list(v.items)


def apply_polynomial(ct, fn, depth, ct_mults):
    """A polynomial evaluated slot-wise, charged as Cerium would pay for it.

    `fn` maps slot values to outputs (the real polynomial, e.g. Chebyshev).
    Charges `depth` multiplicative levels (2 primes each), keeps scale 56,
    and adds `ct_mults` ct*ct multiplies to the stats (an estimate: the
    simulator does not expand Paterson-Stockmeyer).
    """
    if ct.level() - 2 * depth < 0:
        raise LevelError(f"polynomial of depth {depth} needs {2 * depth} primes, ct at level {ct.level()}")
    ct.sim.stats.ct_mults += ct_mults
    with np.errstate(all="ignore"):
        vals = fn(ct.values.real).astype(complex)
    return Ct(ct.sim, vals, 2 * PRIME_BITS, ct.level() - 2 * depth)


def bootstrap(x, config, availableLevels):
    """Mirror of bert_base/bootstrap.py:bootstrap for the configs BERT uses."""
    if config not in BOOTSTRAP_MAX:
        raise ValueError(f"unknown bootstrap config {config}")
    if availableLevels > BOOTSTRAP_MAX[config]:
        raise ValueError(f"{config} returns at most {BOOTSTRAP_MAX[config]} levels")
    items = x.items if isinstance(x, Vec) else [x]
    if config == "b35_2" and len(items) != 2:
        raise ValueError("b35_2 takes exactly 2 ciphertexts")
    if config != "b35_2" and isinstance(x, Vec):
        raise ValueError(f"{config} takes one ciphertext")
    sim = items[0].sim
    out = []
    for ct in items:
        if ct.level() < 2:
            raise LevelError("bootstrap input below level 2")
        if not ct.relinearized:
            raise ValueError("bootstrap input was not relinearized")
        vals = ct.values
        peak = float(np.max(np.abs(vals)))
        sim.stats.bootstrap_input_max = max(sim.stats.bootstrap_input_max, peak)
        if sim.bootstrap_input_bound is not None and peak > sim.bootstrap_input_bound:
            raise ValueError(f"bootstrap input {peak:.3g} exceeds bound {sim.bootstrap_input_bound}")
        if config != "b35_2":
            sim.stats.imag_dropped_max = max(sim.stats.imag_dropped_max, float(np.max(np.abs(vals.imag))))
            vals = vals.real.astype(complex)
        if sim.bootstrap_noise:
            vals = vals + sim.rng.normal(0, sim.bootstrap_noise, SLOTS)
        out.append(Ct(sim, vals, 2 * PRIME_BITS, availableLevels + 2))
    sim.stats.bootstraps[config] += 1
    return Vec(out) if isinstance(x, Vec) else out[0]
