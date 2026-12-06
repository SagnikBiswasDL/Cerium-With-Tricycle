"""One CKKS program, two backends: the NumPy simulator here, real Cerium on a GPU.

Code written against ``Prog`` / ``E`` builds the same operation sequence on
either backend:
- ``Prog("sim")``: runs on ``tricyclic.sim`` (levels, nominal scales, rotation
  keys, bootstrap counts checked; values exact).
- ``Prog("cerium")``: emits Cerium DSL calls (``cerium.dsl``, ``bootstrap.py``)
  inside an open ``CeriumFunction``; compiled and run on the GPU.

What this layer adds on top of the DSL: the **numeric scale** of every value.
Cerium only tracks a nominal scale in bits (56 after each doubleRescale); the
real scale is a product of 28-bit primes, and the runner must give every
constant the exact numeric scale that makes the program decode correctly
(``bert_runner.py`` works these out by hand). Here each ``E`` carries its
numeric scale ``s``:
- ct * ct or ct * pt multiplies scales; ``rescale`` at level L divides by
  primes[L-1]; ``doubleRescale`` by primes[L-1] * primes[L-2]; ``modswitch``,
  rotation and conjugation keep it.
- add / sub require equal numeric scales (checked: a mismatch would decode
  wrong on Cerium without any error).
- a bootstrap keeps the raw message, so the output scale equals the input
  scale (checked against bert_runner.py: e.g. softmax_sum, get_exp_io_bootstrap);
  the input is shrunk by D first (inputs must stay small for the modular
  approximation) and multiplied back by a scalar plaintext 1 at scale D
  (nominal 0) after, as Cerium does with its ``*_sf`` inputs.
Constants are recorded in ``Prog.consts`` as name -> (value, numeric scale):
exactly the runner's ``raw_inputs`` format.
"""

import math
import re
from pathlib import Path

import numpy as np

from . import sim as S

SLOTS = S.SLOTS
HALF = SLOTS // 2
NOMINAL = 56                     # 2 * 28-bit primes
B35_OUT_LEVEL = 16               # b35 / b35_2 with availableLevels 14
REL_TOL = 1e-9

_PRIMES_FILE = Path(__file__).resolve().parents[1] / "Cerium" / "benchmarks" / "bert_base" / "primes.py"


def load_primes(path=None):
    """Cerium's RNS primes (benchmarks/bert_base/primes.py), without importing Cerium."""
    text = Path(path or _PRIMES_FILE).read_text()
    m = re.search(r"Primes\s*=\s*\[([^\]]*)\]", text)
    if not m:
        raise ValueError(f"no Primes list in {path or _PRIMES_FILE}")
    return [int(v) for v in m.group(1).replace("\n", " ").split(",") if v.strip()]


class ScaleMismatch(ValueError):
    pass


class BootstrapRangeError(ValueError):
    """A bootstrap input above its bound: on Cerium the bootstrap's modular
    approximation would be off, and the error spreads to every slot."""


def _same(a, b):
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b))


class P:
    """A plaintext constant at a fixed level, with its numeric scale."""

    def __init__(self, prog, h, s, name):
        self.prog, self.h, self.s, self.name = prog, h, s, name

    def level(self):
        return self.h.level()


class E:
    """A ciphertext (simulated or Cerium) plus its numeric scale `s`."""

    __slots__ = ("prog", "h", "s")

    def __init__(self, prog, h, s):
        self.prog, self.h, self.s = prog, h, s

    # bookkeeping
    def level(self):
        return self.h.level()

    def nominal(self):
        return self.h.scale()

    def __repr__(self):
        return f"E(level={self.level()}, nominal={self.nominal()}, log2 s={math.log2(self.s):.3f})"

    def _primes_below(self, n):
        L = self.level()
        return math.prod(self.prog.primes[L - 1 - i] for i in range(n))

    # arithmetic
    def _add(self, o, sign):
        if isinstance(o, (E, P)) and not _same(self.s, o.s):
            raise ScaleMismatch(f"add: numeric scales differ (2^{math.log2(self.s):.6f} vs 2^{math.log2(o.s):.6f})")
        h = self.h + o.h if sign > 0 else self.h - o.h
        return E(self.prog, h, self.s)

    def __add__(self, o):
        return self._add(o, 1)

    def __sub__(self, o):
        return self._add(o, -1)

    def __mul__(self, o):
        return E(self.prog, self.h * o.h, self.s * o.s)

    def relin(self):
        return E(self.prog, self.h.relinearize(), self.s)

    def rescale(self):
        return E(self.prog, self.h.rescale(), self.s / self._primes_below(1))

    def dr(self):
        return E(self.prog, self.h.doubleRescale(), self.s / self._primes_below(2))

    def ms(self):
        return E(self.prog, self.h.modswitch(), self.s)

    def to_level(self, level):
        if self.level() < level:
            raise S.LevelError(f"cannot raise level {self.level()} to {level}")
        e = self
        while e.level() > level:
            e = e.ms()
        return e

    def conj(self):
        return E(self.prog, self.h.conjugate(), self.s)

    def __lshift__(self, k):
        return E(self.prog, self.h << k, self.s)

    def __rshift__(self, k):
        return E(self.prog, self.h >> k, self.s)

    # constants
    def mul_const_raw(self, value, name, out_scale=None, level=None):
        """self * value without the rescale (nominal +56), so that a later
        doubleRescale gives numeric scale `out_scale` (default: unchanged).
        Rotate here, before the rescale: Cerium's rotation noise is a fixed
        amount, small only next to the doubled scale (bert_cerium.py rotates
        at nominal 84-168, never at 56)."""
        x = self if level is None else self.to_level(level)
        div = x._primes_below(2)
        target = x.s if out_scale is None else out_scale
        c = x.prog.const(name, value, x.level(), target * div / x.s)
        return x * c

    def mul_const(self, value, name, out_scale=None, level=None):
        """self * value, then doubleRescale. Result has numeric scale
        `out_scale` (default: unchanged) at level (level or self.level()) - 2.
        """
        return self.mul_const_raw(value, name, out_scale, level).dr()

    def add_const(self, value, name):
        return self + self.prog.const(name, value, self.level(), self.s, nominal=self.nominal())


def align(a, b):
    L = min(a.level(), b.level())
    return a.to_level(L), b.to_level(L)


def mul(a, b):
    """ct * ct at the lower of the two levels, relinearized and double-rescaled."""
    a, b = align(a, b)
    return (a * b).relin().dr()


class Prog:
    """Builds one program on one backend and records its constants."""

    def __init__(self, backend="sim", primes=None, sim=None, probes=False, strict=True):
        self.probes = probes
        self.strict = strict        # sim: raise if a bootstrap input exceeds its stated bound
        if backend not in ("sim", "cerium"):
            raise ValueError(backend)
        self.backend = backend
        self.primes = primes or load_primes()
        self.sim = sim or (S.Sim() if backend == "sim" else None)
        self.consts = {}            # name -> (value, numeric scale): the runner's raw_inputs
        self._const_index = {}      # (base, level, nominal) -> [names]
        self._handles = {}          # name -> P
        self._raw = {}              # name -> value as given (for sharing)
        self.inputs = {}            # ciphertext input name -> numeric scale
        self.outputs = {}           # output name -> numeric scale (decrypt with this)
        self.sim_outputs = {}       # sim only: name -> decrypted slots
        self.bootstrap_calls = {}   # config -> calls
        self.bootstrap_peaks = []   # sim only: (site, max |input| / bound)

    def canon(self, level):
        """A convenient numeric scale at `level`: primes[L-1] * primes[L-2]."""
        return self.primes[level - 1] * self.primes[level - 2]

    # --- constants -----------------------------------------------------------------
    def const(self, base, value, level, numeric, nominal=NOMINAL):
        """A plaintext constant: a real or complex scalar, or a SLOTS vector.

        Identical constants (same base name, level, nominal scale, value and
        numeric scale) are shared, as Cerium's getPlaintextInput does.
        """
        scalar = np.isscalar(value)
        if scalar:
            value = complex(value)
            if value.imag == 0:
                value = value.real
        else:
            value = np.asarray(value)
            if value.shape != (SLOTS,):
                raise ValueError(f"constant {base}: expected {SLOTS} slots, got {value.shape}")
        key = (base, level, nominal)
        for name in self._const_index.get(key, []):
            v, s = self._raw[name], self.consts[name][1]
            same_value = (np.isscalar(v) and scalar and v == value) or (
                not np.isscalar(v) and not scalar and np.array_equal(v, value))
            if same_value and _same(s, numeric):
                return self._handles[name]
        names = self._const_index.setdefault(key, [])
        name = f"{base}_L{level}_n{nominal}_{len(names)}"
        names.append(name)
        # runner format, same on both backends: a complex scalar is a period-1
        # PeriodicPlaintextInput (as bert_cerium.py's zeroPt5_0_im)
        complex_scalar = scalar and isinstance(value, complex)
        stored = np.array([value]) if complex_scalar else (float(value) if scalar else value)
        if self.backend == "sim":
            h = self.sim.plaintext(value, nominal, level, name=name)
        else:
            from cerium.dsl import PeriodicPlaintextInput, PlaintextInput
            if complex_scalar:
                h = PeriodicPlaintextInput(name, nominal, level, 1)
            else:
                h = PlaintextInput(name, nominal, level, scalar)
        self.consts[name] = (stored, numeric)
        self._raw[name] = value
        p = P(self, h, numeric, name)
        self._handles[name] = p
        return p

    # --- inputs and outputs ----------------------------------------------------------
    def input(self, name, level, values=None, numeric=None):
        numeric = numeric or self.canon(level)
        if self.backend == "sim":
            h = self.sim.encrypt(values, NOMINAL, level)
        else:
            from cerium.dsl import CiphertextInput
            h = CiphertextInput(name, NOMINAL, level)
        self.inputs[name] = numeric
        return E(self, h, numeric)

    def output(self, name, e):
        self.outputs[name] = e.s
        if self.backend == "sim":
            self.sim_outputs[name] = e.h.decrypt()
        else:
            from cerium.dsl import Output
            Output(name, e.h)

    def probe(self, name, e):
        """Extra output of an intermediate value, for debugging (only with probes=True)."""
        if self.probes:
            self.output(f"probe_{name}", e)

    # --- bootstrapping -------------------------------------------------------------
    def bootstrap2(self, a, b, D, bound=None, site=""):
        """b35_2 on two real ciphertexts; returns both refreshed at level 16.

        Inputs must have the same numeric scale, equal to (target / D); `b`
        must already be multiplied by i (Cerium's b35_2 adds its two inputs
        and splits real and imaginary parts after). Outputs are multiplied by
        the scalar 1 at numeric scale D (nominal 0), so they come out at
        numeric scale (input scale * D). `bound`: the largest |value| expected
        at the input (sim only: recorded as a fraction of the bound).
        """
        if not _same(a.s, b.s):
            raise ScaleMismatch("b35_2: the two inputs have different numeric scales")
        a, b = a.to_level(2), b.to_level(2)
        self.bootstrap_calls["b35_2"] = self.bootstrap_calls.get("b35_2", 0) + 1
        if self.backend == "sim":
            v = a.h + b.h                     # what bootstrap.py does before the call
            vals = v.decrypt()
            if bound is not None:
                peak = max(float(np.abs(vals.real).max()), float(np.abs(vals.imag).max()))
                self.bootstrap_peaks.append((site, peak / bound))
                if self.strict and peak > bound:
                    raise BootstrapRangeError(
                        f"bootstrap input at {site or 'b35_2'}: max |x| = {peak:.4g} exceeds bound {bound:.4g}")
            self.sim.stats.bootstraps["b35_2"] += 1
            outs = [S.Ct(self.sim, vals.real.astype(complex), NOMINAL, B35_OUT_LEVEL),
                    S.Ct(self.sim, vals.imag.astype(complex), NOMINAL, B35_OUT_LEVEL)]
        else:
            from bootstrap import bootstrap
            from cerium.dsl import BreakVector, MakeVector
            outs = BreakVector(bootstrap(MakeVector([a.h, b.h]), "b35_2", 14))
        sf = self.const("bootstrap_sf", 1.0, B35_OUT_LEVEL, float(D), nominal=0)
        return [E(self, o, a.s) * sf for o in outs]


B33_AVAILABLE = 19
B33_OUT_LEVEL = B33_AVAILABLE + 2


def _bootstrap33(self, a, D, bound=None, site=""):
    """b33 on one real ciphertext (any imaginary part is dropped); returns it
    refreshed at level 21. Scales as ``bootstrap2``: input at numeric scale
    target / D, output multiplied by the scalar 1 at numeric scale D."""
    a = a.to_level(2)
    self.bootstrap_calls["b33"] = self.bootstrap_calls.get("b33", 0) + 1
    if self.backend == "sim":
        vals = a.h.decrypt()
        if bound is not None:
            peak = float(np.abs(vals.real).max())
            self.bootstrap_peaks.append((site, peak / bound))
            if self.strict and peak > bound:
                raise BootstrapRangeError(f"bootstrap input at {site or 'b33'}: max |x| = {peak:.4g} exceeds bound {bound:.4g}")
        self.sim.stats.bootstraps["b33"] += 1
        out = S.Ct(self.sim, vals.real.astype(complex), NOMINAL, B33_OUT_LEVEL)
    else:
        from bootstrap import bootstrap
        out = bootstrap(a.h, "b33", B33_AVAILABLE)
    sf = self.const("bootstrap_sf", 1.0, B33_OUT_LEVEL, float(D), nominal=0)
    return E(self, out, a.s) * sf


Prog.bootstrap33 = _bootstrap33


def bootstrap_divisor(bound):
    """D for inputs with |x| <= bound: 2^14 for bound 1, as Cerium uses for
    values in [-1, 1]; halved for each doubling of the bound."""
    return 2.0 ** (14 - max(0, math.ceil(math.log2(bound))))


# --- Chebyshev polynomials, baby-step giant-step -----------------------------------

BABY = 8


def cheb_split(c, n):
    """p = q * T_n + r for Chebyshev coefficients c (deg p < 2n); deg r < n."""
    d = len(c) - 1
    q = np.zeros((max(1, d - n + 1),) + c.shape[1:], dtype=complex)
    r = np.zeros((n,) + c.shape[1:], dtype=complex)
    for k, ck in enumerate(c):
        if k < n:
            r[k] += ck
        elif k == n:
            q[0] += ck
        else:
            j = k - n
            q[j] += 2 * ck
            r[n - j] -= ck
    return q, r


def _trim(c):
    """Drop trailing zero coefficients. c: (k,) scalars or (k, SLOTS) slot-wise."""
    c = np.asarray(c, dtype=complex)
    nz = np.nonzero(np.abs(c).reshape(len(c), -1).max(axis=1) > 0)[0]
    return c[: nz[-1] + 1] if len(nz) else c[:1]


def _coef(v):
    """A coefficient as a constant value: scalar, or a real slot vector when it has no imaginary part."""
    if np.ndim(v) == 0:
        return v
    return v.real.copy() if not np.any(v.imag) else v


def _zero(v):
    return not np.any(v)


class ChebBasis:
    """T_1 .. T_BABY-1 and the giant steps T_8, T_16, ... of an encrypted t.

    T_2k = 2 T_k^2 - 1;  T_2k+1 = 2 T_k+1 T_k - T_1 (T_1 brought to the
    product's scale by a plaintext 1 at nominal 56, no level used).
    """

    def __init__(self, t, degree, name):
        self.T = {1: t}
        self.name = name
        top = 1
        while top * 2 <= degree:
            top *= 2
        for k in range(2, BABY):
            self._make(k)
        g = BABY
        while g <= top:
            self._make(g)
            g *= 2

    def _make(self, k):
        if k in self.T:
            return self.T[k]
        if k % 2 == 0:
            a = self._make(k // 2)
            prod = a * a
            prod = prod + prod
            res = prod + prod.prog.const(f"{self.name}_minus_one", -1.0, prod.level(), prod.s, nominal=prod.nominal())
        else:
            a, b = align(self._make(k // 2 + 1), self._make(k // 2))
            prod = a * b
            prod = prod + prod
            t1 = self.T[1].to_level(prod.level())
            rf = prod.prog.const(f"{self.name}_rf", 1.0, prod.level(), prod.s / t1.s)
            res = prod - t1 * rf
        self.T[k] = res.relin().dr()
        return self.T[k]


def cheb_eval(basis, c, level, scale, name):
    """sum_k c_k T_k(t), output at exactly `level` and numeric `scale`."""
    c = _trim(c)
    d = len(c) - 1
    prog = basis.T[1].prog
    if d < BABY:
        # sum of T_k * c_k at level+2 (nominal 112), one doubleRescale, then c_0
        acc = None
        for k in range(1, d + 1):
            if _zero(c[k]):
                continue
            Tk = basis.T[k].to_level(level + 2)
            div = Tk._primes_below(2)
            term = Tk * prog.const(f"{name}_c", _coef(c[k]), level + 2, scale * div / Tk.s)
            acc = term if acc is None else acc + term
        if acc is None:
            raise ValueError("constant polynomial: no ciphertext term")
        out = acc.dr()
        if not _zero(c[0]):
            out = out.add_const(_coef(c[0]), f"{name}_c0")
        return out
    n = BABY
    while n * 2 <= d:
        n *= 2
    q, r = cheb_split(c, n)
    q, r = _trim(q), _trim(r)
    Tn = basis.T[n].to_level(level + 2)
    div = Tn._primes_below(2)
    q_scale = scale * div / Tn.s
    if len(q) == 1:
        prod = Tn.mul_const(_coef(q[0]), f"{name}_q0", out_scale=scale)
    else:
        qe = cheb_eval(basis, q, level + 2, q_scale, name)
        prod = (qe * Tn).relin().dr()
    if _zero(r):
        return prod
    if len(r) == 1:
        return prod.add_const(_coef(r[0]), f"{name}_c0")
    return prod + cheb_eval(basis, r, level, scale, name)


def cheb_depth(degree):
    """Levels (multiplies) cheb_eval uses: as Lawrence's 27/59/119 -> 6/7/8."""
    if degree < BABY:
        return math.ceil(math.log2(degree + 1)) + 1
    top = BABY
    while top * 2 <= degree:
        top *= 2
    # baby steps T_2..T_7 (3) + coefficient multiply (1) + one level per split (8, 16, ..., top)
    return int(math.log2(BABY)) + 1 + int(math.log2(top // BABY)) + 1
