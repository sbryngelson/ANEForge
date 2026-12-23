"""erfinv and ndtri: off-device form checks + scipy-oracle accuracy on the ANE (aneforge.special)."""
from math import erf

import numpy as np
import pytest

import aneforge as af
from aneforge import special
from _helpers import requires_ane


def _fp16_values(lo, hi):
  """Every fp16 value in [lo, hi) for 0 < lo < hi, as rows of 256 (a few of the smallest are dropped to fill rows)."""
  bits = np.arange(np.float16(lo).view(np.uint16), np.float16(hi).view(np.uint16), dtype=np.uint16)
  xs = bits.view(np.float16)
  return xs[xs.size % 256:].reshape(-1, 256)


def _run(fn, rows):
  net = af.compile(fn(af.input((1, rows.shape[1]))))
  out = np.concatenate([np.asarray(net(r[None])) for r in rows]).astype(np.float64)
  net.release()
  return out


# -- form checks (off-device, CI-verifiable) ----------------------------------

def _poly(w):
  return np.polyval(special._ERFINV_W, w - special._ERFINV_C)


def test_erfinv_polynomial_inverts_erf():
  # Reference-free: math.erf(x * poly(w)) must give x back.
  for x in (1e-3, 0.1, 0.5, 0.9, 0.99, 0.9995):
    assert abs(erf(x * _poly(-np.log1p(-x * x))) - x) < 5e-4


def test_erfinv_value_at_the_origin():
  # erfinv(x) = sqrt(pi)/2 * x + O(x^3); catches a bad refit.
  assert np.isclose(_poly(0.0), np.sqrt(np.pi) / 2.0, rtol=1e-3)


def test_erfinv_coefficients_are_normal_fp16():
  # Constants fold to fp16; one below 2^-14 loses precision or is flushed to 0.
  assert np.abs(special._ERFINV_W).min() >= 2.0 ** -14


def test_erfinv_and_ndtri_are_exported():
  assert {"erfinv", "ndtri"} <= set(special.__all__)


# -- on-device ----------------------------------------------------------------

@requires_ane
def test_erfinv_matches_scipy_at_every_fp16_value():
  sp = pytest.importorskip("scipy.special")
  xs = _fp16_values(1e-3, 1.0)
  assert xs.max() == np.float16(1.0 - 2.0 ** -11)       # the last value below 1 is included
  assert np.abs(_run(special.erfinv, xs) / sp.erfinv(xs.astype(np.float64)) - 1.0).max() < 5e-3


@requires_ane
def test_erf_of_erfinv_is_the_identity():
  xs = np.linspace(-0.99, 0.99, 256).astype(np.float16)[None]
  assert np.abs(np.vectorize(erf)(_run(special.erfinv, xs)) - xs).max() < 5e-3


@requires_ane
def test_erfinv_is_odd_and_zero_at_zero():
  xs = np.linspace(-0.95, 0.95, 255).astype(np.float16)[None]
  out = _run(special.erfinv, xs)[0]
  assert out[127] == 0.0
  assert np.array_equal(out, -out[::-1])


@requires_ane
def test_ndtri_matches_scipy_at_every_fp16_value():
  sp = pytest.importorskip("scipy.special")
  ps = _fp16_values(2.0 ** -14, 1.0)
  out, ref = _run(special.ndtri, ps), sp.ndtri(ps.astype(np.float64))
  assert np.abs(out - ref).max() < 2e-2                  # |ndtri| reaches 3.8 here
  tail = np.abs(ps - 0.5) > 0.05                         # ndtri(0.5) = 0
  assert np.abs(out / ref - 1.0)[tail].max() < 5e-3
