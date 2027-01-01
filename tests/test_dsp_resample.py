"""FFT resampling (aneforge.dsp.resample) against scipy.signal.resample."""
import numpy as np
import pytest

import aneforge.dsp as dsp
from _helpers import requires_ane


# worst relerr measured over the cases below on M4 / macOS 27: 1.6e-3
_TOL = 5e-3


def _relerr(y, ref):
  return float(np.linalg.norm(np.asarray(y, np.float64) - ref) / (np.linalg.norm(ref) + 1e-30))


# up, down and equal length, each over even/odd input and output lengths, plus a prime and length 1/2 edges
@requires_ane
@pytest.mark.parametrize("L,num", [(64, 128), (64, 101), (63, 128), (63, 101), (128, 64), (128, 63), (101, 64),
                                   (101, 63), (64, 64), (63, 63), (1000, 1536), (1536, 1000), (257, 512),
                                   (2, 7), (7, 2), (64, 1), (1, 5)])
def test_resample_matches_scipy(L, num):
  ss = pytest.importorskip("scipy.signal")
  x = np.random.default_rng(20260530).standard_normal(L).astype(np.float32)
  y = dsp.resample(x, num)
  assert y.shape == (num,) and y.dtype == np.float32
  err = _relerr(y, ss.resample(x.astype(np.float64), num))
  assert err < _TOL, f"relerr {err:.3e}"


# white noise keeps energy in the Nyquist bin; an alternating signal is nothing but that bin
@requires_ane
@pytest.mark.parametrize("L,num", [(16, 32), (32, 16), (16, 31), (31, 16)])
def test_resample_nyquist_bin(L, num):
  ss = pytest.importorskip("scipy.signal")
  x = np.cos(np.pi * np.arange(L)) + 0.25
  assert _relerr(dsp.resample(x, num), ss.resample(x, num)) < _TOL


# reference-free: a band-limited signal survives upsampling and downsampling back
@requires_ane
@pytest.mark.parametrize("L,num", [(128, 320), (127, 255)])
def test_resample_round_trip(L, num):
  t = 2.0 * np.pi * np.arange(L) / L
  x = np.sin(3 * t) + 0.5 * np.cos(11 * t) + 0.25
  assert _relerr(dsp.resample(dsp.resample(x, num), L), x) < _TOL


@pytest.mark.parametrize("num", [0, -4, 2.5, 8.0, True, None, "8"])
def test_resample_rejects_bad_num(num):
  with pytest.raises(ValueError, match="num"):
    dsp.resample(np.ones(8), num)


def test_resample_rejects_bad_x():
  with pytest.raises(ValueError, match="empty"):
    dsp.resample([], 4)
  with pytest.raises(ValueError, match="real"):
    dsp.resample(np.ones(8, np.complex64), 4)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("num", [5, 12])
def test_resample_non_finite_input_gives_nan(bad, num):
  x = np.ones(8)
  x[3] = bad
  y = dsp.resample(x, num)
  assert y.shape == (num,) and y.dtype == np.float32 and np.isnan(y).all()


# 65537 and 96000 are over the length cap; 16411 is a prime over the dense-DFT stage cap
@pytest.mark.parametrize("n", [16411, 65537, 96000])
def test_resample_rejects_unsupported_length(n):
  with pytest.raises(ValueError, match=rf"len\(x\)={n} is too long"):
    dsp.resample(np.ones(n), 1000)
  with pytest.raises(ValueError, match=f"num={n} is too long"):
    dsp.resample(np.ones(1000), n)


@requires_ane
@pytest.mark.parametrize("L,num", [(65536, 1000), (1000, 65536)])
def test_resample_longest_supported_length(L, num):
  ss = pytest.importorskip("scipy.signal")
  x = np.random.default_rng(20260530).standard_normal(L).astype(np.float32)
  assert _relerr(dsp.resample(x, num), ss.resample(x.astype(np.float64), num)) < _TOL


def test_resample_same_length_returns_a_copy():
  x = np.arange(5, dtype=np.float32)
  y = dsp.resample(x, np.int64(5))
  np.testing.assert_array_equal(y, x)
  assert not np.shares_memory(x, y)
