"""fp16 range guard for the on-ANE FFTs in aneforge.dsp (#318).

The staged FFT is fp16 end to end, so unscaled inputs overflow near |bin| = 65504 and lose
precision in the subnormal range. dsp scales every FFT input to sum|x| ~ 3e4 by a power of two.
`_fp16_scale` is host-side and checked without an ANE; the rest dispatch and are `requires_ane`.
"""
import numpy as np
import pytest

import aneforge.dsp as dsp
from _helpers import requires_ane

AMPS = [1e-4, 1e-2, 1.0, 1e3, 1e4]


def _rel(a, b) -> float:
  a = np.asarray(a, np.complex128); b = np.asarray(b, np.complex128)
  assert np.all(np.isfinite(a)), "non-finite output"
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _noise(amp, n=4096, seed=0):
  return (amp * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


@pytest.mark.parametrize("l1", [1e-9, 0.37, 1.0, 3e4, 2.9e4, 1e12])
def test_fp16_scale_is_power_of_two_in_range(l1):
  x = np.array([l1 / 2, -l1 / 2])
  s = dsp._fp16_scale(x, None)
  assert s == 2.0 ** round(np.log2(s))
  assert dsp._FP16_SUM / 2 < s * l1 <= dsp._FP16_SUM


def test_fp16_scale_complex_uses_modulus():
  assert dsp._fp16_scale(np.array([3.0]), np.array([4.0])) == dsp._fp16_scale(np.array([5.0]), None)


@pytest.mark.parametrize("bad", [0.0, np.inf, np.nan])
def test_fp16_scale_degenerate_is_one(bad):
  assert dsp._fp16_scale(np.array([bad, 0.0]), None) == 1.0


@requires_ane
@pytest.mark.parametrize("amp", AMPS)
def test_stft_flat_in_amplitude(amp):
  w = dsp.get_window("hann", 256).astype(np.float64)
  for x in (_noise(amp), (amp * np.sin(0.05 * np.arange(4096))).astype(np.float32)):
    Zr, Zi = dsp.stft(x, win=256, hop=128)
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), 256)[::128] * w
    err = _rel(Zr + 1j * Zi.astype(np.float64), np.fft.rfft(frames, axis=1).T)
    assert err < 2e-3, f"amp={amp:g} relerr {err:.2e}"


@requires_ane
def test_stft_scale_equivariant_exactly():
  """Reference-free: the scale is a power of two, so stft(c x)/c == stft(x) bit for bit."""
  x = _noise(1.0, seed=3)
  Zr, Zi = dsp.stft(x, win=256, hop=128)
  for c in (2.0 ** -12, 2.0 ** 10):
    Cr, Ci = dsp.stft((x * c).astype(np.float32), win=256, hop=128)
    np.testing.assert_array_equal(Cr / np.float32(c), Zr)
    np.testing.assert_array_equal(Ci / np.float32(c), Zi)


@requires_ane
@pytest.mark.parametrize("amp", AMPS)
def test_istft_roundtrip_flat_in_amplitude(amp):
  x = _noise(amp, seed=1)
  y = dsp.istft(dsp.stft(x, win=256, hop=128), win=256, hop=128)
  err = _rel(y[256:-256], x[256:len(y) - 256])
  assert err < 2e-3, f"amp={amp:g} relerr {err:.2e}"


@requires_ane
@pytest.mark.parametrize("amp", AMPS)
def test_fft_convolve_flat_in_amplitude(amp):
  x = _noise(amp, seed=2); h = _noise(1.0, n=31, seed=4)
  ref_short = np.convolve(x[:512].astype(np.float64), h.astype(np.float64))
  ref_long = np.convolve(x.astype(np.float64), h.astype(np.float64))
  assert _rel(dsp.fft_convolve(x[:512], h), ref_short) < 3e-3       # single block
  assert _rel(dsp.fft_convolve(x, h, block=256), ref_long) < 3e-3   # overlap-add


@requires_ane
@pytest.mark.parametrize("amp", AMPS)
def test_freq_filter_and_hilbert_flat_in_amplitude(amp):
  scipy_signal = pytest.importorskip("scipy.signal")
  x = _noise(amp, seed=5)
  X = np.fft.fft(x.astype(np.float64))
  keep = np.abs(np.fft.fftfreq(4096, d=0.5)) <= 0.3
  assert _rel(dsp.freq_filter(x, "lowpass", 0.3, fs=2.0), np.fft.ifft(X * keep).real) < 3e-3
  zr, zi = dsp.hilbert(x)
  assert _rel(zr + 1j * zi.astype(np.float64), scipy_signal.hilbert(x.astype(np.float64))) < 3e-3
