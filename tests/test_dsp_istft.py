"""Inverse STFT (aneforge.dsp.istft): COLA overlap-add, plus the on-ANE round trip.

The squared-window envelope is host-side numpy, so it is checked here without an ANE.
The defining `istft(stft(x)) ~ x` check dispatches FFTs and is marked `requires_ane`.
"""
import warnings

import numpy as np
import pytest

import aneforge.dsp as dsp
from _helpers import requires_ane


def _rel(a, b) -> float:
  a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def _analysis_frames(x: np.ndarray, w: np.ndarray, hop: int) -> np.ndarray:
  """Exact (numpy) inverse of each analysis frame: irfft(rfft(x[t]*w))."""
  win = w.shape[0]
  n_frames = 1 + (x.shape[0] - win) // hop
  frames = np.empty((n_frames, win), np.float64)
  for t in range(n_frames):
    seg = x[t * hop:t * hop + win] * w
    frames[t] = np.fft.irfft(np.fft.rfft(seg), n=win)
  return frames


def test_hermitian_spectrum_matches_irfft():
  rng = np.random.default_rng(3)
  x = rng.standard_normal(256)
  F = np.fft.rfft(x)
  Yr, Yi = dsp._hermitian_spectrum(F.real, F.imag, 256)
  y = np.fft.ifft(Yr.astype(np.float64) + 1j * Yi.astype(np.float64)).real
  assert _rel(y, x) < 1e-5


def test_overlap_add_guards_tiny_envelope():
  """env <= 1e-10 is not divided (scipy leaves the raw overlap-add sum)."""
  w = np.array([2.0 ** -20, 1.0, 1.0, 1.0])
  y = dsp._overlap_add(np.ones((1, 4)), w, hop=4)
  assert y[0] == np.float32(2.0 ** -20)            # 2^-40 envelope: unscaled, not 2^20
  assert y[1] == np.float32(1.0)
  assert np.isfinite(y).all()


def test_overlap_add_boxcar_reconstructs_including_edges():
  """Reference-free: w=1, so the denominator is the coverage count (1 at the edges, 2 inside)."""
  win, hop = 64, 32
  rng = np.random.default_rng(1)
  x = rng.standard_normal(512)
  frames = _analysis_frames(x, np.ones(win), hop)
  y = dsp._overlap_add(frames, np.ones(win), hop)
  assert y.shape == x.shape
  assert _rel(y, x) < 1e-5


@pytest.mark.parametrize("window", ["hann", "hamming"])
def test_overlap_add_half_overlap_reconstructs_interior(window):
  win, hop = 256, 128
  rng = np.random.default_rng(0)
  x = rng.standard_normal(2048)
  w = dsp.get_window(window, win).astype(np.float64)
  y = dsp._overlap_add(_analysis_frames(x, w, hop), w, hop)
  assert y.shape == x.shape
  assert _rel(y[hop:-hop], x[hop:-hop]) < 1e-5


def test_overlap_add_matches_scipy_istft():
  """Second oracle: same window, hop, and 1e-10 edge guard as scipy.signal.istft."""
  scipy_signal = pytest.importorskip("scipy.signal")
  win, hop = 256, 128
  rng = np.random.default_rng(0)
  x = rng.standard_normal(2000)                      # tail is not an integer number of hops
  w = dsp.get_window("hann", win)
  y = dsp._overlap_add(_analysis_frames(x, w.astype(np.float64), hop), w, hop)
  expect = (x.shape[0] - win) // hop * hop + win
  assert y.shape == (expect,)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)     # hann endpoints fail scipy's NOLA check
    _, _, Z = scipy_signal.stft(x, nperseg=win, noverlap=win - hop, window=w,
                                boundary=None, padded=False)
    _, ys = scipy_signal.istft(Z, nperseg=win, noverlap=win - hop, window=w, boundary=False)
  assert ys.shape == y.shape
  assert _rel(y, ys) < 1e-5
  assert _rel(y[hop:-hop], x[hop:expect - hop]) < 1e-5


@requires_ane
@pytest.mark.parametrize("hop", [128, 64])
def test_istft_roundtrip_hann(hop):
  """istft(stft(x)) ~ x. hop 128 is 50% overlap (the defining case); 64 is stft's default."""
  rng = np.random.default_rng(20260530)
  x = rng.standard_normal(2048).astype(np.float32)
  win = 256
  y = dsp.istft(dsp.stft(x, win=win, hop=hop, window="hann"), win=win, hop=hop, window="hann")
  assert y.shape == x.shape and y.dtype == np.float32
  err = _rel(y[hop:-hop], x[hop:-hop])
  assert err < 5e-3, f"hop={hop} interior relerr {err:.3e}"


@requires_ane
def test_istft_matches_scipy_on_device():
  scipy_signal = pytest.importorskip("scipy.signal")
  rng = np.random.default_rng(7)
  x = rng.standard_normal(2048).astype(np.float32)
  win, hop = 256, 128
  w = dsp.get_window("hann", win)
  y = dsp.istft(dsp.stft(x, win=w, hop=hop), win=w, hop=hop)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    _, _, Z = scipy_signal.stft(x, nperseg=win, noverlap=win - hop, window=w,
                                boundary=None, padded=False)
    _, ys = scipy_signal.istft(Z, nperseg=win, noverlap=win - hop, window=w, boundary=False)
  err = _rel(y[hop:-hop], np.asarray(ys)[hop:-hop])
  assert err < 5e-3, f"vs scipy interior relerr {err:.3e}"


@requires_ane
def test_istft_drops_partial_tail():
  rng = np.random.default_rng(11)
  x = rng.standard_normal(2000).astype(np.float32)
  win, hop = 256, 128
  y = dsp.istft(dsp.stft(x, win=win, hop=hop, window="hann"), win=win, hop=hop, window="hann")
  expect = (x.shape[0] - win) // hop * hop + win
  assert y.shape == (expect,)
  err = _rel(y[hop:-hop], x[hop:expect - hop])
  assert err < 5e-3, f"truncated interior relerr {err:.3e}"
