"""Public dsp guards (windows, filters, spectral entry points).

Every one rejects its input before any ANE dispatch, so this module runs
off-device in CI. The numeric coverage of the same routines lives in the
``requires_ane`` modules next to it.
"""
import numpy as np
import pytest

import aneforge.dsp as dsp


def test_get_window_rejects_unknown_name():
  with pytest.raises(ValueError):
    dsp.get_window("nope", 16)


def test_get_window_rejects_wrong_array_length():
  with pytest.raises(ValueError):
    dsp.get_window(np.ones(5, np.float32), 16)


def test_fir_filter_rejects_taps_longer_than_signal():
  with pytest.raises(ValueError):
    dsp.fir_filter(np.ones(4, np.float32), np.ones(9, np.float32))


def test_fir_filter_rejects_unknown_mode():
  with pytest.raises(ValueError):
    dsp.fir_filter(np.ones(16, np.float32), np.ones(3, np.float32), mode="xx")


def test_freq_filter_rejects_unknown_kind():
  with pytest.raises(ValueError):
    dsp.freq_filter(np.ones(16, np.float32), "bandreject", 0.2)


def test_correlate_rejects_template_longer_than_signal():
  with pytest.raises(ValueError):
    dsp.correlate(np.ones(4, np.float32), np.ones(8, np.float32))


def test_correlate_rejects_unknown_mode():
  with pytest.raises(ValueError):
    dsp.correlate(np.ones(16, np.float32), np.ones(4, np.float32), mode="xx")


def test_autocorrelate_rejects_out_of_range_max_lag():
  with pytest.raises(ValueError):
    dsp.autocorrelate(np.ones(16, np.float32), max_lag=99)


def test_hilbert_rejects_too_short():
  with pytest.raises(ValueError):
    dsp.hilbert(np.zeros(1, np.float32))


# 65537 and 96000 are over the length cap; 16411 is a prime over the dense-DFT stage cap
@pytest.mark.parametrize("n", [16411, 65537, 96000])
def test_hilbert_rejects_unsupported_length(n):
  with pytest.raises(ValueError, match=rf"hilbert: len\(x\)={n} is too long"):
    dsp.hilbert(np.ones(n, np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n", [8, 9])
def test_hilbert_non_finite_input_gives_nan(bad, n):
  x = np.ones(n, np.float32)
  x[3] = bad
  for z in dsp.hilbert(x):
    assert z.shape == (n,) and z.dtype == np.float32 and np.isnan(z).all()


def test_welch_rejects_non_pow2_nperseg():
  with pytest.raises(ValueError):
    dsp.welch(np.ones(16, np.float32), nperseg=12)


def test_istft_rejects_non_pair():
  with pytest.raises(ValueError):
    dsp.istft(np.zeros((129, 4), np.float32), win=256)


def test_istft_rejects_mismatched_halves():
  Zr = np.zeros((129, 4), np.float32)
  Zi = np.zeros((129, 3), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=256, hop=128)


def test_istft_rejects_non_power_of_two_window():
  # stft would zero-pad the FFT and keep only win//2+1 bins, which cannot be inverted.
  Zr = np.zeros((51, 2), np.float32)
  Zi = np.zeros((51, 2), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=100, hop=50)


def test_istft_rejects_wrong_bin_count():
  Zr = np.zeros((10, 2), np.float32)
  Zi = np.zeros((10, 2), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=256, hop=128)


def test_istft_rejects_nonpositive_hop():
  Zr = np.zeros((129, 2), np.float32)
  Zi = np.zeros((129, 2), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=256, hop=0)


@pytest.mark.parametrize("hop", [128.5, 128.0, "128", True])
def test_istft_rejects_non_integer_hop(hop):
  Zr = np.zeros((129, 2), np.float32)
  Zi = np.zeros((129, 2), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=256, hop=hop)


def test_istft_rejects_hop_longer_than_window():
  # scipy raises (NOLA); overlap-add would leave uncovered samples as silent zeros.
  Zr = np.zeros((129, 2), np.float32)
  Zi = np.zeros((129, 2), np.float32)
  with pytest.raises(ValueError):
    dsp.istft((Zr, Zi), win=256, hop=257)


def test_istft_accepts_numpy_integer_hop_equal_to_window():
  Zr = np.zeros((129, 0), np.float32)
  Zi = np.zeros((129, 0), np.float32)
  assert dsp.istft((Zr, Zi), win=256, hop=np.int64(256)).shape == (0,)


def test_istft_empty_frames_is_empty():
  Zr = np.zeros((129, 0), np.float32)
  Zi = np.zeros((129, 0), np.float32)
  y = dsp.istft((Zr, Zi), win=256, hop=128)
  assert y.shape == (0,) and y.dtype == np.float32
