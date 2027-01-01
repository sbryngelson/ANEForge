"""aneforge.dsp - DSP toolkit on the ANE, composed from conv and the matmul-FFT (aneforge.fft)."""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aneforge as af  # noqa: E402
from aneforge.fft import _factor, fft, ifft, fft_plan, ifft_plan  # noqa: E402


# windows: short constant vectors, computed host-side, applied as fp16 muls.

def hann(M: int, sym: bool = False) -> np.ndarray:
  """Hann window (raised cosine); `sym=False` gives the periodic/DFT (STFT default) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  denom = (M - 1) if sym else M
  return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)).astype(np.float32)


def hamming(M: int, sym: bool = False) -> np.ndarray:
  """Hamming window. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  denom = (M - 1) if sym else M
  return (0.54 - 0.46 * np.cos(2.0 * np.pi * n / denom)).astype(np.float32)


def blackman(M: int, sym: bool = False) -> np.ndarray:
  """Blackman window. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  denom = (M - 1) if sym else M
  a0, a1, a2 = 0.42, 0.5, 0.08
  return (a0 - a1 * np.cos(2.0 * np.pi * n / denom)
          + a2 * np.cos(4.0 * np.pi * n / denom)).astype(np.float32)


def kaiser(M: int, beta: float = 8.6, sym: bool = False) -> np.ndarray:
  """Kaiser window (I0 Bessel ratio, np.i0). Default beta=8.6 is Blackman-like. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  alpha = ((M - 1) if sym else M) / 2.0
  return (np.i0(beta * np.sqrt(1.0 - ((n - alpha) / alpha) ** 2)) / np.i0(beta)).astype(np.float32)


def bartlett(M: int, sym: bool = False) -> np.ndarray:
  """Bartlett (triangular, zero endpoints) window. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  half = ((M - 1) if sym else M) / 2.0
  return (1.0 - np.abs(n - half) / half).astype(np.float32)


def tukey(M: int, alpha: float = 0.5, sym: bool = False) -> np.ndarray:
  """Tukey (tapered cosine) window; alpha is the taper fraction (0 = boxcar, 1 = hann). `sym=False` = periodic form."""
  if M == 1: return np.ones(1, np.float32)
  if alpha <= 0: return np.ones(M, np.float32)
  if alpha >= 1: return hann(M, sym=sym)
  N = M if sym else M + 1                                # periodic = symmetric on M+1 points, last dropped
  r = np.arange(N) / (N - 1)
  t = np.minimum(r, 1.0 - r)                             # distance to the nearer edge; taper is symmetric
  w = np.where(t < alpha / 2.0, 0.5 * (1.0 + np.cos(np.pi * (2.0 * t / alpha - 1.0))), 1.0)
  return w[:M].astype(np.float32)


def _general_cosine(M: int, a: list[float], sym: bool) -> np.ndarray:
  """Even cosine-sum window (scipy `general_cosine`): positive coefficients that alternate sign per harmonic. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  n = np.arange(M)
  denom = (M - 1) if sym else M                          # periodic = symmetric on M+1 points, last dropped
  w = np.zeros(M)
  for k, ak in enumerate(a):
    w += ((-1.0) ** k) * ak * np.cos(2.0 * np.pi * k * n / denom)
  return w.astype(np.float32)


def flattop(M: int, sym: bool = False) -> np.ndarray:
  """Flat top window (5-term cosine sum, minimal scalloping). `sym=False` = periodic (STFT) form."""
  return _general_cosine(M, [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368], sym)


def blackmanharris(M: int, sym: bool = False) -> np.ndarray:
  """Minimum 4-term Blackman-Harris window. `sym=False` = periodic (STFT) form."""
  return _general_cosine(M, [0.35875, 0.48829, 0.14128, 0.01168], sym)


def nuttall(M: int, sym: bool = False) -> np.ndarray:
  """Nuttall window (Nuttall4c). `sym=False` = periodic (STFT) form."""
  return _general_cosine(M, [0.3635819, 0.4891775, 0.1365995, 0.0106411], sym)


def cosine(M: int, sym: bool = False) -> np.ndarray:
  """Cosine (sine) window sin(pi*(n+0.5)/N). `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  N = M if sym else M + 1                                # periodic = symmetric on M+1 points, last dropped
  return np.sin(np.pi * (np.arange(N) + 0.5) / N)[:M].astype(np.float32)


def gaussian(M: int, std: float = 7.0, sym: bool = False) -> np.ndarray:
  """Gaussian window exp(-0.5*((n-(N-1)/2)/std)^2). Default std=7.0. `sym=False` = periodic (STFT) form."""
  if M == 1: return np.ones(1, np.float32)
  N = M if sym else M + 1                                # periodic = symmetric on M+1 points, last dropped
  n = np.arange(N) - (N - 1) / 2.0
  return np.exp(-n * n / (2.0 * std * std))[:M].astype(np.float32)


_WINDOWS = {"hann": hann, "hamming": hamming, "blackman": blackman,
            "kaiser": kaiser, "bartlett": bartlett, "tukey": tukey,
            "flattop": flattop, "blackmanharris": blackmanharris, "nuttall": nuttall,
            "cosine": cosine, "gaussian": gaussian}


def get_window(window, M: int) -> np.ndarray:
  """Resolve `window` (name str, 'boxcar'/None for rectangular, or an array) to a length-M fp32 coefficient vector."""
  if window is None or (isinstance(window, str) and window in ("boxcar", "rect")):
    return np.ones(M, np.float32)                        # `in` on the tuple would choke on array inputs
  if isinstance(window, str):
    if window not in _WINDOWS:
      raise ValueError(f"unknown window {window!r}; choose from {list(_WINDOWS)} or 'boxcar'")
    return _WINDOWS[window](M, sym=False)
  w = np.asarray(window, np.float32)
  if w.shape != (M,):
    raise ValueError(f"window array must have length {M}; got {w.shape}")
  return w


# signal generators: host-side numpy waveform generators (scipy.signal semantics, period 2*pi).

def sawtooth(t, width: float | np.ndarray = 1.0) -> np.ndarray:
  """Periodic sawtooth/triangle waveform, period 2*pi (scipy.signal.sawtooth). `width` in [0,1] sets the rising fraction (1 = rising ramp, 0.5 = triangle, 0 = falling)."""
  t, w = np.broadcast_arrays(np.asarray(t, np.float64), np.asarray(width, np.float64))
  tmod = np.mod(t, 2.0 * np.pi)
  valid = (w >= 0.0) & (w <= 1.0)
  rise = valid & (tmod < w * 2.0 * np.pi)
  y = np.full(t.shape, np.nan, np.float64)
  with np.errstate(divide="ignore", invalid="ignore"):
    np.copyto(y, tmod / (np.pi * w) - 1.0, where=rise)
    np.copyto(y, (np.pi * (w + 1.0) - tmod) / (np.pi * (1.0 - w)), where=valid & ~rise)
  return y.astype(np.float32)


def square(t, duty: float | np.ndarray = 0.5) -> np.ndarray:
  """Periodic square wave, period 2*pi (scipy.signal.square): +1 for the first `duty` fraction of the cycle, -1 after. `duty` in [0,1]."""
  t, w = np.broadcast_arrays(np.asarray(t, np.float64), np.asarray(duty, np.float64))
  tmod = np.mod(t, 2.0 * np.pi)
  valid = (w >= 0.0) & (w <= 1.0)
  high = valid & (tmod < w * 2.0 * np.pi)
  y = np.full(t.shape, np.nan, np.float64)
  np.copyto(y, 1.0, where=high)
  np.copyto(y, -1.0, where=valid & ~high)
  return y.astype(np.float32)


def chirp(t, f0: float, t1: float, f1: float, method: str = "linear") -> np.ndarray:
  """Frequency-swept cosine (scipy.signal.chirp, linear sweep): frequency ramps from f0 at t=0 to f1 at t=t1. Phase = 2*pi*(f0*t + (f1-f0)*t^2/(2*t1))."""
  if method not in ("linear", "lin", "li"):
    raise ValueError(f"chirp: only method='linear' is implemented; got {method!r}")
  t = np.asarray(t, np.float64)
  beta = (float(f1) - float(f0)) / float(t1)
  phase = 2.0 * np.pi * (f0 * t + 0.5 * beta * t * t)
  return np.cos(phase).astype(np.float32)


# FIR filtering. The native 1xK conv backend caps at K<=15; longer kernels route through fft_convolve.
_MAX_CONV_TAPS = 15


def fir_filter(x, taps, mode: str = "same"):
  """FIR filter y = x * taps (true convolution) on the ANE; taps flipped (ANE conv is correlation). `mode` in full/same/valid/lfilter."""
  x = np.asarray(x, np.float32).ravel()
  taps = np.asarray(taps, np.float32).ravel()
  L, K = x.shape[0], taps.shape[0]
  if K > L:
    raise ValueError(f"fir_filter: {K} taps longer than signal length {L}")

  if K > _MAX_CONV_TAPS:                              # long kernels -> FFT convolution
    full = fft_convolve(x, taps)                     # length L+K-1
    return _trim_conv(full, L, K, mode)

  # short kernels: native conv (== correlation), so flip taps and zero-pad to the requested slice.
  hflip = np.ascontiguousarray(taps[::-1]).astype(np.float16).reshape(1, 1, 1, K)
  if mode in ("full", "lfilter"): left = K - 1
  elif mode == "same": left = (K - 1) // 2
  elif mode == "valid": left = 0
  else: raise ValueError(f"fir_filter: mode must be full/same/valid/lfilter; got {mode!r}")
  if mode == "full": right = K - 1
  elif mode == "same": right = K - 1 - left
  elif mode == "lfilter": right = 0
  else:                                                # valid
    right = 0
  xp = np.concatenate([np.zeros(left, np.float32), x, np.zeros(right, np.float32)])
  Lp = xp.shape[0]
  inp = af.input((1, 1, 1, Lp))
  model = af.compile(af.conv(inp, hflip, pad=0))
  y = model(xp.astype(np.float16).reshape(1, 1, 1, Lp))
  return y.ravel().astype(np.float32)


def _trim_conv(full: np.ndarray, L: int, K: int, mode: str) -> np.ndarray:
  """Slice a length-(L+K-1) full convolution to the requested mode."""
  if mode == "full": return full
  if mode == "valid": return full[K - 1:L]
  if mode == "lfilter": return full[:L]
  if mode == "same":
    start = (K - 1) // 2
    return full[start:start + L]
  raise ValueError(f"mode must be full/same/valid/lfilter; got {mode!r}")


# FFT convolution - linear convolution via the matmul-FFT (overlap-add)

def _next_fft_size(n: int) -> int:
  """Smallest power of two >= n (factors cleanly, keeps the staged FFT balanced)."""
  return 1 << max(1, int(math.ceil(math.log2(max(2, n)))))


def fft_convolve(x, h, block: int | None = None):
  """Linear convolution y = x * h via the FFT, length L+K-1; long signals use overlap-add against the cached kernel spectrum."""
  x = np.asarray(x, np.float32).ravel()
  h = np.asarray(h, np.float32).ravel()
  L, K = x.shape[0], h.shape[0]
  out_len = L + K - 1

  # single-block path: one FFT covers the whole linear convolution.
  if block is None:
    single = _next_fft_size(out_len)
    if L <= 4 * K or single <= 1024:
      return _fft_conv_block(x, h, single)[:out_len].astype(np.float32)
    block = single  # (not reached for the common case; kept for explicitness)

  # overlap-add: choose an FFT size, step = N-K+1 samples per block.
  N = _next_fft_size(max(block, 2 * K))
  step = N - K + 1
  fplan = fft_plan(N); iplan = ifft_plan(N)
  Hr, Hi = _fft_scaled(np.pad(h, (0, N - K)), None, N, fplan)
  y = np.zeros(out_len, np.float32)
  for start in range(0, L, step):
    seg = x[start:start + step]
    seg = np.pad(seg, (0, N - seg.shape[0]))
    Xr, Xi = _fft_scaled(seg, None, N, fplan)
    Yr = Xr * Hr - Xi * Hi
    Yi = Xr * Hi + Xi * Hr
    yr = _ifft_real_scaled(Yr, Yi, N, iplan)
    end = min(start + N, out_len)
    y[start:end] += yr[:end - start].astype(np.float32)
  return y


# The staged FFT takes fp16 input, keeps fp16 intermediates, and returns fp16. Every output bin
# and every stage's partial sum is bounded by sum|x| (unit-modulus twiddles), so scaling the input
# to sum|x| = _FP16_SUM cannot overflow (fp16 max 65504), and it lifts small signals out of the
# fp16 subnormal range (< 6.1e-5). The scale is a power of two, so applying and undoing it on
# the host is exact.
_FP16_SUM = 30000.0


def _fp16_scale(re: np.ndarray, im: np.ndarray | None) -> float:
  """Power-of-two s with s*sum|re + i*im| in (_FP16_SUM/2, _FP16_SUM]; 1.0 for an all-zero input."""
  a = np.abs(re.astype(np.float64)) if im is None else np.hypot(re.astype(np.float64), im.astype(np.float64))
  l1 = float(np.sum(a))
  if not np.isfinite(l1) or l1 == 0.0: return 1.0
  return float(2.0 ** math.floor(math.log2(_FP16_SUM / l1)))


def _fft_scaled(xr, xi, N: int, plan=None) -> tuple[np.ndarray, np.ndarray]:
  """Forward FFT on the ANE with the input scaled into fp16 range (see _FP16_SUM); returns fp64 (Xr, Xi).
  `xi=None` is a real input."""
  xr = np.asarray(xr, np.float64).ravel()
  xi = None if xi is None else np.asarray(xi, np.float64).ravel()
  s = _fp16_scale(xr, xi)
  zr = (xr * s).astype(np.float32)
  zi = np.zeros(N, np.float32) if xi is None else (xi * s).astype(np.float32)
  Xr, Xi = (plan(zr, zi) if plan is not None else fft(zr, zi, N))
  return Xr.astype(np.float64) / s, Xi.astype(np.float64) / s


def _ifft_scaled(Yr: np.ndarray, Yi: np.ndarray, N: int, iplan=None) -> tuple[np.ndarray, np.ndarray]:
  """Inverse FFT on the ANE with the spectrum scaled into fp16 range (the iFFT sums before its 1/N); returns fp64 (yr, yi)."""
  Yr = np.asarray(Yr, np.float64); Yi = np.asarray(Yi, np.float64)
  s = _fp16_scale(Yr, Yi)
  Ys_r = (Yr * s).astype(np.float32)
  Ys_i = (Yi * s).astype(np.float32)
  yr, yi = (iplan(Ys_r, Ys_i) if iplan is not None else ifft(Ys_r, Ys_i, N))
  return yr.astype(np.float64) / s, yi.astype(np.float64) / s


def _ifft_real_scaled(Yr: np.ndarray, Yi: np.ndarray, N: int, iplan=None) -> np.ndarray:
  """Real part of `_ifft_scaled`: inverse-FFT a (Hermitian) spectrum to a real signal."""
  return _ifft_scaled(Yr, Yi, N, iplan)[0]


# Longest FFT, and largest single dense-DFT stage, that compile for the ANE (measured on M5 Pro).
_FFT_MAX_LEN = 65536
_FFT_MAX_STAGE = 16384


def _check_fft_len(what: str, N: int) -> None:
  """Raise ValueError if a length-N FFT does not compile for the ANE; `what` names the function and argument."""
  if N > _FFT_MAX_LEN or max(_factor(N)) > _FFT_MAX_STAGE:
    raise ValueError(f"{what}={N} is too long for the ANE FFT (max {_FFT_MAX_LEN}, "
                     f"with no prime factor above {_FFT_MAX_STAGE})")


def _fft_conv_block(x: np.ndarray, h: np.ndarray, N: int) -> np.ndarray:
  """One-block FFT convolution at transform size N (>= len(x)+len(h)-1)."""
  L, K = x.shape[0], h.shape[0]
  Xr, Xi = _fft_scaled(np.pad(x, (0, N - L)), None, N)
  Hr, Hi = _fft_scaled(np.pad(h, (0, N - K)), None, N)
  Yr = Xr * Hr - Xi * Hi
  Yi = Xr * Hi + Xi * Hr
  return _ifft_real_scaled(Yr, Yi, N)


# frequency-domain filtering - FFT -> mask spectrum -> iFFT

def freq_filter(x, kind: str, cutoff, fs: float = 2.0):
  """Brick-wall frequency-domain filter: FFT, zero the rejected bins, inverse-FFT. `kind` in lowpass/highpass/bandpass/bandstop."""
  x = np.asarray(x, np.float32).ravel()
  L = x.shape[0]
  N = _next_fft_size(L)
  freqs = np.fft.fftfreq(N, d=1.0 / fs)                # bin center frequencies
  absf = np.abs(freqs)

  if kind in ("lowpass", "highpass"):
    fc = float(np.asarray(cutoff).ravel()[0])
    passband = (absf <= fc) if kind == "lowpass" else (absf >= fc)
  elif kind in ("bandpass", "bandstop"):
    lo, hi = (float(c) for c in np.asarray(cutoff).ravel()[:2])
    inband = (absf >= lo) & (absf <= hi)
    passband = inband if kind == "bandpass" else ~inband
  else:
    raise ValueError(f"freq_filter: kind must be lowpass/highpass/bandpass/bandstop; got {kind!r}")
  mask = passband.astype(np.float32)

  Xr, Xi = _fft_scaled(np.pad(x, (0, N - L)), None, N)
  Xr = Xr * mask
  Xi = Xi * mask
  yr = _ifft_real_scaled(Xr, Xi, N)                   # fp16-range-guarded iFFT
  return yr[:L].astype(np.float32)


# STFT / spectrogram - windowed framed FFTs (one aneforge.fft per frame)

def _frame(x: np.ndarray, win_len: int, hop: int) -> np.ndarray:
  """Split `x` into overlapping frames [n_frames, win_len] (no boundary pad; trailing partial frame dropped)."""
  if x.shape[0] < win_len: return np.empty((0, win_len), x.dtype)
  n_frames = 1 + (x.shape[0] - win_len) // hop
  idx = np.arange(win_len)[None, :] + hop * np.arange(n_frames)[:, None]
  return x[idx]


def stft(x, win=256, hop=None, window: str = "hann"):
  """Short-time Fourier transform: window each frame, FFT, stack. Returns (Zr, Zi), each [n_freq, n_frames] (no 1/sum(win) scaling)."""
  x = np.asarray(x, np.float32).ravel()
  if isinstance(win, (int, np.integer)):
    win_len = int(win)
    w = get_window(window, win_len)
  else:
    w = np.asarray(win, np.float32).ravel()
    win_len = w.shape[0]
  if hop is None: hop = win_len // 4
  N = _next_fft_size(win_len)
  n_freq = win_len // 2 + 1

  frames = _frame(x, win_len, hop) * w                 # [n_frames, win_len], windowed
  n_frames = frames.shape[0]
  plan = fft_plan(N)
  Zr = np.empty((n_freq, n_frames), np.float32)
  Zi = np.empty((n_freq, n_frames), np.float32)
  for t in range(n_frames):
    fr = np.pad(frames[t], (0, N - win_len))
    Fr, Fi = _fft_scaled(fr, None, N, plan)              # per-frame fp16-range scale
    Zr[:, t] = Fr[:n_freq]
    Zi[:, t] = Fi[:n_freq]
  return Zr, Zi


def _hermitian_spectrum(zr: np.ndarray, zi: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
  """Expand a one-sided real spectrum (length N//2+1) to a length-N Hermitian pair.

  DC and Nyquist imaginaries are cleared, matching `numpy.fft.irfft` (a real signal's
  forward FFT only lands there by fp16 noise)."""
  zr = np.asarray(zr, np.float32).reshape(-1)
  zi = np.asarray(zi, np.float32).reshape(-1)
  Yr = np.empty(N, np.float32)
  Yi = np.empty(N, np.float32)
  h = N // 2 + 1                                          # one-sided length, Nyquist included
  Yr[:h] = zr
  Yi[:h] = zi
  Yi[0] = 0.0
  Yi[N // 2] = 0.0                                        # Nyquist is real for even N
  Yr[h:] = zr[-2:0:-1]                                    # X[N-k] = conj(X[k]), k = 1..N/2-1
  Yi[h:] = -zi[-2:0:-1]
  return Yr, Yi


def _overlap_add(frames: np.ndarray, w: np.ndarray, hop: int) -> np.ndarray:
  """Window `frames` [n_frames, win], overlap-add at `hop`, divide by the accumulated w^2.

  Bins whose envelope is at or below 1e-10 are left as the raw sum (not divided), the same
  guard as `scipy.signal.istft` -- hann's endpoints are exactly zero and must not blow up."""
  n_frames, win_len = frames.shape
  out_len = (n_frames - 1) * hop + win_len
  acc = np.zeros(out_len, np.float64)
  env = np.zeros(out_len, np.float64)
  w64 = np.asarray(w, np.float64)
  w2 = w64 * w64
  for t in range(n_frames):
    a = t * hop
    acc[a:a + win_len] += frames[t] * w64                 # synthesis window, same as analysis
    env[a:a + win_len] += w2                              # COLA denominator: sum of w^2
  acc /= np.where(env > 1e-10, env, 1.0)                 # near-zero edges stay the raw sum
  return acc.astype(np.float32)


def istft(Z, win=256, hop=None, window: str = "hann"):
  """Inverse STFT by overlap-add. `Z` is the `(Zr, Zi)` pair from `stft` (one-sided
  `[n_freq, n_frames]` halves, no 1/sum(win) scaling). Each frame is inverse-FFT'd on the ANE
  (`ifft_plan` plus the fp16-range guard in `_ifft_real_scaled`), re-windowed, and overlap-added
  at `hop`; the sum is divided by the accumulated squared-window envelope. Envelope bins at or
  below 1e-10 (hann endpoints) are left unscaled, matching `scipy.signal.istft`. `win` must be
  a power of two so the stored half is a complete real FFT, and `hop` an integer in [1, win].
  Returns the reconstructed signal of length `(n_frames - 1)*hop + win` (`stft` drops a
  trailing partial frame). Only the interior is accurate: within about one hop of either end
  the envelope approaches zero (hann is zero at n=0), and dividing by it amplifies the fp16
  error of each frame, so those samples can be wrong by O(1) where scipy's float64 path is not."""
  if isinstance(Z, (str, bytes)) or not isinstance(Z, (tuple, list)) or len(Z) != 2:
    raise ValueError("istft: expected the (Zr, Zi) pair returned by stft")
  Zr = np.asarray(Z[0], np.float32)
  Zi = np.asarray(Z[1], np.float32)
  if Zr.ndim != 2 or Zi.shape != Zr.shape:
    raise ValueError(f"istft: Zr and Zi must share shape [n_freq, n_frames]; got {Zr.shape} and {Zi.shape}")
  n_freq, n_frames = int(Zr.shape[0]), int(Zr.shape[1])
  if isinstance(win, (int, np.integer)):
    win_len = int(win)
    w = get_window(window, win_len)
  else:
    w = np.asarray(win, np.float32).ravel()
    win_len = int(w.shape[0])
  if hop is None: hop = win_len // 4                      # same default as stft (75% overlap)
  if isinstance(hop, bool) or not isinstance(hop, (int, np.integer)):
    raise ValueError(f"istft: hop must be an integer; got {hop!r}")
  hop = int(hop)
  if not 1 <= hop <= win_len:                             # hop > win leaves gaps no frame covers
    raise ValueError(f"istft: hop must be in [1, {win_len}]; got {hop}")
  N = _next_fft_size(win_len)
  if N != win_len:
    raise ValueError(f"istft: win length {win_len} must be a power of two "
                     f"(the on-ANE FFT pads to {N}, so stft's half-spectrum is not invertible)")
  if n_freq != N // 2 + 1:
    raise ValueError(f"istft: expected {N // 2 + 1} frequency bins for win {win_len}; got {n_freq}")
  if n_frames == 0:
    return np.zeros(0, np.float32)                        # nothing to invert; no ANE dispatch
  iplan = ifft_plan(N)
  frames = np.empty((n_frames, win_len), np.float64)
  for t in range(n_frames):
    Yr, Yi = _hermitian_spectrum(Zr[:, t], Zi[:, t], N)
    frames[t] = _ifft_real_scaled(Yr, Yi, N, iplan)      # real iFFT, pre-scaled into fp16 range
  return _overlap_add(frames, w, hop)


def spectrogram(x, win=256, hop=None, window: str = "hann", mode: str = "magnitude"):
  """Magnitude (or power) spectrogram = |STFT|; `mode` in {'magnitude','power'}."""
  Zr, Zi = stft(x, win=win, hop=hop, window=window)
  p = Zr.astype(np.float32) ** 2 + Zi.astype(np.float32) ** 2
  return p if mode == "power" else np.sqrt(p)


# correlation - convolution without the kernel flip

def correlate(a, b, mode: str = "valid"):
  """Cross-correlation r[k] = sum_n a[n+k] * b[n] on the ANE; short templates (Lb<=15) use the CrossCorrelation bridge, wider ones FFT. `mode` in valid/full/same."""
  a = np.asarray(a, np.float32).ravel()
  b = np.asarray(b, np.float32).ravel()
  La, Lb = a.shape[0], b.shape[0]
  if Lb >= La:
    raise ValueError(f"correlate: template length {Lb} must be < signal length {La} "
                     f"(CrossCorrelation bridge requires a strictly smaller template)")
  if mode == "valid": ap = a
  elif mode == "full":
    ap = np.concatenate([np.zeros(Lb - 1, np.float32), a, np.zeros(Lb - 1, np.float32)])
  elif mode == "same":
    pad = (Lb - 1) // 2
    ap = np.concatenate([np.zeros(pad, np.float32), a, np.zeros(Lb - 1 - pad, np.float32)])
  else:
    raise ValueError(f"correlate: mode must be valid/full/same; got {mode!r}")

  # wide template -> FFT: correlate(ap,b) == full-convolve(ap, reverse(b)) sliced.
  if Lb > _MAX_CONV_TAPS:
    full = fft_convolve(ap, b[::-1])                 # length len(ap)+Lb-1
    return full[Lb - 1:ap.shape[0]].astype(np.float32)

  Wp = ap.shape[0]
  model = af.compile(af.cross_correlation(af.input((1, Wp)), af.input((1, Lb))))
  y = model(ap.astype(np.float16).reshape(1, Wp), b.astype(np.float16).reshape(1, Lb))
  return y.ravel().astype(np.float32)


def autocorrelate(x, max_lag: int | None = None):
  """Autocorrelation r[k] for lags k=0..max_lag, on the ANE (correlation against the signal's own prefix); `max_lag` defaults to len(x)//4."""
  x = np.asarray(x, np.float32).ravel()
  L = x.shape[0]
  if max_lag is None: max_lag = L // 4
  tmpl_len = L - max_lag
  if tmpl_len < 1 or tmpl_len >= L:
    raise ValueError(f"autocorrelate: max_lag={max_lag} out of range for length {L}")
  tmpl = x[:tmpl_len]
  return correlate(x, tmpl, mode="valid")


# IIR - ARCH-LIMITED: provided only as a fixed-length FIR unroll

def iir_filter(x, b, a, n_taps: int = 256):
  """Arch-limited IIR via a fixed-length FIR unroll: truncate the IIR impulse response to `n_taps` and run as FIR (a direct IIR is the scan recurrence the ANE lacks)."""
  import scipy.signal as ss
  b = np.asarray(b, np.float64).ravel()
  a = np.asarray(a, np.float64).ravel()
  # truncated impulse response (response to a unit impulse, n_taps long)
  imp = np.zeros(n_taps, np.float64)
  imp[0] = 1.0
  ir = ss.lfilter(b, a, imp).astype(np.float32)        # type: ignore[union-attr]  # lfilter returns ndarray; stubs over-constrain return
  return fir_filter(x, ir, mode="lfilter")


def hilbert(x):
  """Analytic signal via the on-ANE FFT: z(t) = x(t) + i * H[x](t).

  Returns (z_re, z_im) as numpy arrays: z_re == x and z_im is the Hilbert transform.
  Any length from 2 to 65536 with no prime factor above 16384 works -- the staged FFT plans for
  exactly N and does not pad (a prime N degenerates to one dense N x N DFT, as everywhere else in
  aneforge.fft). Other lengths do not compile for the ANE and raise ValueError.
  NaN or Inf in `x` makes both results all NaN, as in scipy.
  Oracle: `scipy.signal.hilbert`.
  """
  x = np.asarray(x, np.float32).ravel()
  N = x.shape[0]
  if N < 2: raise ValueError(f"hilbert: need at least 2 samples; got {N}")
  _check_fft_len("hilbert: len(x)", N)
  if not np.isfinite(x).all():                           # the ANE iFFT would return finite garbage
    return np.full(N, np.nan, np.float32), np.full(N, np.nan, np.float32)
  # one-sided response in the freq domain. Even N has a Nyquist bin to halve, odd N does not --
  # applying the even branch to an odd length double-counts the top bin (relerr 2.6e-02 vs 1.2e-03
  # at N=255). Same split as scipy.signal.hilbert.
  h = np.zeros(N, np.float32)
  h[0] = 1.0
  if N % 2 == 0:
    h[1:N // 2] = 2.0
    h[N // 2] = 1.0
  else:
    h[1:(N + 1) // 2] = 2.0
  # FFT of x, apply the (real) one-sided response, IFFT back to the analytic signal
  Xr, Xi = _fft_scaled(x, None, N)
  y_re, y_im = _ifft_scaled(Xr * h, Xi * h, N)
  return y_re.astype(np.float32), y_im.astype(np.float32)


def resample(x, num: int) -> np.ndarray:
  """Resample a real signal to `num` samples by the FFT method (scipy.signal.resample).

  The one-sided spectrum of `x` (flattened) is truncated or zero-padded to the new length, then
  inverse-transformed, so the signal is treated as periodic. Both FFTs run on the ANE at exactly
  len(x) and `num` points (a prime length is one dense DFT, as elsewhere in aneforge.fft).
  `num == len(x)` returns a copy. The fp16 error scales with the whole input, not with what is kept,
  so cutting a long signal to a few samples is the least accurate case in relative terms.
  NaN or Inf in `x` makes the whole result NaN, as in scipy. A transform length above 65536, or with a
  prime factor above 16384, does not compile for the ANE and raises ValueError.
  """
  if np.iscomplexobj(x):
    raise ValueError("resample: x must be real")
  x = np.array(x, np.float32).ravel()                    # always a copy
  L = x.shape[0]
  if L == 0:
    raise ValueError("resample: x is empty")
  if isinstance(num, bool) or not isinstance(num, (int, np.integer)) or num < 1:
    raise ValueError(f"resample: num must be a positive integer; got {num!r}")
  num = int(num)
  if num == L: return x
  if L == 1: return np.full(num, x[0], np.float32)       # a single sample is a constant signal
  if num == 1: return np.array([np.mean(x, dtype=np.float64)], np.float32)   # only DC survives
  _check_fft_len("resample: len(x)", L)
  _check_fft_len("resample: num", num)
  if not np.isfinite(x).all(): return np.full(num, np.nan, np.float32)   # the ANE iFFT would return finite garbage
  Xr, Xi = _fft_scaled(x, None, L)
  n = min(num, L)
  h = n // 2 + 1                                         # bins both lengths share
  Yr = np.zeros(num // 2 + 1); Yi = np.zeros(num // 2 + 1)
  Yr[:h] = Xr[:h]; Yi[:h] = Xi[:h]
  if n % 2 == 0:
    # the bin at n/2 is Nyquist on the shorter side only: folding (down) doubles it, splitting (up) halves it
    g = 2.0 if num < L else 0.5
    Yr[n // 2] *= g; Yi[n // 2] *= g
  Yi[0] = 0.0
  if num % 2 == 0: Yi[-1] = 0.0                          # real output, as numpy.fft.irfft
  tail = slice((num - 1) // 2, 0, -1)                    # Y[num-k] = conj(Y[k])
  y = _ifft_real_scaled(np.concatenate([Yr, Yr[tail]]), np.concatenate([Yi, -Yi[tail]]), num)
  return (y * (num / L)).astype(np.float32)


def detrend(x, type: str = "linear", axis: int = -1) -> np.ndarray:  # noqa: A002
  """Remove linear or constant trend along `axis` from `x`. Matches scipy.signal.detrend."""
  if type not in ("linear", "constant", "l", "c"):
    raise ValueError(f"detrend: type must be 'linear' or 'constant'; got {type!r}")
  arr = np.asarray(x)
  if arr.dtype.kind not in ("f", "c"):
    arr = arr.astype(np.float64)
  if arr.size == 0:
    return arr.copy()
  if type in ("constant", "c"):
    return arr - np.mean(arr, axis=axis, keepdims=True)
  N = arr.shape[axis]
  if N <= 1:
    return np.zeros_like(arr)
  arr_moved = np.moveaxis(arr, axis, -1)
  orig_dtype = arr.dtype
  y = arr_moved.astype(np.float64)
  t = np.arange(N, dtype=np.float64) - (N - 1) * 0.5
  t_var = N * (N * N - 1.0) / 12.0
  y_mean = np.mean(y, axis=-1, keepdims=True)
  slope = np.sum((y - y_mean) * t, axis=-1, keepdims=True) / t_var
  trend = slope * t + y_mean
  res = np.moveaxis(y - trend, -1, axis)
  return res.astype(orig_dtype)


__all__ = [
  "hann", "hamming", "blackman", "kaiser", "bartlett", "tukey",
  "flattop", "blackmanharris", "nuttall", "cosine", "gaussian", "get_window",
  "sawtooth", "square", "chirp",
  "fir_filter", "fft_convolve", "freq_filter", "stft", "istft", "spectrogram",
  "correlate", "autocorrelate", "iir_filter", "hilbert", "resample", "detrend",
]


# self-test / validation vs scipy.signal / numpy

def _relerr(y, ref):
  y = np.asarray(y, np.float64); ref = np.asarray(ref, np.float64)
  d = np.linalg.norm(y - ref)
  n = np.linalg.norm(ref)
  return float(d / (n + 1e-30))


def welch(x, fs: float = 1.0, nperseg: int = 256, noverlap=None, window: str = "hann",
          scaling: str = "density"):
  """Welch power spectral density from the on-ANE `stft`: window, segment, average the squared
  magnitudes, normalize. Matches `scipy.signal.welch(..., detrend=False)` (no per-segment
  detrending). `scaling`: 'density' (1/(fs*sum(w^2))) or 'spectrum' (1/sum(w)^2); the one-sided
  spectrum doubles interior bins. Returns (f, Pxx)."""
  if nperseg & (nperseg - 1):
    raise ValueError("welch: nperseg must be a power of two (the staged on-ANE FFT pads to one, which would shift the bins)")
  if noverlap is None: noverlap = nperseg // 2
  w = get_window(window, nperseg)
  Zr, Zi = stft(x, win=nperseg, hop=nperseg - noverlap, window=window)   # [n_freq, n_frames], FFTs on the engine
  P = (Zr.astype(np.float64) ** 2 + Zi.astype(np.float64) ** 2).mean(axis=1)
  if scaling == "density":
    P /= fs * float(np.sum(w.astype(np.float64) ** 2))
  elif scaling == "spectrum":
    P /= float(np.sum(w.astype(np.float64))) ** 2
  else:
    raise ValueError(f"welch: scaling={scaling!r} (use 'density' or 'spectrum')")
  P[1:-1 if nperseg % 2 == 0 else None] *= 2.0             # one-sided: double all but DC (and Nyquist if present)
  f = np.arange(P.shape[0], dtype=np.float64) * (fs / nperseg)
  return f, P.astype(np.float32)


def _selftest():
  ss: Any = None  # pre-bound so pyright sees it as bound below (guarded by have_scipy)
  try:
    import scipy.signal as ss
    have_scipy = True
  except Exception:  # noqa: BLE001
    have_scipy = False

  rng = np.random.default_rng(20260530)
  print("aneforge.dsp - DSP toolkit on the ANE (conv + matmul-FFT)\n")
  rows: list[tuple[str, float, str, str]] = []   # (name, relerr, fit, note)

  def record(name, err, fit, note=""):
    rows.append((name, err, fit, note))
    print(f"  {name:34s} relerr {err:.3e}   [{fit}]  {note}")

  # ---- FIR (short, native conv) vs np.convolve / scipy.lfilter -------------- #
  L, K = 512, 9
  x = rng.standard_normal(L).astype(np.float32)
  h = ss.firwin(K, 0.3).astype(np.float32) if have_scipy else (rng.standard_normal(K).astype(np.float32) * 0.3)
  y_same = fir_filter(x, h, "same")
  record("fir_filter(K=9,same)", _relerr(y_same, np.convolve(x, h, "same")),
         "GOOD", "vs np.convolve same")
  y_full = fir_filter(x, h, "full")
  record("fir_filter(K=9,full)", _relerr(y_full, np.convolve(x, h)),
         "GOOD", "vs np.convolve")
  if have_scipy:
    y_lf = fir_filter(x, h, "lfilter")
    record("fir_filter(K=9,lfilter)", _relerr(y_lf, ss.lfilter(h, [1.0], x)),
           "GOOD", "vs scipy.lfilter")

  # ---- FIR (long, auto FFT fallback K>15) vs np.convolve -------------------- #
  Klong = 64
  hlong = ss.firwin(Klong, 0.25).astype(np.float32) if have_scipy else rng.standard_normal(Klong).astype(np.float32) * 0.1
  y_long = fir_filter(x, hlong, "full")
  record("fir_filter(K=64,full,FFT)", _relerr(y_long, np.convolve(x, hlong)),
         "GOOD", "long taps -> FFT fallback")

  # ---- fft_convolve vs np.convolve ----------------------------------------- #
  a = rng.standard_normal(200).astype(np.float32)
  bb = rng.standard_normal(40).astype(np.float32)
  record("fft_convolve(200,40)", _relerr(fft_convolve(a, bb), np.convolve(a, bb)),
         "GOOD", "vs np.convolve")
  # overlap-add path (force blocking)
  a2 = rng.standard_normal(2048).astype(np.float32)
  b2 = rng.standard_normal(48).astype(np.float32)
  record("fft_convolve(2048,48,OLA)", _relerr(fft_convolve(a2, b2, block=256), np.convolve(a2, b2)),
         "GOOD", "overlap-add blocks")

  # ---- freq_filter vs a reference brick-wall filtered signal ---------------- #
  N = 1024
  fs = 1000.0
  t = np.arange(N) / fs
  sig = (np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 300 * t)).astype(np.float32)

  def ref_brick(x, kind, cutoff, fs):
    Nn = _next_fft_size(len(x))
    X = np.fft.fft(np.pad(x, (0, Nn - len(x))).astype(np.float64))
    fr = np.abs(np.fft.fftfreq(Nn, d=1.0 / fs))
    if kind == "lowpass": m = fr <= cutoff
    elif kind == "highpass": m = fr >= cutoff
    elif kind == "bandpass": m = (fr >= cutoff[0]) & (fr <= cutoff[1])
    else: m = ~((fr >= cutoff[0]) & (fr <= cutoff[1]))
    return np.fft.ifft(X * m).real[:len(x)]

  record("freq_filter(lowpass 100Hz)",
         _relerr(freq_filter(sig, "lowpass", 100.0, fs), ref_brick(sig, "lowpass", 100.0, fs)),
         "GOOD", "keeps 50Hz, drops 300Hz")
  record("freq_filter(highpass 150Hz)",
         _relerr(freq_filter(sig, "highpass", 150.0, fs), ref_brick(sig, "highpass", 150.0, fs)),
         "GOOD")
  record("freq_filter(bandpass 40-60)",
         _relerr(freq_filter(sig, "bandpass", (40.0, 60.0), fs), ref_brick(sig, "bandpass", (40.0, 60.0), fs)),
         "GOOD")

  # ---- stft / spectrogram vs scipy.signal.stft (magnitude) ------------------ #
  if have_scipy:
    sx = rng.standard_normal(2048).astype(np.float32)
    win_len, hop = 256, 64
    Zr, Zi = stft(sx, win=win_len, hop=hop, window="hann")
    mag_ane = np.sqrt(Zr ** 2 + Zi ** 2)
    w = get_window("hann", win_len)
    # scipy stft scales by 1/sum(win); we compute raw windowed-FFT magnitude, so
    # compare against scipy's raw (scaling='spectrum' off): multiply scipy by sum(win).
    f, tt, Zs = ss.stft(sx, nperseg=win_len, noverlap=win_len - hop, window=w,  # type: ignore[call-arg]  # stubs type window as str but ndarray is valid; boundary=None is valid at runtime
                        boundary=None, padded=False, return_onesided=True)
    mag_ref = np.abs(Zs) * w.sum()
    m = min(mag_ane.shape[1], mag_ref.shape[1])
    record("stft magnitude (win=256)",
           _relerr(mag_ane[:, :m], mag_ref[:, :m]), "GOOD", "vs scipy.signal.stft |Z|")
    spec = spectrogram(sx, win=win_len, hop=hop, window="hann", mode="power")
    record("spectrogram (power)",
           _relerr(spec[:, :m], (mag_ref[:, :m]) ** 2), "GOOD", "vs |scipy stft|^2")

  # ---- istft: overlap-add inverse. hann at 50% overlap; interior only -------- #
  # Edges are excluded: a periodic hann is zero at n=0, so the COLA envelope vanishes
  # there and the first/last hop is a single ill-conditioned window.
  sx_i = rng.standard_normal(2048).astype(np.float32)
  win_i, hop_i = 256, 128
  y_rt = istft(stft(sx_i, win=win_i, hop=hop_i, window="hann"), win=win_i, hop=hop_i, window="hann")
  record("istft roundtrip (hann 50%)", _relerr(y_rt[hop_i:-hop_i], sx_i[hop_i:-hop_i]),
         "GOOD", "interior; divide by accumulated window^2")
  if have_scipy:
    import warnings
    w_i = get_window("hann", win_i)
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)       # scipy warns: hann endpoints fail NOLA
      _, _, Zs_i = ss.stft(sx_i, nperseg=win_i, noverlap=win_i - hop_i, window=w_i,  # type: ignore[call-arg]
                           boundary=None, padded=False, return_onesided=True)
      _, y_sci = ss.istft(Zs_i, nperseg=win_i, noverlap=win_i - hop_i, window=w_i,  # type: ignore[call-arg]
                          boundary=False)
    record("istft vs scipy.istft", _relerr(y_rt[hop_i:-hop_i], np.asarray(y_sci)[hop_i:-hop_i]),
           "GOOD", "hann 50%, no boundary pad")

  # ---- correlate / autocorrelate vs np.correlate ---------------------------- #
  ca = rng.standard_normal(128).astype(np.float32)
  cb_short = rng.standard_normal(8).astype(np.float32)
  record("correlate(valid,bridge K=8)",
         _relerr(correlate(ca, cb_short, "valid"), np.correlate(ca, cb_short, "valid")),
         "GOOD", "CrossCorrelation bridge")
  cb = rng.standard_normal(40).astype(np.float32)
  record("correlate(valid,FFT K=40)", _relerr(correlate(ca, cb, "valid"), np.correlate(ca, cb, "valid")),
         "GOOD", "wide template -> FFT fallback")
  ac = rng.standard_normal(256).astype(np.float32)
  max_lag = 32
  ac_ane = autocorrelate(ac, max_lag=max_lag)
  full = np.correlate(ac, ac[:256 - max_lag], "valid")
  record("autocorrelate(max_lag=32)", _relerr(ac_ane, full), "GOOD", "vs np.correlate")

  # ---- signal generators vs scipy.signal ------------------------------------ #
  if have_scipy:
    # 1025 points over 4*pi puts the sawtooth values on dyadic rationals, which are EXACT in
    # float32 and make the table read ~1e-16; an odd grid reports the real float32 figure (~3e-8).
    tt = np.linspace(0.0, 4.0 * np.pi, 1000)
    record("sawtooth(width=1.0)", _relerr(sawtooth(tt), ss.sawtooth(tt)),
           "GOOD", "vs scipy.signal.sawtooth")
    record("sawtooth(width=0.5)", _relerr(sawtooth(tt, 0.5), ss.sawtooth(tt, 0.5)),
           "GOOD", "triangle")
    record("square(duty=0.25)", _relerr(square(tt, 0.25), ss.square(tt, 0.25)),
           "GOOD", "vs scipy.signal.square")
    tc = np.linspace(0.0, 8.0, 2049)
    record("chirp(linear 2->10Hz)", _relerr(chirp(tc, 2.0, 8.0, 10.0), ss.chirp(tc, 2.0, 8.0, 10.0)),
           "GOOD", "vs scipy.signal.chirp")

  # ---- hilbert (analytic signal) vs scipy.signal.hilbert -------------------- #
  if have_scipy:
    hs = rng.standard_normal(256).astype(np.float32)
    hz_re, hz_im = hilbert(hs)
    href = ss.hilbert(hs.astype(np.float64))
    record("hilbert(analytic 256)", _relerr(hz_im, href.imag), "GOOD", "vs scipy.signal.hilbert imag")
    herr = _relerr(hz_re, hs.astype(np.float64))
    record("hilbert(re==x 256)", herr, "GOOD", "real part reproduces the signal")
    # sin -> -cos phase shift (Hilbert = -90 deg)
    Nt = 256
    tt = np.arange(Nt, dtype=np.float32) * (2 * np.pi / Nt)
    _, sz_im = hilbert(np.sin(tt).astype(np.float32))
    record("hilbert(sin->-cos)", _relerr(sz_im, -np.cos(tt.astype(np.float64))), "GOOD", "phase shift -90 deg")

  # ---- FFT resampling: band-limited round trip, then vs scipy.signal.resample #
  rt = 2.0 * np.pi * np.arange(256) / 256
  rs = (np.sin(3 * rt) + 0.5 * np.cos(11 * rt)).astype(np.float32)
  record("resample(256->640->256)", _relerr(resample(resample(rs, 640), 256), rs), "GOOD", "band-limited round trip")
  if have_scipy:
    for m, num in ((256, 384), (256, 101)):
      rx = rng.standard_normal(m).astype(np.float32)
      record(f"resample({m}->{num})", _relerr(resample(rx, num), ss.resample(rx.astype(np.float64), num)),
             "GOOD", "vs scipy.signal.resample")

  # ---- IIR: arch-limited fixed-unroll (truncated impulse response FIR) ------ #
  if have_scipy:
    # a resonant (high-Q) bandpass: long, slowly-decaying impulse response, so
    # truncation length n_taps visibly governs the error = the unroll cost.
    bb_iir, aa_iir = ss.iirpeak(0.2, Q=30.0)
    xi = rng.standard_normal(512).astype(np.float32)
    ref_iir = ss.lfilter(bb_iir, aa_iir, xi)
    for nt in (32, 128, 512):
      y_iir = iir_filter(xi, bb_iir, aa_iir, n_taps=nt)
      err = _relerr(y_iir, ref_iir)
      note = f"truncated IR n_taps={nt} (shorter unroll = more truncation tail)"
      record(f"iir_filter(peakQ30,n_taps={nt})", err, "ARCH-LIMITED", note)

  # ---- detrend vs scipy.signal.detrend ------------------------------------- #
  if have_scipy:
    dx = rng.standard_normal((16, 256)).astype(np.float32) + 0.5 * np.arange(256, dtype=np.float32)
    record("detrend(linear 2D)", _relerr(detrend(dx, type="linear"), ss.detrend(dx, type="linear")),
           "GOOD", "vs scipy.signal.detrend linear")
    record("detrend(constant 2D)", _relerr(detrend(dx, type="constant"), ss.detrend(dx, type="constant")),
           "GOOD", "vs scipy.signal.detrend constant")

  # ---- verdict -------------------------------------------------------------- #
  good = [r for r in rows if r[2] == "GOOD"]
  arch = [r for r in rows if r[2] == "ARCH-LIMITED"]
  worst_good = max((r[1] for r in good), default=0.0)
  print("\n" + "=" * 92)
  print("VERDICT - aneforge.dsp on the ANE")
  print("-" * 92)
  print(f"  GOOD (conv + FFT-based DSP): {len(good)} routines, worst relerr {worst_good:.2e}")
  print("    * fir_filter   - FIR is a convolution; native 1xK conv (K<=15) or FFT fallback.")
  print("    * fft_convolve - linear convolution via the matmul-FFT (single-block / overlap-add).")
  print("    * freq_filter  - FFT -> brick-wall spectral mask -> iFFT (lowpass/highpass/band).")
  print("    * stft/istft/spectrogram - framed FFTs; istft overlap-adds and divides by window^2.")
  print("    * resample     - FFT -> truncate or zero-pad the spectrum -> iFFT.")
  print("    * correlate/autocorrelate - CrossCorrelation bridge (conv without the flip).")
  print("    All feed-forward, every stage a matmul/conv/elementwise map; fp16-clean (~1e-3),")
  print("    flat in length (wide accumulator). FIR + FFT-based DSP FIT THE ANE.")
  print(f"  ARCH-LIMITED: {len(arch)} routine(s)")
  print("    * iir_filter - a recursive/IIR filter is a DATA-DEPENDENT RECURRENCE over samples")
  print("      (y[n] depends on previous y), i.e. the scan/cumsum wall the ANE lacks (no")
  print("      in-graph loop, no scalar feedback). NO streaming IIR exists here. We provide")
  print("      ONLY a FIXED-LENGTH FIR UNROLL: truncate the IIR impulse response to n_taps and")
  print("      run it as an FIR. Exact up to the truncation tail; tap count fixed at build")
  print("      time; does NOT scale to arbitrary streaming IIR. (relerr above shrinks as")
  print("      n_taps grows = the impulse response decays - the actual cost of the unroll.)")

  # gate: good routines must be fp16-clean; IIR is reported, not gated on a fixed tol.
  ok = worst_good < 5e-3
  print(f"\n{'PASS' if ok else 'FAIL'} - FIR/FFT-DSP validate vs scipy/numpy on the ANE "
        f"(worst GOOD relerr {worst_good:.2e}); IIR tagged arch-limited (fixed unroll)")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(_selftest())
