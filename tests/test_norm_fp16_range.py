"""rms_norm / l2_norm on slices whose L2 norm is above 256.

reduce_l2_norm squares in fp16, so ||x|| > 256 (||x||^2 > 65504) overflowed to inf and the slice divided to
zeros, silently. At D=1024 that is an rms of only 8, which LLM residual streams pass: Qwen3-0.6B's first token
carries a ~6500 activation, and its prefill returned all zeros on an M1 Pro.
"""
import numpy as np
import pytest

import aneforge as af

pytestmark = pytest.mark.requires_ane

D = 1024
PEAKS = [1, 250, 300, 1000, 6544, 30000]   # ||x|| from ~31 to ~30000; 256 is the old limit


def _rows():
  x = np.random.default_rng(0).standard_normal((len(PEAKS) + 2, D)).astype(np.float32)
  for i, p in enumerate(PEAKS): x[i, 7] = p
  x[-2] *= 1e-4   # below the eps floor
  x[-1] = 0.0
  return x.astype(np.float16)


def _rel_err(y, ref):
  y, ref = np.asarray(y).astype(np.float64), ref.astype(np.float64)
  return np.linalg.norm(y - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-12)


def test_rms_norm_large_and_tiny_rows():
  x = _rows(); X = x.astype(np.float64); eps = 1e-6
  g = np.random.default_rng(1).uniform(0.5, 1.5, D).astype(np.float32)
  ref = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), (D * eps) ** 0.5) * np.sqrt(D) * g
  y = af.compile(af.input(x.shape).rms_norm(g, eps))(x)
  assert (_rel_err(y, ref) < 5e-3).all()


@pytest.mark.parametrize("axis", [-1, 0])
def test_l2_norm_large_slices(axis):
  x = _rows()[:len(PEAKS)]; x = x if axis == -1 else x.T
  X = x.astype(np.float64)
  ref = X / np.linalg.norm(X, axis=axis, keepdims=True)
  y = af.compile(af.input(x.shape).l2_norm(axis))(x)
  y, ref = (np.asarray(y), ref) if axis == -1 else (np.asarray(y).T, ref.T)
  assert (_rel_err(y, ref) < 5e-3).all()


def test_l2_norm_zero_row_is_finite():
  x = _rows()
  assert np.isfinite(np.asarray(af.compile(af.input(x.shape).l2_norm(-1, eps=1e-6))(x))).all()
