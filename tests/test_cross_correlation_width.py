"""cross_correlation with templates wider than one native tile (#360).

The native layer takes a template of width <= 7 on H13 (<= 8 on an M5 Pro). Past that a one-row template
returned wrong values with no error, and taller ones mostly failed to compile. Height has no such limit.
"""
import numpy as np
import pytest

import aneforge as af
import aneforge.dsp as dsp

pytestmark = pytest.mark.requires_ane


@pytest.mark.parametrize("H,W,Th,Tw", [(1, 64, 1, 7), (1, 64, 1, 8), (1, 64, 1, 15), (16, 32, 1, 9), (32, 32, 2, 9),
                                       (16, 16, 8, 8), (9, 9, 8, 8), (64, 1, 12, 1)])
def test_cross_correlation_matches_numpy(H, W, Th, Tw):
  rng = np.random.default_rng(0)
  x = rng.integers(1, 9, (H, W)).astype(np.float16); t = rng.integers(1, 9, (Th, Tw)).astype(np.float16)
  ref = [[(x[i:i + Th, j:j + Tw].astype(np.float64) * t).sum() for j in range(W - Tw + 1)] for i in range(H - Th + 1)]
  y = np.asarray(af.compile(af.cross_correlation(af.input((H, W)), af.input((Th, Tw))))(x, t))
  assert np.array_equal(y, np.asarray(ref, np.float16))       # small integers: exact in fp16


@pytest.mark.parametrize("mode", ["valid", "same", "full"])
def test_correlate_short_template(mode):
  rng = np.random.default_rng(0)
  a = rng.standard_normal(128).astype(np.float32)
  for k in (7, 8, 9, 15):
    b = rng.standard_normal(k).astype(np.float32); ref = np.correlate(a, b, "full" if mode == "same" else mode)
    if mode == "same": ref = ref[k - 1 - (k - 1) // 2:][:a.size]
    assert np.linalg.norm(dsp.correlate(a, b, mode) - ref) / np.linalg.norm(ref) < 5e-3
