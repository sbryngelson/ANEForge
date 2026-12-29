"""concat with two or more constant inputs (#359).

At batch > 1 the ANE wrote only the first constant of a concat. The others came back as zeros, as the
first constant, or, once a program had run before, as data left over from the previous call. conv2d(pad>0)
builds its zero border this way, so its forward and gradients were wrong from the second call on.
"""
import numpy as np
import pytest

import aneforge as af
from aneforge import graph

pytestmark = pytest.mark.requires_ane

X, SH = "x", (4, 3, 8, 8)


@pytest.mark.parametrize("axis", [1, 2, 3])
@pytest.mark.parametrize("parts", [(2, X, 2), (2, X, 3), (2, 3, X), (X, 2, 3), (2, X, 3, X, 4)])
def test_concat_writes_every_constant(axis, parts):
  s = tuple(1 if i == axis else d for i, d in enumerate(SH))
  x = af.input(SH)
  net = af.compile(graph.concat([x if p == X else graph._const(np.full(s, p, np.float16)) for p in parts], axis=axis))
  rng = np.random.default_rng(0)
  for _ in range(3):                                          # stale data shows only after the first call
    v = rng.integers(1, 9, SH).astype(np.float16)
    ref = np.concatenate([v if p == X else np.full(s, p, np.float16) for p in parts], axis=axis)
    assert np.array_equal(np.asarray(net(v)), ref)


def test_concat_derived_constants():
  """Constants reached through other ops count too: the compiler folds them before it lowers the concat."""
  c, x = graph._const(np.full((4, 1, 8, 8), 2, np.float16)), af.input(SH)
  net = af.compile(graph.concat([c * 2.0, x, c.reshape(4, 1, 8, 8) + 1.0], axis=1))
  for i in range(3):
    v = np.full(SH, i + 7, np.float16)
    assert np.array_equal(np.asarray(net(v)), np.pad(v, [(0, 0), (1, 1), (0, 0), (0, 0)], constant_values=[(0, 0), (4, 3), (0, 0), (0, 0)]))


@pytest.mark.parametrize("axis", [0, 1, 2, 3])
def test_stack_writes_every_constant(axis):
  s = SH[:3]; c = lambda v: graph._const(np.full(s, v, np.float16))
  net = af.compile(graph.stack([c(2), af.input(s), c(3)], axis=axis))
  for i in range(3):
    v = np.full(s, i + 7, np.float16)
    assert np.array_equal(np.asarray(net(v)), np.stack([np.full(s, 2.0), v, np.full(s, 3.0)], axis))


def test_conv2d_pad_repeated_calls():
  """conv2d(pad=1) stays right when one compiled program is called again with new inputs."""
  rng = np.random.default_rng(1)
  w = (rng.standard_normal((5, 3, 3, 3)) * 0.1).astype(np.float32)
  net = af.compile(af.conv2d(af.input(SH), af.conv_param(w), pad=1))
  for _ in range(3):
    v = rng.standard_normal(SH).astype(np.float32); p = np.pad(v, [(0, 0), (0, 0), (1, 1), (1, 1)])
    ref = sum(np.einsum("ncij,oc->noij", p[:, :, a:a + 8, b:b + 8], w[:, :, a, b]) for a in range(3) for b in range(3))
    y = np.asarray(net(*[s.attrs.get("value", v).astype(np.float16) for s in net._input_tensors])).astype(np.float64)
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 5e-3
