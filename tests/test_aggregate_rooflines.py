"""Off-device tests for the numeric-cliff cells in bench/aggregate_rooflines.py. No probes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import aggregate_rooflines as agg   # noqa: E402
from numeric_cliffs import _bisect_cliff   # noqa: E402


@pytest.mark.parametrize("finite_at, cell", [
  (lambda v: True, "exact (no clamp)"),
  (lambda v: False, "fails at <= 3000"),
  (lambda v: v <= 4094, "clamp @ 4092"),   # bisection stops within 2 of the boundary
])
def test_slice_cell_from_bisection(finite_at, cell):
  # the range slice_saturation() probes; a null cliff at its low end is a failure, not "exact"
  assert agg._fmt_cliff({"slice_saturation": _bisect_cliff(finite_at, 3000.0, 60000.0)})[1] == cell


def test_missing_slice_result_is_not_exact():
  assert agg._fmt_cliff({"reduce_exactness": {"last_all_exact": 2048}}) == ("n/a", "n/a", "<= 2048")
