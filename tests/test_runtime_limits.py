"""Compile-failure messages for the two ANE limits (aneforge/_runtime.py): the machine-wide
program-slot limit (a load failure at op_create) and the per-program port limit (a compile
failure). Pure string logic, off-device; bench/program_limits_probe.py measures the limits."""
import aneforge as af
from aneforge import _runtime as rt


def test_op_create_failure_names_the_slot_limit():
  msg = rt.compile_failure_message("m.mil", 0x4, "op_create", 13, n_ports=2, live=115)
  assert "at op_create (e5rt code 13)" in msg and "program slots" in msg and "holds 115" in msg
  assert ".release()" in msg
  assert issubclass(af.ANEResourceError, RuntimeError)   # existing `except RuntimeError` still catches it


def test_compile_failure_names_the_port_limit_only_when_over_it():
  over = rt.compile_failure_message("m.mil", 0x4, "compile", 11, n_ports=rt.MAX_PORTS + 1, live=1)
  assert f"{rt.MAX_PORTS + 1} ports" in over and f"at most {rt.MAX_PORTS}" in over
  under = rt.compile_failure_message("m.mil", 0x4, "compile", 11, n_ports=rt.MAX_PORTS, live=1)
  assert "ports" not in under and "at compile (e5rt code 11)" in under


def test_unknown_stage_points_at_stderr():
  # a dylib built before ane_e5rt_last_failure existed reports no stage
  msg = rt.compile_failure_message("m.mil", 0x4, "", 0, n_ports=3, live=0)
  assert "see stderr" in msg and "slots" not in msg
