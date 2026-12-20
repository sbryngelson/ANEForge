"""Pytest config for the on-device suites: env vars set before tests fork/import aneforge."""
import os
import sys

import pytest


def _started_as_pytest() -> bool:
  """True for `pytest ...` and `python -m pytest ...`; False for pytest.main() or an IDE runner."""
  spec = getattr(sys.modules.get("__main__"), "__spec__", None)
  return (spec is not None and spec.name == "pytest.__main__") or \
    os.path.basename(sys.argv[0]) in ("pytest", "py.test")


# libobjc reads OBJC_DISABLE_INITIALIZE_FORK_SAFETY once, at process launch: setting it below reaches
# only processes started later, not the --forked children of this one. Without it, a child that
# initializes an Obj-C class the parent never did (Metal/IOSurface during an ANE compile) aborts
# with signal 6 once pytest has made the parent multi-threaded. pytest_configure re-execs once with it set.
_REEXEC = sys.platform == "darwin" and "OBJC_DISABLE_INITIALIZE_FORK_SAFETY" not in os.environ \
  and _started_as_pytest()

# Must be set before any fork/dylib load (Obj-C fork-safety; dup OpenMP).
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Single OpenMP thread: --forked os.fork() can't copy worker-thread pools.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
  os.environ.setdefault(_thread_var, "1")

# The sibling helper modules (_helpers, _corpus) are imported bare by the suites; make
# sure this directory is importable from conftest too (needed by the hook below).
sys.path.insert(0, os.path.dirname(__file__))


def pytest_configure(config):
  if _REEXEC:
    capman = config.pluginmanager.getplugin("capturemanager")
    if capman is not None: capman.stop_global_capturing()   # give the new process the real stdout/stderr
    sys.stdout.flush(); sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
  config.addinivalue_line(
    "markers", "requires_ane: needs real ANE hardware; auto-skipped when the e5rt dylib is unavailable")


def pytest_collection_modifyitems(items):
  """Auto-skip requires_ane tests when there is no ANE, so a plain off-device `pytest` run
  skips them instead of erroring. CI additionally deselects them with -m "not requires_ane";
  this covers a bare run (no -m) on a machine without the engine. Probe runs once, in the
  main process before --forked forks the per-test subprocesses."""
  from _helpers import ane_available
  if ane_available():
    return
  skip = pytest.mark.skip(reason="ANE/e5rt dylib unavailable")
  for item in items:
    if "requires_ane" in item.keywords:
      item.add_marker(skip)


def pytest_collection_finish(session):
  """Fail fast if collection loaded MLX into the main process. --forked runs each test in a
  fork of this process, and with mlx.core already imported the forked children segfault on
  macOS (signal 11 in unrelated tests; seen with the rail test in #294). CI has no MLX, so
  only a local Mac with it installed would hit this. Import MLX inside the test instead."""
  if session.config.getoption("forked", default=False) and "mlx.core" in sys.modules:
    raise pytest.UsageError(
      "a test module imported mlx.core at import time; with --forked that makes later tests "
      "segfault. Import mlx (or a bench module that imports it, e.g. device_compare) inside "
      "the test function instead.")
