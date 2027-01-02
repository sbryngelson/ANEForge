"""Device runtime: a ctypes wrapper over libane_e5rt_dispatch.dylib exposing compile / eval (bind fp16 in, run, read fp16 out) / release."""
from __future__ import annotations

import ctypes
import itertools
import os
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np

# Device-mask bits. aneforge always targets the ANE; the others exist for parity.
BNNS_MASK = 0x1     # CPU
GPU_MASK = 0x2      # GPU (MPSGraph)
ANE_MASK = 0x4      # Apple Neural Engine


_DYLIB = "libane_e5rt_dispatch.dylib"


def _find_dylib() -> Path:
  """Locate libane_e5rt_dispatch.dylib, building on first use if needed. Order: ANEFORGE_DYLIB, packaged `_lib/`, legacy `ane_build/lib/`, build cache, else compile-and-cache. ANEFORGE_NO_AUTOBUILD=1 requires an explicit build."""
  override = os.environ.get("ANEFORGE_DYLIB")
  if override and Path(override).expanduser().exists(): return Path(override).expanduser()
  from .build import _cache_dir, build_dylib
  here = Path(__file__).resolve()
  bundled = here.parent / "_lib" / _DYLIB
  # An older shim can export the same symbols but lack execute error reporting.
  sources = (bundled.with_name("ane_e5rt_dispatch.mm"), bundled.with_name("e5rt_api.h"))
  newest = max((p.stat().st_mtime_ns for p in sources if p.exists()), default=0)
  legacy = (parent / "ane_build" / "lib" / _DYLIB for parent in here.parents)
  stale = False
  for candidate in (bundled, *legacy, _cache_dir() / _DYLIB):
    if not candidate.exists(): continue
    if candidate.stat().st_mtime_ns >= newest: return candidate
    stale = True
  if os.environ.get("ANEFORGE_NO_AUTOBUILD"):
    raise FileNotFoundError(
      f"{_DYLIB} {'is stale' if stale else 'not built'}. Build it with:\n"
      "  python -m aneforge.build      # or: sh aneforge/_lib/build.sh"
    )
  return build_dylib()


class _Dylib:
  """Lazy ctypes proxy: the dylib is loaded and ABI-bound on first attribute access, so `import aneforge` works without it (only compile/dispatch needs the dylib)."""

  def __init__(self) -> None:
    self._lib = None

  def _ensure(self):
    if self._lib is not None: return self._lib
    lib = ctypes.CDLL(str(_find_dylib()))
    try:
      self._bind(lib)
    except AttributeError as e:
      raise RuntimeError(
        f"{_DYLIB} is stale (missing symbol: {e}). Rebuild it with:\n"
        "  python -m aneforge.build      # or: sh aneforge/_lib/build.sh"
      ) from e
    self._lib = lib
    return lib

  @staticmethod
  def _bind(lib) -> None:
    lib.ane_e5rt_program_compile.restype = ctypes.c_void_p
    lib.ane_e5rt_program_compile.argtypes = [
      ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64,
      ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
      ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
    ]
    lib.ane_e5rt_program_set_input_fp16.restype = ctypes.c_int
    lib.ane_e5rt_program_set_input_fp16.argtypes = [
      ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
    lib.ane_e5rt_program_get_output_fp16.restype = ctypes.c_int
    lib.ane_e5rt_program_get_output_fp16.argtypes = [
      ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
    lib.ane_e5rt_program_execute.restype = ctypes.c_int
    lib.ane_e5rt_program_execute.argtypes = [ctypes.c_void_p]
    # zero-copy: hand back the persistent CPU+ANE-visible buffer for a port
    for _fn in ("ane_e5rt_program_input_buffer", "ane_e5rt_program_output_buffer"):
      getattr(lib, _fn).restype = ctypes.c_int
      getattr(lib, _fn).argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
    lib.ane_e5rt_program_release.restype = None
    lib.ane_e5rt_program_release.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "ane_e5rt_last_failure"):   # absent from a dylib built before it was added
      lib.ane_e5rt_last_failure.restype = ctypes.c_char_p
      lib.ane_e5rt_last_failure.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    # resident state: rebind an input port to read another port's output buffer
    # (aliasing own output->input keeps a tensor on-device across executes)
    lib.ane_e5rt_program_share_buffer.restype = ctypes.c_int
    lib.ane_e5rt_program_share_buffer.argtypes = [
      ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    # compile-only cross-target check: compile a MIL for another ANE family from this host
    lib.ane_e5rt_compile_check.restype = ctypes.c_int
    lib.ane_e5rt_compile_check.argtypes = [
      ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p]

  def __getattr__(self, name):
    return getattr(self._ensure(), name)


_lib = _Dylib()


# Two ANE limits, measured on an M5 Pro under macOS 27.2.1 (bench/program_limits_probe.py):
# a program may have at most 255 ports (inputs + outputs) - one more fails in the compiler;
# and the machine can hold roughly 115-127 loaded programs at once, shared by every process - the
# next one fails when it is loaded (op_create), after compiling cleanly. The count varies with the
# macOS version, so nothing below depends on it: the pool reacts to the failure.
MAX_PORTS = 255
_LIVE = [0]   # programs this process has loaded (compiled, not released or evicted)

# The program pool: when a load fails for want of a slot, unload the least recently used idle
# programs and retry once. An evicted program reloads from its build directory on its next use.
# The OS also displaces programs by itself: at the limit, a load sometimes succeeds by taking the
# least recently used program's slot. That program then fails to execute (code 11) until a slot is
# free, without running or losing its buffers, so the same evict-and-retry covers it.
_EVICT_BATCH = 4                                          # slots to free per failure (one may already be displaced)
_DISPLACED = ("execute", 11)                              # _last_failure() of a program the OS displaced
_pool_lock = threading.RLock()                            # re-entrant: GC can run Program.__del__ while it is held
_programs: "weakref.WeakSet[Program]" = weakref.WeakSet() # weak: dropping a model still frees its slot
_clock = itertools.count()                                # use order, for least-recently-used
_evictions = [0]


def _stamp(mil_path: str) -> tuple | None:
  """Identity of a program's files on disk (MIL + weights), or None if the MIL is gone."""
  out = []
  for p in (Path(mil_path), Path(mil_path).with_name("weights.bin")):
    try: st = p.stat()
    except OSError: out.append(None)
    else: out.append((st.st_ino, st.st_size, st.st_mtime_ns))
  return tuple(out) if out[0] else None


def _evict_idle(n: int) -> int:
  """Unload least recently used idle programs until about `n` slots are free; returns how many were freed.
  Programs with the same MIL share a slot, so they go together, and only if all of them are idle."""
  if os.environ.get("ANEFORGE_PROGRAM_POOL", "1") == "0": return 0
  freed = 0
  with _pool_lock:
    groups: dict[str, list[Program]] = {}
    for p in list(_programs):
      if p._handle: groups.setdefault(p._mil_path or f"?{id(p)}", []).append(p)
    for group in sorted(groups.values(), key=lambda g: max(p._last_used for p in g)):
      if freed >= n: break
      if not all(p._evictable() for p in group): continue
      for p in group: p._evict()
      freed += 1
  return freed


def live_programs() -> dict[str, int]:
  """This process's ANE programs: `loaded` (holding a slot), `pinned` (loaded, never evicted), `evicted`
  (unloaded, reload on next use) and `evictions` (total so far; climbing steadily means thrashing)."""
  with _pool_lock:
    ps = list(_programs)
    return {"loaded": _LIVE[0], "pinned": sum(1 for p in ps if p._handle and p._pinned),
            "evicted": sum(1 for p in ps if p._evicted), "evictions": _evictions[0]}


class ANEResourceError(RuntimeError):
  """The ANE refused to load a compiled program, which is what running out of its
  machine-wide program slots looks like, and unloading this process's idle programs did not
  help. Releasing programs (`.release()`) frees slots."""


def _last_failure() -> tuple[str, int]:
  """(stage, e5rt code) of this thread's last failed compile or execute, from the dylib; ("", 0) if it predates it."""
  fn = getattr(_lib, "ane_e5rt_last_failure", None)
  if fn is None: return "", 0
  code = ctypes.c_int64(0)
  stage = fn(ctypes.byref(code))
  return (stage.decode() if stage else ""), int(code.value)


def compile_failure_message(mil_path, device_mask: int, stage: str, code: int, n_ports: int, live: int) -> str:
  """The error for a failed compile: where it failed, and what that usually means."""
  where = f"at {stage} (e5rt code {code})" if stage else "(see stderr for the Espresso error)"
  msg = f"ane_e5rt_program_compile failed {where} (mil={mil_path}, mask=0x{device_mask:x})."
  if stage == "op_create":
    msg += (f" The program compiled but the ANE would not load it. That is what happens when its"
            f" machine-wide program slots are used up (roughly 115-127 under macOS 27.2.1; other"
            f" processes' programs count). This process holds {live}. Release programs you no longer"
            f" need with .release(), or close other processes using the ANE.")
  elif stage == "compile" and n_ports > MAX_PORTS:
    msg += (f" The program has {n_ports} ports (inputs + outputs); the ANE compiler accepts at most"
            f" {MAX_PORTS} on macOS 27.2.1. Split the graph into smaller programs.")
  return msg


def compile_check(mil_path, cache_dir, custom_ane_options=None, device_mask=ANE_MASK) -> int:
  """Compile `mil_path` for `custom_ane_options` (e.g. `'TargetArchitecture=h13'`) without creating the device op. rc 0 = a library was produced."""
  opt = custom_ane_options.encode() if custom_ane_options else None
  return _lib.ane_e5rt_compile_check(
    str(mil_path).encode(), str(cache_dir).encode(), device_mask, opt)


def _numel(shape: tuple[int, ...]) -> int:
  n = 1
  for d in shape: n *= int(d)
  return n


def _fp16_bytes(shape: tuple[int, ...]) -> int:
  return _numel(shape) * 2


# bytes-per-element of supported input dtypes (compute is fp16; uint8 dequant is in-graph)
_DT_BYTES = {"fp16": 2, "uint8": 1}


def _port_bytes(shape: tuple[int, ...], dtype: str) -> int:
  """Byte size of an input port; uint8 rounds up to even (set_input copies in 2-byte units)."""
  n = _numel(shape) * _DT_BYTES[dtype]
  return n + (n % 2)


def _u16(arr: np.ndarray) -> np.ndarray:
  """Reinterpret a contiguous fp16 array as uint16 for ctypes."""
  if arr.dtype != np.float16: arr = arr.astype(np.float16, copy=False)
  return np.ascontiguousarray(arr).view(np.uint16)


def _ptr(view: np.ndarray):
  return view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


class Program:
  """A compiled, dispatch-ready ANE program. Output buffers are reused across `eval` calls (copy to retain results)."""

  def __init__(self, handle: int, inputs: dict, outputs: dict, device_mask: int,
               input_dtypes: dict | None = None, mil_path: str | None = None,
               cache_dir: str | None = None, stamp: tuple | None = None) -> None:
    self._handle = handle
    self._inputs = dict(inputs)
    self._outputs = dict(outputs)
    self._device_mask = device_mask
    # per-port input dtype ("fp16" default, "uint8" for image inputs): only the feed differs
    self._input_dtypes = dict(input_dtypes or {})
    self._out_buffers = {name: np.zeros(shape, np.float16) for name, shape in outputs.items()}
    # pool state: where to reload from, and whether it is safe to unload
    self._mil_path, self._cache_dir, self._stamp = mil_path, cache_dir, stamp
    self._pinned = False             # its ANE buffers are in use between calls: never evict
    self._evicted = False
    self._busy = 0                   # evals in progress
    self._fed: set[str] = set()      # input ports holding caller data
    self._saved_inputs: dict[str, np.ndarray] = {}  # raw port contents while evicted
    self._reload_lock = threading.Lock()
    with _pool_lock:
      self._last_used = next(_clock)
      _LIVE[0] += 1
      _programs.add(self)

  def _evictable(self) -> bool:
    return not self._pinned and not self._busy and self._stamp is not None \
      and self._mil_path is not None and _stamp(self._mil_path) == self._stamp

  def _evict(self) -> None:
    """Unload, keeping what `_reload` needs (pool lock held)."""
    # A later input_view may edit just part of a port. Save the actual wire bytes,
    # including the padding on odd-sized uint8 inputs, only when unloading.
    self._saved_inputs = {name: self._input_words(name).copy() for name in self._fed}
    _lib.ane_e5rt_program_release(self._handle)
    self._handle, self._evicted = 0, True
    _LIVE[0] -= 1
    _evictions[0] += 1

  def _reload(self) -> None:
    with self._reload_lock:
      if not self._evicted: return
      assert self._mil_path is not None and self._cache_dir is not None   # _evictable() checked
      if _stamp(self._mil_path) != self._stamp:
        raise RuntimeError(f"this program was unloaded to free an ANE slot and cannot be reloaded: {self._mil_path}"
                           " was changed or deleted since. Compile the graph again.")
      handle = _load(self._mil_path, self._cache_dir, self._inputs, self._outputs, self._device_mask,
                     self._input_dtypes)
      try:
        for name, words in self._saved_inputs.items(): self._write_input(handle, name, words)
      except BaseException:
        _lib.ane_e5rt_program_release(handle)
        raise
      self._saved_inputs.clear()
      with _pool_lock:
        self._handle, self._evicted = handle, False
        _LIVE[0] += 1

  def _pin(self) -> None:
    """Keep this program loaded from now on: the caller is using its buffers across calls."""
    if self._pinned and not self._evicted: return
    with _pool_lock: self._pinned = True
    if not self._evicted: return
    self._reload()
    for name, buf in self._out_buffers.items():           # the last eval's outputs are still readable
      self._buffer_view(name, self._outputs[name], _lib.ane_e5rt_program_output_buffer)[...] = buf

  def _run(self) -> None:
    rc = _lib.ane_e5rt_program_execute(self._handle)
    if rc == 0: return
    displaced = bool(self._handle) and _last_failure() == _DISPLACED
    if displaced and _evict_idle(_EVICT_BATCH):
      rc = _lib.ane_e5rt_program_execute(self._handle)
      if rc == 0: return
    hint = " The ANE may be out of program slots: release programs you no longer need." if displaced else ""
    raise RuntimeError(f"execute failed rc={rc}.{hint}")

  def _input_words(self, name: str) -> np.ndarray:
    size = _port_bytes(self._inputs[name], self._input_dtypes.get(name, "fp16"))
    return self._buffer_view(name, (size // 2,), _lib.ane_e5rt_program_input_buffer).view(np.uint16)

  @staticmethod
  def _write_input(handle: int, name: str, view: np.ndarray) -> None:
    rc = _lib.ane_e5rt_program_set_input_fp16(handle, name.encode(), _ptr(view), view.size)
    if rc != 0: raise RuntimeError(f"set_input({name}) failed rc={rc}")

  def _feed(self, name: str, arr: np.ndarray) -> None:
    """Copy `arr` into input port `name` (fp16 view, or raw bytes via uint16 view for uint8 ports)."""
    if self._input_dtypes.get(name, "fp16") == "uint8":
      b = np.ascontiguousarray(np.asarray(arr, dtype=np.uint8)).reshape(-1)
      if b.size % 2:                                   # pad odd byte count for the uint16 view
        b = np.concatenate([b, np.zeros(1, np.uint8)])
      view = b.view(np.uint16)
    else:
      view = _u16(arr)
    self._write_input(self._handle, name, view)
    self._fed.add(name)

  def eval(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    with _pool_lock:
      self._busy += 1
      self._last_used = next(_clock)
    try:
      if self._evicted: self._reload()
      return self._eval(inputs)
    finally:
      with _pool_lock: self._busy -= 1

  def _eval(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    for name, arr in inputs.items():
      if name not in self._inputs: raise KeyError(f"unknown input port: {name!r}")
      if tuple(arr.shape) != self._inputs[name]:
        raise ValueError(f"input {name!r}: expected {self._inputs[name]}, got {tuple(arr.shape)}")
      self._feed(name, arr)
    self._run()
    for name, buf in self._out_buffers.items():
      view = buf.view(np.uint16)
      rc = _lib.ane_e5rt_program_get_output_fp16(self._handle, name.encode(), _ptr(view), view.size)
      if rc != 0: raise RuntimeError(f"get_output({name}) failed rc={rc}")
    return self._out_buffers

  # ---- resident-state primitives (granular set / execute / read + alias) ----
  # seed state ports once, alias each state output onto its input, then per step feed
  # only the data ports and execute - no state copy. Any of these pins the program.

  def share_buffer(self, src_op_idx: int, src_out_port: str,
                   dst_op_idx: int, dst_in_port: str) -> None:
    """Rebind `dst`'s input port to read `src`'s output buffer (aliasing own output->input keeps state resident across `execute`)."""
    self._pin()
    rc = _lib.ane_e5rt_program_share_buffer(
      self._handle, ctypes.c_size_t(src_op_idx), src_out_port.encode(),
      ctypes.c_size_t(dst_op_idx), dst_in_port.encode())
    if rc != 0:
      raise RuntimeError(
        f"share_buffer(op{src_op_idx}.{src_out_port}->op{dst_op_idx}.{dst_in_port}) "
        f"failed rc={rc}")

  def set_input(self, name: str, arr: np.ndarray) -> None:
    """Write one input port (feed a data port / seed resident state)."""
    if name not in self._inputs: raise KeyError(f"unknown input port: {name!r}")
    if tuple(arr.shape) != self._inputs[name]:
      raise ValueError(f"input {name!r}: expected {self._inputs[name]}, got {tuple(arr.shape)}")
    self._pin()
    self._feed(name, arr)

  def execute(self) -> None:
    """Run the program once (no input binding, no output read)."""
    self._pin()
    self._run()

  def read_output(self, name: str) -> np.ndarray:
    """Read one output port into a fresh fp16 array (a checkpoint read)."""
    if name not in self._outputs: raise KeyError(f"unknown output port: {name!r}")
    self._pin()
    buf = self._out_buffers[name]
    view = buf.view(np.uint16)
    rc = _lib.ane_e5rt_program_get_output_fp16(self._handle, name.encode(), _ptr(view), view.size)
    if rc != 0: raise RuntimeError(f"get_output({name}) failed rc={rc}")
    return buf.copy()

  # ---- zero-copy buffer views (skip the per-call host<->device memcpy) ----
  def _buffer_view(self, name: str, shape: tuple[int, ...], getter) -> np.ndarray:
    ptr, nbytes = ctypes.c_void_p(), ctypes.c_size_t()
    rc = getter(self._handle, name.encode(), ctypes.byref(ptr), ctypes.byref(nbytes))
    if rc != 0 or not ptr.value: raise RuntimeError(f"no zero-copy buffer for port {name!r} (rc={rc})")
    n = _numel(shape)
    if nbytes.value < n * 2: raise RuntimeError(f"port {name!r} buffer too small ({nbytes.value} < {n*2})")
    raw = np.ctypeslib.as_array((ctypes.c_uint16 * n).from_address(ptr.value))
    return raw.view(np.float16).reshape(shape)            # writable view onto ANE memory

  def input_view(self, name: str) -> np.ndarray:
    """Writable fp16 view onto the persistent ANE-visible INPUT buffer; write in place then `execute()` (skips the host->device copy). Valid only while the Program is alive."""
    if name not in self._inputs: raise KeyError(f"unknown input port: {name!r}")
    self._pin()
    return self._buffer_view(name, self._inputs[name], _lib.ane_e5rt_program_input_buffer)

  def output_view(self, name: str) -> np.ndarray:
    """fp16 view onto the persistent ANE-visible OUTPUT buffer (valid after `execute()`); `.copy()` to retain across the next `execute()`."""
    if name not in self._outputs: raise KeyError(f"unknown output port: {name!r}")
    self._pin()
    return self._buffer_view(name, self._outputs[name], _lib.ane_e5rt_program_output_buffer)

  def release(self) -> None:
    with _pool_lock:
      self._evicted = False                               # released for good: no reload
      self._saved_inputs.clear()
      if self._handle:
        _lib.ane_e5rt_program_release(self._handle)
        self._handle = 0
        _LIVE[0] -= 1

  def __enter__(self) -> "Program":
    return self

  def __exit__(self, *args: Any) -> None:
    self.release()

  def __del__(self) -> None:
    try:
      self.release()
    except Exception:
      pass


def _load(mil_path: str, cache_dir: str, inputs: dict, outputs: dict, device_mask: int, input_dtypes: dict) -> int:
  """Compile and load a MIL program, returning its handle. If the ANE is out of slots, evict idle programs and retry once."""
  in_names, out_names = list(inputs), list(outputs)
  in_n = (ctypes.c_char_p * len(in_names))(*[n.encode() for n in in_names])
  in_s = (ctypes.c_size_t * len(in_names))(
    *[_port_bytes(inputs[n], input_dtypes.get(n, "fp16")) for n in in_names])
  out_n = (ctypes.c_char_p * len(out_names))(*[n.encode() for n in out_names])
  out_s = (ctypes.c_size_t * len(out_names))(*[_fp16_bytes(outputs[n]) for n in out_names])
  # pace consecutive compile failures (backstop for the autotuner's variant burst)
  from . import _circuit
  _circuit.guard_before_compile()
  stage, code = "", 0
  for retry in (False, True):
    handle = _lib.ane_e5rt_program_compile(
      mil_path.encode(), cache_dir.encode(), ctypes.c_uint64(device_mask),
      in_n, in_s, ctypes.c_size_t(len(in_names)),
      out_n, out_s, ctypes.c_size_t(len(out_names)))
    if handle: break
    stage, code = _last_failure()
    if retry or stage != "op_create" or not _evict_idle(_EVICT_BATCH): break
  _circuit.note_compile_result(bool(handle))              # only the final outcome: a retry is not paced
  if not handle:
    exc = ANEResourceError if stage == "op_create" else RuntimeError
    raise exc(compile_failure_message(mil_path, device_mask, stage, code,
                                      len(in_names) + len(out_names), _LIVE[0]))
  return handle


class E5RT:
  """Compiles a MIL program into a ready-to-run :class:`Program` (stateless)."""

  @staticmethod
  def compile(mil_path, *, cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "aneforge", "e5rt"),
              inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]],
              device_mask: int = ANE_MASK, input_dtypes: dict | None = None) -> Program:
    # Reload may happen after the caller changes working directory.
    mil_path, cache_dir = os.path.abspath(mil_path), os.path.abspath(cache_dir)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    if not os.path.exists(mil_path): raise FileNotFoundError(mil_path)
    input_dtypes = dict(input_dtypes or {})
    stamp = _stamp(mil_path)                              # before compiling: a later rewrite must not match
    handle = _load(mil_path, cache_dir, inputs, outputs, device_mask, input_dtypes)
    return Program(handle, inputs, outputs, device_mask, input_dtypes, mil_path, cache_dir, stamp)
