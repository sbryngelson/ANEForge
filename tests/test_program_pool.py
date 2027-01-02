"""The program pool (aneforge/_runtime.py): least recently used idle programs are unloaded when
the ANE runs out of slots, and reload on their next use. Off-device against a fake runtime with
a fixed number of slots; the last test runs the real thing."""
import gc
import threading

import numpy as np
import pytest

import aneforge as af
from aneforge import _circuit
from aneforge import _runtime as rt

X = np.ones((1, 4), np.float16)


class FakeLib:
  """`cap` slots (programs with the same MIL share one); each program outputs 2 * x + y."""
  def __init__(self, cap):
    self.cap, self.progs, self.next, self.compiles, self.stage = cap, {}, 1, 0, b"op_create"
    self.on_execute, self.exec_code, self.failure = lambda: None, 0, (b"", 0)

  def ane_e5rt_last_failure(self, code):
    code._obj.value = self.failure[1]
    return self.failure[0]

  def ane_e5rt_program_compile(self, mil, *_):
    self.compiles += 1
    self.failure = (self.stage, 13)
    held = {m for m, _ in self.progs.values()}
    if self.stage != b"op_create" or (mil not in held and len(held) >= self.cap): return None
    h, self.next = self.next, self.next + 1
    self.progs[h] = (mil, {n: np.zeros(4, np.float16) for n in (b"x", b"y", b"out")})
    return h

  def ane_e5rt_program_release(self, h): del self.progs[h]

  def ane_e5rt_program_set_input_fp16(self, h, name, ptr, n):
    self.progs[h][1][name].view(np.uint16)[:] = np.ctypeslib.as_array(ptr, (n,))
    return 0

  def ane_e5rt_program_get_output_fp16(self, h, name, ptr, n):
    np.ctypeslib.as_array(ptr, (n,))[:] = self.progs[h][1][name].view(np.uint16)
    return 0

  def ane_e5rt_program_execute(self, h):
    b = self.progs[h][1]
    if self.exec_code and len(self.progs) >= self.cap:     # displaced by the OS: fails until a slot is free
      self.failure = (b"execute", self.exec_code)
      return -1
    self.on_execute()
    b[b"out"][:] = 2 * b[b"x"] + b[b"y"]
    return 0

  def _buffer(self, h, name, ptr, nbytes):
    ptr._obj.value, nbytes._obj.value = self.progs[h][1][name].ctypes.data, 8
    return 0
  ane_e5rt_program_input_buffer = ane_e5rt_program_output_buffer = _buffer

  def ane_e5rt_program_share_buffer(self, *_): return 0


@pytest.fixture
def fake(monkeypatch):
  gc.collect()
  lib = FakeLib(6)
  monkeypatch.setattr(rt, "_lib", lib)
  monkeypatch.setattr(rt, "_programs", type(rt._programs)())
  monkeypatch.setattr(rt, "_LIVE", [0])
  monkeypatch.setattr(rt, "_evictions", [0])
  monkeypatch.setattr(rt, "_EVICT_BATCH", 1)
  monkeypatch.setattr(_circuit, "_sleep", lambda s: pytest.fail("an evict-and-retry must not trip the compile backoff"))
  _circuit.reset()
  yield lib
  _circuit.reset()


@pytest.fixture
def build(tmp_path):
  def _build(i):
    d = tmp_path / str(i); d.mkdir(exist_ok=True)
    if not (d / "model.mil").exists(): (d / "model.mil").write_text(f"program {i}")
    return rt.E5RT.compile(d / "model.mil", cache_dir=str(d / "cache"), inputs={"x": (1, 4), "y": (1, 4)},
                           outputs={"out": (1, 4)})
  return _build


def _eval(p, x=1.0, y=0.0): return float(p.eval({"x": X * x, "y": X * y})["out"][0, 0])


def test_evicts_least_recently_used_and_reloads(fake, build):
  ps = [build(i) for i in range(6)]
  _eval(ps[0])                                             # 1 is now the oldest
  ps.append(build(6))
  assert [p._evicted for p in ps] == [False, True] + [False] * 5
  assert rt.live_programs() == {"loaded": 6, "pinned": 0, "evicted": 1, "evictions": 1}
  assert _eval(ps[1], 3.0) == 6.0 and not ps[1]._evicted   # back, at the expense of 2
  assert ps[2]._evicted and rt.live_programs()["loaded"] == len(fake.progs) == 6


def test_programs_using_their_buffers_are_pinned(fake, build):
  ps = [build(i) for i in range(6)]
  ps[0].set_input("x", X); ps[1].input_view("x"); ps[2].output_view("out")
  ps[3].share_buffer(0, "out", 0, "x"); ps[4].execute(); ps[5].read_output("out")
  assert rt.live_programs()["pinned"] == 6
  with pytest.raises(af.ANEResourceError, match="holds 6"): build(6)
  assert not any(p._evicted for p in ps)


def test_running_program_is_not_evicted(fake, build):
  ps = [build(i) for i in range(6)]
  extra = []
  def during():                                            # another thread needs a slot mid-execute
    fake.on_execute = lambda: None
    t = threading.Thread(target=lambda: extra.append(build(6))); t.start(); t.join()
  for p in ps[1:]: _eval(p)                                # 0 is the oldest...
  ps[0]._last_used = -1
  clock, rt._clock = rt._clock, iter([-1] + list(range(1000, 1100)))   # ...and stays so while it runs
  fake.on_execute = during
  try: assert _eval(ps[0], 2.0) == 4.0
  finally: rt._clock = clock
  assert extra and not ps[0]._evicted and ps[1]._evicted


def test_program_displaced_by_the_os_gets_a_slot_back(fake, build):
  ps = [build(i) for i in range(6)]
  ps[0].set_input("x", X * 3)                              # pinned, so the pool never touched it
  fake.exec_code = 11
  ps[0].execute()
  assert ps[0].read_output("out")[0, 0] == 6.0 and ps[1]._evicted


def test_other_execute_failures_are_not_retried(fake, build):
  ps = [build(i) for i in range(6)]
  fake.exec_code = 5                                       # may have run: a training step must not apply twice
  with pytest.raises(RuntimeError, match="execute failed"): _eval(ps[0])
  assert rt.live_programs()["evictions"] == 0


def test_programs_sharing_a_slot_go_together(fake, build):
  twins = [build(0), build(0)]
  ps = [build(i) for i in range(1, 6)]
  twins[1].set_input("x", X)                               # pinned twin: evicting the other frees nothing
  build(6)
  assert not twins[0]._evicted and ps[0]._evicted


def test_lost_inputs_raise_instead_of_computing_on_zeros(fake, build):
  p = build(0)
  _eval(p, 1.0, 5.0)
  assert rt._evict_idle(1) == 1
  with pytest.raises(RuntimeError, match=r"\['y'\] lost their data"): p.eval({"x": X})
  assert _eval(p, 1.0, 5.0) == 7.0
  assert p.eval({"x": X * 2})["out"][0, 0] == 9.0          # y is still there


def test_last_output_survives_eviction(fake, build):
  p, q = build(0), build(1)
  _eval(p, 4.0); _eval(q, 5.0)
  assert rt._evict_idle(2) == 2
  assert p.output_view("out")[0, 0] == 8.0 and q.read_output("out")[0, 0] == 10.0


def test_changed_or_deleted_build_is_never_reloaded(fake, build, tmp_path):
  p, q = build(0), build(1)
  (tmp_path / "0" / "model.mil").write_text("a different program")
  assert rt._evict_idle(2) == 1 and not p._evicted         # not evictable once its files changed
  (tmp_path / "1" / "model.mil").unlink()
  with pytest.raises(RuntimeError, match="changed or deleted"): _eval(q)


def test_released_and_dropped_programs_leave_the_pool(fake, build):
  p, q = build(0), build(1)
  rt._evict_idle(1)
  assert p._evicted
  p.release(); p.release()
  assert not p._evicted and rt.live_programs()["loaded"] == 1
  del q; gc.collect()
  assert rt.live_programs()["loaded"] == 0 and not fake.progs


def test_only_a_slot_failure_evicts(fake, build):
  p = build(0)
  fake.stage = b"compile"
  n = fake.compiles
  with pytest.raises(RuntimeError) as e: build(1)
  assert not isinstance(e.value, af.ANEResourceError) and fake.compiles == n + 1 and not p._evicted


def test_pool_can_be_disabled(fake, build, monkeypatch):
  monkeypatch.setenv("ANEFORGE_PROGRAM_POOL", "0")
  ps = [build(i) for i in range(6)]
  with pytest.raises(af.ANEResourceError): build(6)
  assert not any(p._evicted for p in ps)


@pytest.mark.requires_ane
def test_200_programs_on_the_ane():
  x = np.ones((1, 64), np.float16)
  state = af.compile(af.input((1, 64)) * 3.0)
  state.input_view()[...] = 2.0
  nets = [af.compile((af.input((1, 64)) * (1 + i / 1024)).relu()) for i in range(200)]
  assert af.live_programs()["evictions"] > 0
  for i, net in enumerate(nets): np.testing.assert_array_equal(net(x), np.float32(1 + i / 1024))
  assert not state._prog._evicted
  state.execute()
  np.testing.assert_array_equal(state.output_view(), 6.0)
