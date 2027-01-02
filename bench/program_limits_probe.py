#!/usr/bin/env python3
"""Probe two ANE limits that fail with a compile error rather than a clear message.

  ports     The most ports (inputs + outputs) one program may have. Bisected with a
            program of one input and N outputs, then checked with a mixed in/out
            program at that total. One compile per fresh process.
  slots     How many compiled programs the machine keeps loaded at once. One process
            compiles distinct programs until a compile fails, then the same is repeated
            while a second process holds HOLD programs. If the two counts differ by
            about HOLD, the slots are shared by every process on the machine.

Apple M5 Pro (Mac17,8), macOS 27.2.1: 255 ports (one more fails in the compiler), and
115-123 slots across runs, shared (with another process holding 100, a process got 15-23;
an M4 Max got 124-127). An LLM decode
program has 7 + 4 ports per attention layer, so 62 layers fit in one; the decoder
splits at 24 (aneforge/llm.py `_chunk_max_layers`) for older macOS, where #254 saw a
failure from ~31 layers.

  python bench/program_limits_probe.py              # both
  python bench/program_limits_probe.py ports
  python bench/program_limits_probe.py slots --hold 100
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])   # run as a script, Python puts bench/ on the path, not the repo
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)
from bench._probe import chip as _chip  # noqa: E402

LO, HI = 2, 1024          # port bisection bounds (total ports)


def _worker(kind: str, n: int) -> str:
  os.environ["ANEFORGE_DISABLE_COMPILE_BREAKER"] = "1"
  os.environ["ANEFORGE_PROGRAM_POOL"] = "0"      # count real slots: no evicting to make room
  import warnings
  warnings.filterwarnings("ignore")
  import numpy as np

  import aneforge as af
  from aneforge._compile import compile_multi
  x = af.input((1, 64))
  if kind == "outs":                  # 1 input + n outputs
    net = compile_multi([(x * float(i + 1)).relu() for i in range(n)])
    out = net(np.ones((1, 64), np.float16))
    vals = out if isinstance(out, (list, tuple)) else list(out.values())
    return "OK" if all(np.allclose(np.asarray(v, np.float32), i + 1) for i, v in enumerate(vals)) else "WRONG"
  if kind == "mixed":                 # n // 2 inputs, each with an output, plus the remainder as outputs
    k = n // 2
    xs = [af.input((1, 64)) for _ in range(k)]
    outs = [t * 2.0 for t in xs] + [xs[0] * float(i + 3) for i in range(n - 2 * k)]
    compile_multi(outs)(*[np.ones((1, 64), np.float16)] * k)
    return "OK"
  if kind in ("count", "hold"):       # compile distinct programs until one fails
    nets = []
    for i in range(2048 if kind == "count" else min(n, 1024)):
      if kind == "hold" and i >= n: break
      # a distinct fp16 scale per program (identical programs share a slot): the counter uses
      # [1,2) and [2,4) at their fp16 spacing, the holder [4,8) at its spacing of 1/256
      s = (1 + i / 1024 if i < 1024 else 2 + (i - 1024) / 512) if kind == "count" else 4 + i / 256
      try: nets.append(af.compile((af.input((1, 64)) * s).relu()))
      except Exception: break                                           # noqa: BLE001 - the failure is the datum
    if kind == "hold":
      print(f"HOLDING {len(nets)}", flush=True)
      time.sleep(3600)
    return f"COUNT {len(nets)}"
  raise ValueError(kind)


def _env() -> dict:
  """The worker's environment: the repo root on PYTHONPATH, whatever the caller's working directory."""
  return dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (_ROOT, os.environ.get("PYTHONPATH", "")) if p))


def _cell(kind: str, n: int) -> str:
  env = _env()
  p = subprocess.run([sys.executable, __file__, "--worker", kind, str(n)], capture_output=True, text=True, env=env)
  lines = [ln for ln in p.stdout.splitlines() if ln.startswith(("OK", "WRONG", "COUNT", "C-FAIL"))]
  return lines[-1] if lines else "C-FAIL"


def ports() -> int | None:
  lo, hi = LO, HI                     # lo compiles, hi does not (both checked first)
  first = _cell("outs", lo - 1)
  if not first.startswith("OK"):      # nothing to bisect from: a setup problem, not a limit
    print(f"  a {lo}-port program did not compile ({first}). Not a port limit: check the install,"
          " and that ANE program slots are free (`slots`).")
    return None
  if _cell("outs", hi - 1).startswith("OK"):
    print(f"  {hi} ports compile: no limit found below the probe's bound")
    return hi
  while hi - lo > 1:
    mid = (lo + hi) // 2
    lo, hi = (mid, hi) if _cell("outs", mid - 1).startswith("OK") else (lo, mid)
  print(f"  1 input + N outputs: {lo} ports compile, {lo + 1} do not")   # lo was confirmed above
  ok, bad = _cell("mixed", lo), _cell("mixed", lo + 1)
  print(f"  mixed inputs and outputs: {lo} ports {ok}, {lo + 1} ports {bad}")
  return lo


def slots(hold: int) -> None:
  alone = _cell("count", 0)
  if not alone.startswith("COUNT") or alone.split()[-1] == "0":
    print(f"  not even one program loaded ({alone}). Check the install, and whether other processes"
          " hold the ANE's program slots.")
    return
  print(f"  alone: {alone.split()[-1]} programs loaded before the next failed")
  env = _env()
  holder = subprocess.Popen([sys.executable, __file__, "--worker", "hold", str(hold)], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, env=env)
  try:
    line = holder.stdout.readline() if holder.stdout else ""
    held = line.split()[-1] if line.startswith("HOLDING") else "?"
    beside = _cell("count", 0)
    print(f"  with another process holding {held}: {beside.split()[-1]}")
  finally:
    holder.kill()


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("what", nargs="?", choices=("ports", "slots", "both"), default="both")
  ap.add_argument("--hold", type=int, default=100, help="programs the second process holds (slots)")
  ap.add_argument("--worker", nargs=2, metavar=("KIND", "N"), help="internal: one measurement")
  a = ap.parse_args()
  if a.worker:
    print(_worker(a.worker[0], int(a.worker[1])))
    return 0
  print(f"{_chip()}  (one compile per fresh process, breaker disabled)")
  if a.what in ("ports", "both"):
    print("ports per program:")
    ports()
  if a.what in ("slots", "both"):
    print("loaded programs:")
    slots(a.hold)
  print("Please report the chip, macOS version and commit with the output.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
