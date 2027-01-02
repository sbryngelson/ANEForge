#!/usr/bin/env python3
"""Canary: one command that runs the correctness corpus and every ANE probe on this machine and
writes one JSON report (issue #323). Run it on each new macOS, betas especially (issue #325).

macOS 27.2 changed two things under ANEForge without notice: native bridge bundles with two weight
files stopped compiling (#286), and last-axis-offset slices started losing their offset (#310). Both
were found by accident, weeks apart. This runs, each in a fresh process:

  corpus          tests/run_corpus.py            pass/fail per variant and the GATE line
  slice_offset    bench/slice_offset_probe.py    the raw / default / routed table (#310)
  program_limits  bench/program_limits_probe.py  ports per program, loaded-program slots
  numeric_cliffs  bench/numeric_cliffs.py        the fp16 correctness cliffs (#115)

and the machine fingerprint (bench/_machine.py). A step that crashes, times out, or prints something
the parser does not expect is recorded as such and the rest still run: the report is always written.
No sudo and no power measurement.

  PYTHONPATH=. python3 bench/canary.py
  PYTHONPATH=. python3 bench/canary.py --only corpus slice_offset

Writes bench/results/canary/canary-<chip>-<model>-<hwhash>-<run_id>.json. Run bench/aggregate_canary.py to
update docs/compatibility.md and open a PR with both, or paste the summary it prints into issue #325 with
your chip and macOS build.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling bench modules
import _machine  # noqa: E402

CANARY_DIR = REPO / "bench" / "results" / "canary"
TAIL = 40                                                   # lines of stdout/stderr kept per step
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


# ---- parsers: stdout text -> structured result. They raise on output they do not recognize;
# run_step records that as a parse error next to the raw tail, it never aborts the canary.

_CORPUS_ROW = re.compile(r"^(\S+)\s+(\S+)\s+(PASS|XFAIL|FAIL|ERROR|XPASS)\b\s*(.*)$")
_CORPUS_GATE = re.compile(r"^GATE: (GREEN|RED)\s+\((\d+)/(\d+) green, (\d+) red\)")
_GREEN = ("PASS", "XFAIL")


def parse_corpus(out: str) -> dict:
  variants, gate = [], None
  for ln in out.splitlines():
    ln = _ANSI.sub("", ln).rstrip()
    if (m := _CORPUS_GATE.match(ln)):
      gate = {"verdict": m[1], "green": int(m[2]), "total": int(m[3]), "red": int(m[4])}
    elif (m := _CORPUS_ROW.match(ln)):
      v = {"name": m[1], "variant": m[2], "status": m[3]}
      if m[3] not in _GREEN: v["detail"] = m[4]
      variants.append(v)
  if gate is None: raise ValueError("no GATE line")
  counts: dict[str, int] = {}
  for v in variants: counts[v["status"]] = counts.get(v["status"], 0) + 1
  return {"gate": gate, "counts": counts, "variants": variants}


_SLICE_ROW = re.compile(r"^\s*(touch|swap\+elim|swap)\s+(\d+)\s+(\d+)\s+(.*)$")
_SLICE_CELL = re.compile(r"OK|C-FAIL \S+|D-FAIL \S+")
SLICE_FORMS = ("raw", "default", "routed")


def parse_slice(out: str) -> dict:
  cells = []
  for ln in out.splitlines():
    if not (m := _SLICE_ROW.match(ln)): continue
    res = _SLICE_CELL.findall(m[4])
    if len(res) != len(SLICE_FORMS): raise ValueError(f"expected {len(SLICE_FORMS)} cells: {ln.strip()!r}")
    cells.append({"stage": m[1], "k1": int(m[2]), "k2": int(m[3]), **dict(zip(SLICE_FORMS, res))})
  if not cells: raise ValueError("no table rows")
  return {"not_ok": {f: sum(c[f] != "OK" for c in cells) for f in SLICE_FORMS}, "cells": cells}


def parse_limits(out: str) -> dict:
  def num(pat: str) -> int | None:
    m = re.search(pat, out)
    return int(m[1]) if m else None
  r = {"max_ports": num(r"1 input \+ N outputs: (\d+) ports compile"),
       "mixed_ports_ok": bool(re.search(r"mixed inputs and outputs: \d+ ports OK", out)),
       "slots_alone": num(r"alone: (\d+) programs loaded"),
       "slots_held_by_other": num(r"with another process holding (\d+):"),
       "slots_beside_other": num(r"with another process holding \d+: (\d+)")}
  if r["max_ports"] is None and r["slots_alone"] is None: raise ValueError("neither ports nor slots found")
  return r


# ---- steps: (name, argv after the interpreter, parser or None for a JSON --out file, timeout s)

STEPS: list[tuple[str, list[str], Callable[[str], dict] | None, int]] = [
  ("corpus", ["tests/run_corpus.py"], parse_corpus, 1800),
  ("slice_offset", ["bench/slice_offset_probe.py"], parse_slice, 1200),
  ("program_limits", ["bench/program_limits_probe.py"], parse_limits, 1200),
  ("numeric_cliffs", ["bench/numeric_cliffs.py", "--out", "{json_out}"], None, 1200),
]


def _tail(s: str) -> list[str]:
  return [_ANSI.sub("", ln) for ln in s.splitlines()[-TAIL:]]


def _run(argv: list[str], timeout: int) -> tuple[int | None, str, str]:
  """Run argv in a fresh process group; (returncode, stdout, stderr), returncode None on timeout.

  The whole group is killed on timeout: program_limits_probe starts a helper that holds ANE program
  slots for an hour, and killing only the direct child would leave it holding them."""
  env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH", "")) if p),
             KMP_DUPLICATE_LIB_OK="TRUE", OBJC_DISABLE_INITIALIZE_FORK_SAFETY="YES")
  p = subprocess.Popen(argv, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       start_new_session=True)
  try:
    out, err = p.communicate(timeout=timeout)
    return p.returncode, out, err
  except subprocess.TimeoutExpired:
    try: os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    out, err = p.communicate()
    return None, out or "", err or ""


def run_step(name: str, args: list[str], parse: Callable[[str], dict] | None, timeout: int,
             runner: Callable[[list[str], int], tuple[int | None, str, str]] = _run) -> dict:
  """One step, never raising. status: ok | failed (nonzero exit) | timeout | crashed (could not run)
  | unparsed (exited 0 but the output was not understood)."""
  entry: dict = {"step": name, "argv": args}
  with tempfile.TemporaryDirectory() as td:
    json_out = os.path.join(td, f"{name}.json")
    argv = [sys.executable, *[a.replace("{json_out}", json_out) for a in args]]
    t0 = time.perf_counter()
    try:
      rc, out, err = runner(argv, timeout)
    except Exception as ex:                                 # noqa: BLE001 - a canary records, it does not die
      entry.update(status="crashed", seconds=round(time.perf_counter() - t0, 1),
                   error=f"{type(ex).__name__}: {ex}", result=None)
      return entry
    entry.update(seconds=round(time.perf_counter() - t0, 1), returncode=rc,
                 stdout_tail=_tail(out), stderr_tail=_tail(err))
    try:
      if parse is not None: entry["result"] = parse(out)
      else: entry["result"] = json.loads(Path(json_out).read_text())
    except Exception as ex:                                 # noqa: BLE001
      entry["result"], entry["parse_error"] = None, f"{type(ex).__name__}: {ex}"
  if rc is None: entry["status"] = "timeout"
  elif rc != 0: entry["status"] = "failed"
  elif entry["result"] is None: entry["status"] = "unparsed"
  else: entry["status"] = "ok"
  return entry


def findings(steps: list[dict]) -> list[str]:
  """What a maintainer should look at; empty when everything matches a healthy machine."""
  f = []
  for s in steps:
    if s["status"] != "ok": f.append(f"{s['step']}: {s['status']}" + (f" (rc {s['returncode']})" if s.get("returncode") else ""))
    r = s.get("result") or {}
    if s["step"] == "corpus" and r.get("gate", {}).get("verdict") == "RED":
      bad = [f"{v['name']}/{v['variant']} {v['status']}" for v in r["variants"] if v["status"] not in _GREEN]
      f.append("corpus: GATE RED: " + ", ".join(bad))
    if s["step"] == "slice_offset":
      for form in ("default", "routed"):            # raw is the known hazard; these two must stay clean
        if r.get("not_ok", {}).get(form): f.append(f"slice_offset: {r['not_ok'][form]} {form} cell(s) not OK (#310)")
  return f


def summary_lines(report: dict) -> list[str]:
  env, hw = report["machine"]["environment"], report["machine"]["hardware"]
  git = env.get("aneforge_git") or {}
  lines = [f"{hw.get('chip')} ({hw.get('model_identifier')}), macOS {env.get('macos_version')} "
           f"({env.get('macos_build')}), commit {git.get('short')}{' (dirty)' if git.get('dirty') else ''}"]
  for s in report["steps"]:
    r, head = s.get("result") or {}, f"  {s['step']:<15} {s['status']:<9} {s.get('seconds', 0):>6}s"
    if s["step"] == "corpus" and r: head += f"  GATE {r['gate']['verdict']} ({r['gate']['green']}/{r['gate']['total']} green)"
    if s["step"] == "slice_offset" and r: head += "  not OK: " + ", ".join(f"{k} {v}" for k, v in r["not_ok"].items())
    if s["step"] == "program_limits" and r:
      head += (f"  ports {r['max_ports']}, slots {r['slots_alone']} alone / {r['slots_beside_other']}"
               f" beside {r['slots_held_by_other']}")
    if s["step"] == "numeric_cliffs" and r:
      mm = ((r.get("matmul_saturation") or {}).get("by_K") or [{}])[0].get("cliff")
      head += (f"  matmul cliff {mm}, slice cliff {(r.get('slice_saturation') or {}).get('cliff')},"
               f" reduce exact <= {(r.get('reduce_exactness') or {}).get('last_all_exact')}")
    lines.append(head)
  lines.append("findings: " + ("; ".join(report["findings"]) if report["findings"] else "none"))
  return lines


def run_canary(out: Path | None = None, only: list[str] | None = None, contributor: str | None = None,
               runner: Callable[[list[str], int], tuple[int | None, str, str]] = _run,
               fingerprint: Callable[[], dict] = _machine.fingerprint) -> tuple[Path, dict]:
  fp = fingerprint()   # before any step runs, so the dirty flag reflects the checkout, not the canary's output
  report: dict = {"suite": "canary", "schema_version": 1,
                  "contributor": (contributor or _machine.github_handle() or "").lstrip("@") or None,
                  "machine": fp, "steps": [], "findings": []}
  for name, args, parse, timeout in STEPS:
    if only and name not in only: continue
    print(f"[canary] {name} ...", flush=True)
    entry = run_step(name, args, parse, timeout, runner)
    print(f"  {entry['status']} in {entry.get('seconds')}s", flush=True)
    report["steps"].append(entry)
  report["findings"] = findings(report["steps"])
  path = out or CANARY_DIR / _machine.result_filename(fp, stem="canary")
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(_machine.dumps_strict(report, indent=2))
  return path, report


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--only", nargs="+", choices=[s[0] for s in STEPS], help="run just these steps")
  ap.add_argument("--out", default=None, help="explicit output path (default: fingerprinted name)")
  ap.add_argument("--contributor", default=None, help="your GitHub handle to be credited")
  a = ap.parse_args()
  path, report = run_canary(Path(a.out) if a.out else None, a.only, a.contributor)
  print("\n" + "\n".join(summary_lines(report)))
  print(f"\nwrote {path}\nRun python3 bench/aggregate_canary.py and open a PR with the report and docs/compatibility.md,"
        " or paste the summary above into issue #325.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
