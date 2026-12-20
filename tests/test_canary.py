"""bench/canary.py (issue #323): the report schema, the parsers, and that a step which crashes, times out
or prints garbage is recorded while the rest still run and the file is still written. Off-device: the
subprocess runner and the machine fingerprint are faked."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import canary  # noqa: E402

CORPUS_OUT = """case                                 var   status  detail
------------------------------------------------------------------------------
conv_relu                            fp16  PASS    relerr 0.00034872
conv_relu                            int8  PASS    relerr 0.0041
slice_wide                           fp16  \x1b[31mFAIL\x1b[0m    relerr 0.9
known_bad                            fp16  XFAIL   relerr 1.0

==============================================================================
variants run: 4   PASS 2   XFAIL 1   FAIL 1   ERROR 0   XPASS 0
GATE: RED  (3/4 green, 1 red)
"""

SLICE_OUT = """Apple M4 Max  n=8   (C-FAIL=compile, D-FAIL wrong(e)=max abs error e vs numpy)

  stage 1    k1 k2   raw                  default              routed
  touch       0  1   OK                   OK                   OK
  swap        1  0   C-FAIL RuntimeError  OK                   OK
  swap+elim   3  1   D-FAIL wrong(3.67)   D-FAIL wrong(0.5)    OK

not OK: raw 2, default 1, routed 0. See issue #310.
"""

LIMITS_OUT = """Apple M4 Max  (one compile per fresh process, breaker disabled)
ports per program:
  1 input + N outputs: 255 ports compile, 256 do not
  mixed inputs and outputs: 255 ports OK, 256 ports C-FAIL
loaded programs:
  alone: 127 programs loaded before the next failed
  with another process holding 100: 27
"""

CLIFFS = {"plane": "numeric", "matmul_saturation": {"by_K": [{"K": 4, "cliff": 32758.8}]},
          "slice_saturation": {"cliff": None}, "reduce_exactness": {"last_all_exact": 2048, "x": float("nan")}}

FP = {"hardware": {"chip": "Apple M4 Max", "model_identifier": "Mac16,5"}, "hardware_hash": "abc123def456",
      "environment": {"macos_version": "27.2.1", "macos_build": "26B131", "aneforge_git": {"short": "899513f"}},
      "run_id": "0badf00d"}


def _script(argv):
  return next(a for a in argv if a.endswith(".py"))


def _fake(overrides=None):
  """A runner answering each step with canned output; overrides[script] replaces one answer."""
  def runner(argv, timeout):
    script = _script(argv)
    if overrides and script in overrides:
      o = overrides[script]
      if isinstance(o, Exception): raise o
      return o
    if script.endswith("run_corpus.py"): return 1, CORPUS_OUT, "noise\n"
    if script.endswith("slice_offset_probe.py"): return 0, SLICE_OUT, ""
    if script.endswith("program_limits_probe.py"): return 0, LIMITS_OUT, ""
    out = argv[argv.index("--out") + 1]
    with open(out, "w") as f: json.dump(CLIFFS, f)
    return 0, "", ""
  return runner


def _run(tmp_path, runner, **kw):
  return canary.run_canary(tmp_path / "c.json", runner=runner, fingerprint=lambda: FP, contributor="@someone", **kw)


def test_report_schema_and_parsers(tmp_path):
  path, report = _run(tmp_path, _fake())
  on_disk = json.loads(path.read_text())          # strict JSON: the NaN in CLIFFS became null
  assert "NaN" not in path.read_text() and on_disk["steps"][3]["result"]["reduce_exactness"]["x"] is None
  assert on_disk["suite"] == "canary" and on_disk["contributor"] == "someone" and on_disk["machine"] == FP
  steps = {s["step"]: s for s in on_disk["steps"]}
  assert list(steps) == ["corpus", "slice_offset", "program_limits", "numeric_cliffs"]

  c = steps["corpus"]
  assert c["status"] == "failed" and c["returncode"] == 1       # a RED gate exits 1; it is still parsed
  assert c["result"]["gate"] == {"verdict": "RED", "green": 3, "total": 4, "red": 1}
  assert c["result"]["counts"] == {"PASS": 2, "FAIL": 1, "XFAIL": 1}
  bad = [v for v in c["result"]["variants"] if v["status"] == "FAIL"]
  assert bad == [{"name": "slice_wide", "variant": "fp16", "status": "FAIL", "detail": "relerr 0.9"}]

  s = steps["slice_offset"]["result"]
  assert s["not_ok"] == {"raw": 2, "default": 1, "routed": 0}
  assert s["cells"][2] == {"stage": "swap+elim", "k1": 3, "k2": 1, "raw": "D-FAIL wrong(3.67)",
                           "default": "D-FAIL wrong(0.5)", "routed": "OK"}
  assert steps["program_limits"]["result"] == {"max_ports": 255, "mixed_ports_ok": True, "slots_alone": 127,
                                               "slots_held_by_other": 100, "slots_beside_other": 27}
  assert steps["numeric_cliffs"]["status"] == "ok"

  f = " | ".join(on_disk["findings"])
  assert "slice_wide/fp16 FAIL" in f and "1 default cell(s)" in f and "routed" not in f
  assert any("GATE RED" in ln for ln in canary.summary_lines(report))


def test_a_broken_step_does_not_stop_the_rest(tmp_path):
  runner = _fake({"bench/slice_offset_probe.py": OSError("exec failed"),
                  "bench/program_limits_probe.py": (None, "ports per program:\n", ""),      # timed out
                  "tests/run_corpus.py": (-11, "conv_relu  fp16  PASS  relerr 0\n", "Segmentation fault")})
  path, _ = _run(tmp_path, runner)
  steps = {s["step"]: s for s in json.loads(path.read_text())["steps"]}
  assert steps["slice_offset"]["status"] == "crashed" and "exec failed" in steps["slice_offset"]["error"]
  assert steps["program_limits"]["status"] == "timeout" and steps["program_limits"]["result"] is None
  assert steps["corpus"]["status"] == "failed" and steps["corpus"]["returncode"] == -11
  assert "no GATE line" in steps["corpus"]["parse_error"] and steps["corpus"]["stderr_tail"] == ["Segmentation fault"]
  assert steps["numeric_cliffs"]["status"] == "ok"      # the step after the broken ones still ran


def test_exit_zero_with_unrecognized_output_is_unparsed(tmp_path):
  path, report = _run(tmp_path, _fake({"bench/slice_offset_probe.py": (0, "something new\n", "")}),
                      only=["slice_offset"])
  (s,) = report["steps"]
  assert s["status"] == "unparsed" and s["stdout_tail"] == ["something new"]
  assert report["findings"] == ["slice_offset: unparsed"] and path.exists()


def test_default_path_is_fingerprinted():
  assert canary._machine.result_filename(FP, stem="canary") == "canary-apple-m4-max-Mac16_5-abc123def456-0badf00d.json"


def test_real_timeout_kills_the_process_group(tmp_path):
  """The real runner: a child that starts a grandchild and sleeps is killed with its whole group, the way
  program_limits_probe's slot holder must be. The grandchild gets its own stdio so a runner that kills only
  the child returns at once (instead of blocking on the shared pipe) and is caught by the survivor check."""
  marker = tmp_path / "grandchild.pid"
  code = ("import subprocess,sys,time; d=subprocess.DEVNULL;"
          "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],stdin=d,stdout=d,stderr=d);"
          f"open({str(marker)!r},'w').write(str(p.pid)); time.sleep(60)")
  t0 = time.monotonic()
  rc, _, _ = canary._run([sys.executable, "-c", code], timeout=2)
  assert rc is None and time.monotonic() - t0 < 20
  pid = int(marker.read_text())
  try:
    for _ in range(50):                                # the kill is asynchronous; reaped by init shortly
      try: os.kill(pid, 0)
      except ProcessLookupError: return
      time.sleep(0.1)
    raise AssertionError("grandchild survived the timeout")
  finally:
    try: os.kill(pid, 9)
    except ProcessLookupError: pass
