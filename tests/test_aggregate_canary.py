"""Compatibility table from fixtures and committed reports. No probes or machine fingerprinting."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import aggregate_canary as agg


def report(chip="Apple M4", build="26B131", day=1, contributor="alice"):
  return {
    "suite": "canary", "schema_version": 1, "contributor": contributor,
    "machine": {"hardware": {"chip": chip},
                "environment": {"macos_version": "27.2.1", "macos_build": build,
                                "timestamp_utc": f"2026-12-{day:02d}T00:00:00Z",
                                "aneforge_git": {"short": "abcdef", "dirty": True}}},
    "steps": [
      {"step": "corpus", "status": "failed", "result": {
        "gate": {"green": 89, "total": 90, "verdict": "RED"},
        "variants": [{"name": "sdpa_region_cut_region", "status": "PASS"},
                     {"name": "sdpa_S256", "status": "FAIL"},
                     {"name": "sdpa_S1024", "status": "PASS"}]}},
      {"step": "slice_offset", "status": "ok", "result": {"not_ok": {"raw": 9, "default": 0}}},
      {"step": "program_limits", "status": "ok", "result": {"max_ports": 255, "slots_alone": 124}},
      {"step": "numeric_cliffs", "status": "ok", "result": {
        "matmul_saturation": {"by_K": [{"cliff": 32758.8}]},
        "slice_saturation": {"cliff": None}, "reduce_exactness": {"last_all_exact": 2048}}},
    ],
  }


def test_latest_per_chip_and_build():
  text = agg.render([report(day=2), report(contributor="superseded"), report(build="26B132"), report(chip="Apple M5")])
  assert text.count("| Apple M4 |") == 2 and text.count("| Apple M5 |") == 1
  assert "superseded" not in text
  assert ("| Apple M4 | 27.2.1 (26B131) | 89/90 (RED) | 1/2 | 9 / 0 | 255 | 124 | ~32759 | "
          "exact (no clamp) | &#60;= 2048 | abcdef (dirty) | @alice |") in text


def test_missing_machine_metadata():
  r = report(build=None)
  r["machine"]["environment"]["macos_version"] = None
  text = agg.render([report(), r, report(chip=None)])
  assert "| Apple M4 | unknown (unknown) |" in text
  assert "| unknown | 27.2.1 (26B131) |" in text
  assert "| Apple M4 | 27.2.1 (26B131) |" in text


def test_contributor_stays_in_one_cell():
  text = agg.render([report(contributor="abc|def\n<img>")])
  assert "@abc&#124;def&#10;&#60;img&#62; |" in text


def test_partial_report_and_crashed_probe():
  r = report(contributor=None)
  r["steps"] = [{"step": "program_limits", "status": "crashed", "result": None}]
  text = agg.render([r])
  assert "| 27.2.1 (26B131) | - | - | - | crashed | crashed | - | - | - | abcdef (dirty) | - |" in text


def test_steps_without_a_result_show_how_they_ended():
  r = report()
  for step, status in zip(r["steps"], ("timeout", "unparsed", "crashed", "failed")):
    step.update(status=status, result=None)
  assert ("| timeout | timeout | unparsed | crashed | crashed | failed | failed | failed | "
          "abcdef (dirty) |") in agg.render([r])


def test_green_corpus_has_no_marker():
  r = report()
  r["steps"][0]["result"]["gate"] = {"green": 90, "total": 90, "verdict": "GREEN"}
  assert "| 90/90 | 1/2 |" in agg.render([r])


def test_commit_links_the_merge_base_with_main():
  r = report()
  git = r["machine"]["environment"]["aneforge_git"]
  git["main"] = {"merge_base": "b" * 40, "merge_base_short": "b" * 12, "commits_ahead": 2}
  assert f"| [{'b' * 12}]({agg.COMMITS}/{'b' * 40}) (+2, dirty) |" in agg.render([r])
  git["dirty"], git["main"]["commits_ahead"] = False, 0
  assert f"| [{'b' * 12}]({agg.COMMITS}/{'b' * 40}) |" in agg.render([r])


def test_missing_slice_result_is_not_a_measured_null_cliff():
  r = report()
  del r["steps"][-1]["result"]["slice_saturation"]
  assert "| ~32759 | - | &#60;= 2048 |" in agg.render([r])


def test_slice_non_finite_at_lower_bound_is_not_reported_as_exact():
  r = report()
  probe = r["steps"][-1]["result"]["slice_saturation"]
  probe["note"] = "already non-finite at lo=3000"
  assert "| ~32759 | fails at &#60;= 3000 |" in agg.render([r])
  probe["note"] = "still finite at hi=60000 (no cliff in range)"
  assert "| ~32759 | exact (no clamp) |" in agg.render([r])


def test_check_does_not_rewrite_stale_table(tmp_path, monkeypatch):
  table = tmp_path / "compatibility.md"
  monkeypatch.setattr(agg, "CANARY_DIR", tmp_path)
  monkeypatch.setattr(agg, "TABLE", table)
  (tmp_path / "canary-a.json").write_text(json.dumps(report()))
  assert agg.main(["--check"]) == 1
  assert agg.main([]) == 0
  assert agg.main(["--check"]) == 0
  original = table.read_bytes()
  (tmp_path / "canary-b.json").write_text(json.dumps(report(chip="Apple M5")))
  assert agg.main(["--check"]) == 1
  assert table.read_bytes() == original


def test_committed_compatibility_table_is_current():
  assert agg.main(["--check"]) == 0
