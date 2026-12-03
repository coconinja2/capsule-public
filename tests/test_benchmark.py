import json
from pathlib import Path

from capsule.benchmark import SCENARIOS, SyntheticBenchmark, wilson_interval


def test_all_eight_scenarios_exist():
    assert len(SCENARIOS) == 8
    assert len({s.name for s in SCENARIOS}) == 8


def test_synthetic_benchmark_writes_trace_and_report(tmp_path: Path):
    report = SyntheticBenchmark(tmp_path, seeds=[0, 1]).run(all_baselines=True)
    assert report["sample_count"] == 2 * 8 * 5
    assert len(report["baselines"]) == 5
    trace = Path(report["trace_path"])
    assert trace.exists()
    assert len(trace.read_text().splitlines()) == report["sample_count"]
    assert (tmp_path / "latest.json").exists()
    assert 0 <= report["baselines"]["E_full_capsule"]["task_success_rate"] <= 1
    assert all(row["mean_prompt_tokens_estimated"] <= 700 for row in report["baselines"].values())


def test_wilson_interval_is_bounded():
    low, high = wilson_interval(8, 10)
    assert 0 < low < .8 < high < 1

