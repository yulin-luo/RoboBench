import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from robobench import cli
from robobench.scoring.aggregator import RunAggregator


class RecordingExecutor:
    calls = []

    def __init__(self, context):
        self.context = context

    def add_node(self, node_class):
        return self

    def run(self, inputs):
        self.calls.append(inputs)
        return inputs


def inference_args():
    return SimpleNamespace(
        run_id="test-run",
        dimension=["perception_reasoning"],
        model=["test-model"],
        subtask=None,
        text_only=False,
        max_samples=None,
    )


def evaluate_args(tmp_path):
    return SimpleNamespace(
        dimension=["perception_reasoning"],
        subtask="tool_usage",
        model=["test-model"],
        run_id="test-run",
    )


def pipeline_args(**overrides):
    base = dict(
        repeats=1,
        dry_run=False,
        dimension=None,
        model=None,
        subtask=None,
        max_samples=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_inference_iterates_all_configured_subtasks(monkeypatch, benchmark_config):
    RecordingExecutor.calls = []
    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    monkeypatch.setattr(cli, "PipelineExecutor", RecordingExecutor)

    cli.cmd_inference(inference_args())

    assert [call["subtask"] for call in RecordingExecutor.calls] == [
        "static_attribute",
        "tool_usage",
    ]


def test_pipeline_iterates_all_configured_subtasks(monkeypatch, benchmark_config):
    RecordingExecutor.calls = []
    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    monkeypatch.setattr(cli, "PipelineExecutor", RecordingExecutor)

    cli.cmd_pipeline(pipeline_args())

    assert [call["subtask"] for call in RecordingExecutor.calls] == [
        "static_attribute",
        "tool_usage",
    ]
    assert all(call["eval_type"] == "multi_choice" for call in RecordingExecutor.calls)


def test_pipeline_filters_by_dimension_model_and_subtask(monkeypatch, benchmark_config):
    RecordingExecutor.calls = []
    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    monkeypatch.setattr(cli, "PipelineExecutor", RecordingExecutor)

    cli.cmd_pipeline(
        pipeline_args(
            dimension=["perception_reasoning"],
            model=["test-model"],
            subtask="tool_usage",
        )
    )

    assert len(RecordingExecutor.calls) == 1
    assert RecordingExecutor.calls[0]["subtask"] == "tool_usage"
    assert RecordingExecutor.calls[0]["model_name"] == "test-model"

    with pytest.raises(ValueError, match="Unknown subtask"):
        cli.cmd_pipeline(
            pipeline_args(dimension=["perception_reasoning"], subtask="nonexistent")
        )


def test_pipeline_multi_run_aggregation_preserves_models_and_subtasks(
    monkeypatch, benchmark_config, tmp_path
):
    results_root = tmp_path / "results"
    benchmark_config.paths.results_root = str(results_root)

    for run_idx, (mcq_acc, plan_mean) in enumerate([(0.6, 70.0), (0.8, 80.0)]):
        mcq_file = (
            results_root
            / f"run_{run_idx}"
            / "model_a"
            / "perception_reasoning_static_attribute"
            / "evaluated.json"
        )
        plan_file = (
            results_root
            / f"run_{run_idx}"
            / "model_a"
            / "instruction_comprehension_explicit_object_goal"
            / "evaluated.json"
        )
        mcq_file.parent.mkdir(parents=True, exist_ok=True)
        plan_file.parent.mkdir(parents=True, exist_ok=True)
        mcq_file.write_text(json.dumps({"accuracy": mcq_acc}), encoding="utf-8")
        plan_file.write_text(
            json.dumps({"overall": {"overall_mean": plan_mean}}), encoding="utf-8"
        )

    run_scores = [cli._collect_run_scores(results_root / f"run_{i}") for i in range(2)]
    agg = RunAggregator().aggregate(run_scores)
    stats = RunAggregator().compute_statistics(agg)

    assert "model_a" in agg
    assert agg["model_a"]["perception_reasoning_static_attribute"]["mean"] == pytest.approx(70.0)
    assert (
        agg["model_a"]["instruction_comprehension_explicit_object_goal"]["mean"]
        == pytest.approx(75.0)
    )
    assert stats["by_model"]["model_a"]["num_tasks"] == 2
    assert stats["by_model"]["model_a"]["overall_mean"] == pytest.approx(72.5)


def test_evaluate_filters_to_one_subtask(monkeypatch, benchmark_config, tmp_path):
    RecordingExecutor.calls = []
    results_root = tmp_path / "results"
    benchmark_config.paths.results_root = str(results_root)
    for subtask in ("static_attribute", "tool_usage"):
        raw_path = (
            results_root
            / "test-run"
            / "test_model"
            / f"perception_reasoning_{subtask}"
            / "raw.json"
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    monkeypatch.setattr(cli, "PipelineExecutor", RecordingExecutor)

    cli.cmd_evaluate(evaluate_args(tmp_path))

    assert len(RecordingExecutor.calls) == 1
    assert Path(RecordingExecutor.calls[0]["raw_responses"]) == (
        results_root / "test-run" / "test_model" / "perception_reasoning_tool_usage" / "raw.json"
    )


def test_raw_path_matches_subtask_normalizes_hyphens():
    raw_path = Path("results/run_0/model/generalized_planning_multi_view/raw.json")
    assert cli._raw_path_matches_subtask(raw_path, "generalized-planning", "multi-view")


def test_inspect_data_warns_on_duplicate_unique_ids(
    monkeypatch, benchmark_config, tmp_path, capsys
):
    data_root = tmp_path / "data"
    benchmark_config.paths.data_root = str(data_root)
    benchmark_config.dimensions["perception_reasoning"].subtasks = ["tool_usage"]
    (data_root / "system_prompt.json").parent.mkdir(parents=True, exist_ok=True)
    (data_root / "system_prompt.json").write_text(
        json.dumps({"MCQ_post_prompt": "\nPOST"}), encoding="utf-8"
    )
    q_path = data_root / "2_perception_reasoning" / "tool_usage" / "questions.json"
    q_path.parent.mkdir(parents=True, exist_ok=True)
    dup_q = {
        "unique_id": "2_perception_reasoning/tool_usage/images/sample_1",
        "task_type": ["2_perception_reasoning", "tool_usage"],
        "question": "Q?",
        "gt_answer": "A",
        "image_urls": ["sample_1.png"],
        "options": ["A", "B"],
    }
    q_path.write_text(json.dumps([dup_q, dup_q]), encoding="utf-8")

    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    cli.cmd_inspect_data(
        SimpleNamespace(
            dimension=["perception_reasoning"],
            subtask="tool_usage",
            metadata_only=True,
        )
    )
    out = capsys.readouterr().out
    assert "WARNING: 1 duplicate unique_id(s)" in out
    assert "duplicate_ids=1" in out


def test_cmd_report_exports_summary_files(monkeypatch, benchmark_config, tmp_path):
    results_root = tmp_path / "results"
    out_dir = tmp_path / "reports"
    benchmark_config.paths.results_root = str(results_root)
    benchmark_config.output.report_formats = ["json", "csv", "markdown"]

    eval_file = (
        results_root
        / "run_0"
        / "test_model"
        / "perception_reasoning_tool_usage"
        / "evaluated.json"
    )
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    eval_file.write_text(json.dumps({"accuracy": 0.75}), encoding="utf-8")

    monkeypatch.setattr(cli, "_load_config", lambda args, **kw: benchmark_config)
    cli.cmd_report(SimpleNamespace(output=str(out_dir)))

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "summary.md").is_file()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["rows"][0]["score"] == pytest.approx(75.0)
