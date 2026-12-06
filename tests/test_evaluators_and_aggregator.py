import pytest

from robobench.evaluation.iou import IoUEvaluator
from robobench.evaluation.planning import PlanningEvaluator
from robobench.evaluation.point import PointEvaluator
from robobench.evaluation.trajectory import TrajectoryEvaluator
from robobench.scoring.aggregator import RunAggregator


def test_aggregator_handles_mcq_planning_and_spatial_metrics():
    runs = [
        {
            "mcq_task": {"accuracy": 0.8},
            "plan_task": {"overall": {"overall_mean": 72.0}},
            "iou_task": {"average_iou": 0.5},
            "point_acc_task": {"point_accuracy": 0.6},
            "point_dist_task": {"average_distance": 0.12},
            "traj_task": {"average_frechet": 0.25},
        },
        {
            "mcq_task": {"accuracy": 0.9},
            "plan_task": {"overall": {"overall_mean": 78.0}},
            "iou_task": {"average_iou": 0.7},
            "point_acc_task": {"point_accuracy": 0.8},
            "point_dist_task": {"average_distance": 0.08},
            "traj_task": {"average_frechet": 0.15},
        },
    ]

    agg = RunAggregator().aggregate(runs)
    assert agg["mcq_task"]["mean"] == pytest.approx(85.0)
    assert agg["plan_task"]["mean"] == pytest.approx(75.0)
    assert agg["iou_task"]["mean"] == pytest.approx(60.0)
    assert agg["point_acc_task"]["mean"] == pytest.approx(70.0)
    assert agg["point_dist_task"]["mean"] == pytest.approx(0.10)
    assert agg["traj_task"]["mean"] == pytest.approx(0.20)


def test_planning_q2_strip_step_prefix_preserves_hyphens():
    assert (
        PlanningEvaluator._strip_step_prefix("3-pick_up(black_t-shirt)")
        == "pick_up(black_t-shirt)"
    )
    assert (
        PlanningEvaluator._strip_step_prefix("12 - place(non-stick_pan, counter-top)")
        == "place(non-stick_pan, counter-top)"
    )
    assert PlanningEvaluator._strip_step_prefix("grasp(red-cup)") == "grasp(red-cup)"


def test_planning_json_parsing_handles_prose_braces_and_rejects_bools():
    q1_resp = (
        "World analysis: S*={apple in bowl}, achieved={apple in bowl}.\n"
        "```json\n"
        '{"node_correctness": {"result": 8, "reason": "ok"}, '
        '"task_completion": {"result": 10, "reason": "done"}}\n'
        "```\n"
        "Extra note: {unused}"
    )
    assert PlanningEvaluator._parse_q1_score(q1_resp) == {
        "node_correctness": 8,
        "task_completion": 10,
    }

    q1_unfenced = (
        "S*={cup on table} -> "
        '{"node_correctness": {"result": 7}, "task_completion": {"result": 9}}'
    )
    assert PlanningEvaluator._parse_q1_score(q1_unfenced) == {
        "node_correctness": 7,
        "task_completion": 9,
    }

    # Booleans must be rejected (bool is a subclass of int in Python)
    q1_bool = '{"node_correctness": {"result": true}, "task_completion": {"result": 5}}'
    assert PlanningEvaluator._parse_q1_score(q1_bool) is None

    q2_resp = (
        "Notes: {foo}\n"
        '{"skill_usage_accuracy": {"result": 1}, '
        '"operation_object_reasonableness": {"result": 0.5}, '
        '"parameter_accuracy": {"result": 1}}'
    )
    assert PlanningEvaluator._parse_q2_score(q2_resp) == {
        "skill_usage_accuracy": 1.0,
        "operation_object_reasonableness": 0.5,
        "parameter_accuracy": 1.0,
    }

    q2_bool = (
        '{"skill_usage_accuracy": {"result": true}, '
        '"operation_object_reasonableness": {"result": 1}, '
        '"parameter_accuracy": {"result": 1}}'
    )
    assert PlanningEvaluator._parse_q2_score(q2_bool) is None


def test_planning_classify_records_uses_suffix_not_substring():
    records = [
        {"request_id": "ep_Q1_retry_Q2", "gt_answer": "1-grasp(cup)"},
        {"request_id": "ep_Q2_stage_Q3", "gt_answer": "yes"},
        {"request_id": "ep_001_Q1", "gt_answer": "1-grasp(cup), 2-place(cup, table)"},
    ]
    classified = PlanningEvaluator._classify_records(records)
    assert [r["request_id"] for r in classified["q1"]] == ["ep_001_Q1"]
    assert [r["request_id"] for r in classified["q2"]] == ["ep_Q1_retry_Q2"]
    assert [r["request_id"] for r in classified["q3"]] == ["ep_Q2_stage_Q3"]


def test_planning_multi_view_images_and_overall_valid_weighting(tmp_path):
    imgs = []
    for i in range(10):
        p = tmp_path / f"img_{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        imgs.append(str(p))

    # 3 views: keep all 3
    selected_3 = PlanningEvaluator._select_q1_images(imgs[:3])
    assert len(selected_3) == 3

    # 10 frames: capped to 8 uniformly
    selected_10 = PlanningEvaluator._select_q1_images(imgs)
    assert len(selected_10) == 8
    assert selected_10[0].name == "img_0.png"
    assert selected_10[-1].name == "img_9.png"

    ev = PlanningEvaluator()
    ev.eval_model = "gpt-4o"
    msgs = ev._build_q1_messages(
        {
            "question": "Arrange blocks",
            "gt_answer": "1-grasp(block)",
            "dag_info": "{}",
            "model_response": "1-grasp(block)",
            "image_paths": imgs[:3],
        }
    )
    user_parts = msgs[1]["content"]
    assert sum(1 for part in user_parts if part["type"] == "image_url") == 3

    # Overall weighting uses valid_count when parse failures occur
    overall = PlanningEvaluator._calculate_overall(
        {"count": 10, "valid_count": 2, "mean_score": 50.0, "scores": [50.0, 50.0]},
        {"count": 2, "valid_count": 2, "mean_score": 100.0, "scores": [100.0, 100.0]},
        {"count": 0, "valid_count": 0, "mean_score": 0.0, "scores": []},
    )
    assert overall["total_count"] == 12
    assert overall["valid_count"] == 4
    assert overall["overall_mean"] == 75.0


def test_iou_evaluator_handles_none_malformed_and_inverted_boxes():
    res = IoUEvaluator().evaluate(
        [
            {"id": "a", "response": None, "gt_answer": "[0.0, 0.0, 1.0, 1.0]"},
            {"id": "b", "response": "[1.2.3, 0.0, 1.0, 1.0]", "gt_answer": "[0.0, 0.0, 1.0, 1.0]"},
            {"id": "c", "response": "[0.8, 0.8, 0.2, 0.2]", "gt_answer": "[0.2, 0.2, 0.8, 0.8]"},
        ]
    )
    assert res["total_samples"] == 3
    assert res["valid_samples"] == 1
    assert res["failed_samples"] == 2
    assert res["average_iou"] == 1.0


def test_point_evaluator_handles_none_and_zero_valid():
    res = PointEvaluator().evaluate(
        [
            {"id": "a", "response": None, "gt_answer": "(0.5, 0.5)"},
            {"id": "b", "response": "no coords here", "gt_answer": "(0.5, 0.5)"},
        ]
    )
    assert res["total_samples"] == 2
    assert res["valid_samples"] == 0
    assert res["failed_samples"] == 2
    assert res["average_distance"] is None


def test_trajectory_evaluator_safe_parsing_zero_valid_and_long_frechet():
    # None and invalid/malicious strings must not crash or execute code
    res = TrajectoryEvaluator().evaluate(
        [
            {"id": "a", "response": None, "gt_answer": "[[0.0, 0.0], [1.0, 1.0]]"},
            {
                "id": "b",
                "response": "[[__import__('os').system('false'), 0.0]]",
                "gt_answer": "[[0.0, 0.0], [1.0, 1.0]]",
            },
        ]
    )
    assert res["total_samples"] == 2
    assert res["valid_samples"] == 0
    assert res["failed_samples"] == 2
    assert res["average_frechet"] is None
    assert res["average_hausdorff"] is None
    assert res["average_rmse"] is None

    # Iterative Fr茅chet distance handles long trajectories (> recursion limit)
    long_p = [(float(i) / 1200.0, 0.0) for i in range(1200)]
    long_q = [(float(i) / 1200.0, 0.5) for i in range(1200)]
    fd = TrajectoryEvaluator._discrete_frechet_distance(long_p, long_q)
    assert fd == pytest.approx(0.5)
