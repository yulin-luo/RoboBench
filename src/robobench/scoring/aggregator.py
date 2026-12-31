"""Score aggregation and multi-run averaging for RoboBench.

Aggregates results across multiple runs, computing mean, std,
and per-task (and per-model) statistics for reliable benchmarking.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RunResult:
    """Result from a single benchmark run."""

    run_id: str
    seed: int
    scores: Dict[str, float]


class RunAggregator:
    """Aggregates scores across multiple benchmark runs.

    Supports both flat per-task dicts (``{task_key: score_or_eval_dict}``)
    and nested per-model dicts (``{model_name: {task_key: score_or_eval_dict}}``).

    Score normalization:
    - Planning ``overall.overall_mean`` is already on a 0-100 scale.
    - MCQ ``accuracy``, IoU ``average_iou``, and ``point_accuracy`` in ``[0, 1]``
      are scaled to 0-100 for consistency across dimensions.
    - Distance metrics (``average_distance``, ``average_frechet``) are kept as-is.
    """

    def __init__(self):
        self.runs: List[RunResult] = []

    def add_run(self, run_id: str, seed: int, scores: Dict[str, float]) -> None:
        """Add a single run's scores."""
        self.runs.append(RunResult(run_id=run_id, seed=seed, scores=scores))

    @staticmethod
    def _is_numeric(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def extract_score(cls, value: Any) -> Optional[float]:
        """Extract a scalar score from a number or an evaluator output dict."""
        if cls._is_numeric(value):
            return float(value)
        if not isinstance(value, dict):
            return None

        # Planning evaluator: overall.overall_mean (0-100)
        overall = value.get("overall")
        if isinstance(overall, dict) and cls._is_numeric(overall.get("overall_mean")):
            return float(overall["overall_mean"])

        # Multiple-choice evaluator: accuracy (0-1 -> 0-100)
        if cls._is_numeric(value.get("accuracy")):
            acc = float(value["accuracy"])
            return acc * 100.0 if 0.0 <= acc <= 1.0 else acc

        # IoU evaluator: average_iou (0-1 -> 0-100)
        if cls._is_numeric(value.get("average_iou")):
            iou = float(value["average_iou"])
            return iou * 100.0 if 0.0 <= iou <= 1.0 else iou

        # Point evaluator: point_accuracy (0-1 -> 0-100) or average_distance
        if cls._is_numeric(value.get("point_accuracy")):
            pa = float(value["point_accuracy"])
            return pa * 100.0 if 0.0 <= pa <= 1.0 else pa
        if cls._is_numeric(value.get("average_distance")):
            return float(value["average_distance"])

        # Trajectory evaluator: average_frechet
        if cls._is_numeric(value.get("average_frechet")):
            return float(value["average_frechet"])

        # Generic fallback
        if cls._is_numeric(value.get("score")):
            return float(value["score"])

        return None

    @classmethod
    def _is_nested_model_mapping(cls, all_scores: List[Dict[str, Any]]) -> bool:
        """Detect whether runs are keyed as {model_name: {task_key: result}}."""
        saw_mapping = False
        for run_scores in all_scores:
            if not isinstance(run_scores, dict):
                continue
            for val in run_scores.values():
                if cls.extract_score(val) is not None:
                    return False
                if isinstance(val, dict) and val:
                    saw_mapping = True
                    if not any(cls.extract_score(sub) is not None for sub in val.values()):
                        return False
        return saw_mapping

    def _aggregate_flat(self, all_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        all_task_ids = set()
        for run_scores in all_scores:
            if isinstance(run_scores, dict):
                all_task_ids.update(run_scores.keys())

        aggregated: Dict[str, Any] = {}
        for task_id in sorted(all_task_ids):
            scores = []
            for run_scores in all_scores:
                if isinstance(run_scores, dict) and task_id in run_scores:
                    extracted = self.extract_score(run_scores[task_id])
                    if extracted is not None:
                        scores.append(extracted)

            if scores:
                aggregated[task_id] = {
                    "scores_per_run": scores,
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "min": float(np.min(scores)),
                    "max": float(np.max(scores)),
                    "num_runs": len(scores),
                }

        return aggregated

    def aggregate(self, all_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate scores from multiple runs.

        Args:
            all_scores: List of score dictionaries, one per run. Each dict may be
                either ``{task_key: score_or_eval_dict}`` or nested
                ``{model_name: {task_key: score_or_eval_dict}}``.

        Returns:
            Dictionary with per-task (or per-model -> per-task) aggregated statistics.
        """
        if self._is_nested_model_mapping(all_scores):
            model_names = set()
            for run_scores in all_scores:
                if isinstance(run_scores, dict):
                    model_names.update(run_scores.keys())

            by_model: Dict[str, Any] = {}
            for model_name in sorted(model_names):
                model_runs = [
                    run_scores[model_name]
                    for run_scores in all_scores
                    if isinstance(run_scores, dict) and isinstance(run_scores.get(model_name), dict)
                ]
                model_agg = self._aggregate_flat(model_runs)
                if model_agg:
                    by_model[model_name] = model_agg
            return by_model

        return self._aggregate_flat(all_scores)

    @staticmethod
    def _is_aggregated_by_model(aggregated: Dict[str, Any]) -> bool:
        if not aggregated:
            return False
        first_val = next(iter(aggregated.values()))
        return isinstance(first_val, dict) and "mean" not in first_val

    def _compute_flat_statistics(self, aggregated: Dict[str, Any]) -> Dict[str, Any]:
        all_means = [v["mean"] for v in aggregated.values() if isinstance(v, dict) and "mean" in v]

        if not all_means:
            return {"overall_mean": 0.0, "overall_std": 0.0, "num_tasks": 0}

        return {
            "overall_mean": float(np.mean(all_means)),
            "overall_std": float(np.std(all_means)),
            "num_tasks": len(all_means),
            "per_task": {
                k: {"mean": v["mean"], "std": v["std"]}
                for k, v in aggregated.items()
                if isinstance(v, dict) and "mean" in v
            },
        }

    def compute_statistics(self, aggregated: Dict[str, Any]) -> Dict[str, Any]:
        """Compute overall statistics from aggregated scores.

        Args:
            aggregated: Output from aggregate()

        Returns:
            Dictionary with overall mean, std, and per-task (or per-model) breakdown.
        """
        if self._is_aggregated_by_model(aggregated):
            return {
                "by_model": {
                    model_name: self._compute_flat_statistics(task_stats)
                    for model_name, task_stats in aggregated.items()
                }
            }
        return self._compute_flat_statistics(aggregated)

    def compute_variance_breakdown(self, aggregated: Dict[str, Any]) -> Dict[str, float]:
        """Compute variance breakdown to identify unstable tasks.

        Returns tasks sorted by standard deviation (highest first).
        """
        if self._is_aggregated_by_model(aggregated):
            variances = {
                f"{model_name}/{task_id}": stats["std"]
                for model_name, tasks in aggregated.items()
                for task_id, stats in tasks.items()
                if isinstance(stats, dict) and "std" in stats
            }
        else:
            variances = {
                task_id: stats["std"]
                for task_id, stats in aggregated.items()
                if isinstance(stats, dict) and "std" in stats
            }
        return dict(sorted(variances.items(), key=lambda x: x[1], reverse=True))
