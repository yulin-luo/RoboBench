"""Point coordinate evaluator for affordance reasoning tasks.

Evaluates model predictions for single-point tasks by comparing
predicted (x, y) coordinates against ground truth using Euclidean distance.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseEvaluator, register_evaluator

_NUM = r"-?(?:\d+\.?\d*|\.\d+)"


@register_evaluator("point")
class PointEvaluator(BaseEvaluator):
    """Evaluator for single-point coordinate predictions."""

    name = "point"

    def evaluate(
        self, results: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Evaluate point predictions.

        Args:
            results: List of result dicts with 'response' and 'gt_answer'
            config: Optional config (not used for point eval)

        Returns:
            Dictionary with distances and statistics
        """
        distances: List[float] = []
        details = []

        for item in results:
            if not item or not isinstance(item, dict):
                continue

            response = item.get("response") or ""
            gt_answer = item.get("gt_answer") or ""
            if not isinstance(response, str):
                response = str(response)
            if not isinstance(gt_answer, str):
                gt_answer = str(gt_answer)

            pred_point = self._extract_point(response)
            gt_point = self._parse_gt_point(gt_answer)

            if pred_point and gt_point:
                dist = self._euclidean_distance(pred_point, gt_point)
                distances.append(dist)
                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "pred": pred_point,
                        "gt": gt_point,
                        "distance": dist,
                    }
                )
            else:
                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "pred": pred_point,
                        "gt": gt_point,
                        "distance": None,
                        "error": "Failed to extract point",
                    }
                )

        avg_distance = round(sum(distances) / len(distances), 4) if distances else None
        total = len(results)
        valid = len(distances)

        return {
            "total": total,
            "valid": valid,
            "total_samples": total,
            "valid_samples": valid,
            "failed_samples": total - valid,
            "average_distance": avg_distance,
            "distances": distances,
            "details": details,
        }

    @staticmethod
    def _extract_point(response: str) -> Optional[Tuple[float, float]]:
        """Extract (x, y) coordinates from model response."""
        if not response:
            return None
        patterns = [
            rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*\)",
            rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]",
        ]
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    return float(match.group(1)), float(match.group(2))
                except ValueError:
                    continue
        return None

    @staticmethod
    def _parse_gt_point(gt_answer: str) -> Optional[Tuple[float, float]]:
        """Parse ground truth answer string into coordinates."""
        return PointEvaluator._extract_point(gt_answer)

    @staticmethod
    def _euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Compute Euclidean distance between two points."""
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
