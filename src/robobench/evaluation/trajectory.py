"""Trajectory evaluator for multi-point trajectory tasks.

Evaluates trajectory predictions using:
- Discrete Fr茅chet distance
- Hausdorff distance
- RMSE (Root Mean Square Error)
"""

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseEvaluator, register_evaluator

_NUM = r"-?(?:\d+\.?\d*|\.\d+)"


@register_evaluator("trajectory")
class TrajectoryEvaluator(BaseEvaluator):
    """Evaluator for trajectory predictions."""

    name = "trajectory"

    def evaluate(
        self, results: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Evaluate trajectory predictions.

        Args:
            results: List of result dicts with 'response' and 'gt_answer'
            config: Optional config

        Returns:
            Dictionary with trajectory metrics
        """
        frechet_distances: List[float] = []
        hausdorff_distances: List[float] = []
        rmses: List[float] = []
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

            pred_points = self._extract_points(response)
            gt_points = self._extract_points(gt_answer)

            if pred_points and gt_points:
                fd = self._discrete_frechet_distance(pred_points, gt_points)
                hd = self._hausdorff_distance(pred_points, gt_points)
                rmse = self._root_mean_square_error(pred_points, gt_points)

                frechet_distances.append(fd)
                hausdorff_distances.append(hd)
                rmses.append(rmse)

                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "pred_points": len(pred_points),
                        "gt_points": len(gt_points),
                        "frechet": round(fd, 4),
                        "hausdorff": round(hd, 4),
                        "rmse": round(rmse, 4),
                    }
                )
            else:
                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "error": "Failed to extract trajectory points",
                    }
                )

        total = len(results)
        valid = len(frechet_distances)
        return {
            "total": total,
            "valid": valid,
            "total_samples": total,
            "valid_samples": valid,
            "failed_samples": total - valid,
            "average_frechet": (
                round(sum(frechet_distances) / valid, 4) if valid else None
            ),
            "average_hausdorff": (
                round(sum(hausdorff_distances) / valid, 4) if valid else None
            ),
            "average_rmse": round(sum(rmses) / valid, 4) if valid else None,
            "details": details,
        }

    @staticmethod
    def _extract_points(text: str) -> Optional[List[Tuple[float, float]]]:
        """Extract list of [x, y] points from text safely (no eval)."""
        if not text:
            return None
        match = re.search(
            rf"\[\s*(\[\s*{_NUM}\s*,\s*{_NUM}\s*\]\s*,?\s*)+\]",
            text,
        )
        if match:
            try:
                points = ast.literal_eval(match.group(0))
                if isinstance(points, (list, tuple)) and points:
                    parsed: List[Tuple[float, float]] = []
                    for p in points:
                        if isinstance(p, (list, tuple)) and len(p) == 2:
                            parsed.append((float(p[0]), float(p[1])))
                    if parsed:
                        return parsed
            except (SyntaxError, ValueError, TypeError):
                pass

        # Fallback: find all individual (x, y) pairs
        pairs = re.findall(rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*\)", text)
        if pairs:
            try:
                return [(float(p[0]), float(p[1])) for p in pairs]
            except ValueError:
                return None

        return None

    @staticmethod
    def _discrete_frechet_distance(
        P: List[Tuple[float, float]], Q: List[Tuple[float, float]]
    ) -> float:
        """Compute discrete Fr茅chet distance iteratively (safe for long trajectories)."""
        n, m = len(P), len(Q)
        if n == 0 or m == 0:
            return float("inf")

        ca = [[0.0] * m for _ in range(n)]
        for i in range(n):
            px, py = P[i]
            for j in range(m):
                qx, qy = Q[j]
                d = ((px - qx) ** 2 + (py - qy) ** 2) ** 0.5
                if i == 0 and j == 0:
                    ca[i][j] = d
                elif i > 0 and j == 0:
                    ca[i][j] = max(ca[i - 1][0], d)
                elif i == 0 and j > 0:
                    ca[i][j] = max(ca[0][j - 1], d)
                else:
                    ca[i][j] = max(min(ca[i - 1][j], ca[i - 1][j - 1], ca[i][j - 1]), d)

        return ca[n - 1][m - 1]

    @staticmethod
    def _hausdorff_distance(
        P: List[Tuple[float, float]], Q: List[Tuple[float, float]]
    ) -> float:
        """Compute symmetric Hausdorff distance."""

        def _directed_hausdorff(
            A: List[Tuple[float, float]], B: List[Tuple[float, float]]
        ) -> float:
            max_min_dist = 0.0
            for a in A:
                min_dist = min(
                    ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for b in B
                )
                max_min_dist = max(max_min_dist, min_dist)
            return max_min_dist

        return max(_directed_hausdorff(P, Q), _directed_hausdorff(Q, P))

    @staticmethod
    def _root_mean_square_error(
        P: List[Tuple[float, float]], Q: List[Tuple[float, float]]
    ) -> float:
        """Compute RMSE between corresponding points."""
        n = min(len(P), len(Q))
        if n == 0:
            return float("inf")

        squared_errors = [
            (P[i][0] - Q[i][0]) ** 2 + (P[i][1] - Q[i][1]) ** 2 for i in range(n)
        ]
        return (sum(squared_errors) / n) ** 0.5
