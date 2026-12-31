"""IoU (Intersection over Union) evaluator for bounding box tasks.

Evaluates bounding box predictions using IoU metrics,
including average IoU and pass rates at thresholds.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseEvaluator, register_evaluator

_NUM = r"-?(?:\d+\.?\d*|\.\d+)"


@register_evaluator("iou")
class IoUEvaluator(BaseEvaluator):
    """Evaluator for bounding box predictions using IoU."""

    name = "iou"

    def evaluate(
        self, results: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Evaluate bounding box predictions.

        Args:
            results: List of result dicts with 'response' and 'gt_answer'
            config: Optional config with 'thresholds' (default [0.5, 0.75, 0.9])

        Returns:
            Dictionary with IoU metrics
        """
        thresholds = [0.5, 0.75, 0.9]
        if config:
            thresholds = config.get("thresholds", thresholds)

        ious: List[float] = []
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

            pred_box = self._extract_bbox(response)
            gt_box = self._extract_bbox(gt_answer)

            if pred_box and gt_box:
                iou = self._calculate_iou(pred_box, gt_box)
                ious.append(iou)
                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "pred": pred_box,
                        "gt": gt_box,
                        "iou": round(iou, 4),
                    }
                )
            else:
                details.append(
                    {
                        "id": item.get("id", item.get("request_id", "")),
                        "pred": pred_box,
                        "gt": gt_box,
                        "iou": 0.0,
                        "error": "Failed to extract bbox",
                    }
                )

        avg_iou = sum(ious) / len(ious) if ious else 0.0

        # Calculate pass rates at thresholds
        pass_rates = {}
        for t in thresholds:
            passed = sum(1 for iou in ious if iou >= t)
            pass_rates[f"iou@{t}"] = round(passed / len(ious), 4) if ious else 0.0

        total = len(results)
        valid = len(ious)
        return {
            "total": total,
            "valid": valid,
            "total_samples": total,
            "valid_samples": valid,
            "failed_samples": total - valid,
            "average_iou": round(avg_iou, 4),
            "pass_rates": pass_rates,
            "ious": ious,
            "details": details,
        }

    @staticmethod
    def _extract_bbox(text: str) -> Optional[Tuple[float, float, float, float]]:
        """Extract [x1, y1, x2, y2] bounding box from text."""
        if not text:
            return None
        patterns = [
            rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]",
            rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    return (
                        float(match.group(1)),
                        float(match.group(2)),
                        float(match.group(3)),
                        float(match.group(4)),
                    )
                except ValueError:
                    continue
        return None

    @staticmethod
    def _calculate_iou(
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float],
    ) -> float:
        """Calculate IoU between two bounding boxes (normalizing inverted coords)."""
        x1_a, y1_a, x1_b, y1_b = box1
        x2_a, y2_a, x2_b, y2_b = box2

        x1_min, x1_max = min(x1_a, x1_b), max(x1_a, x1_b)
        y1_min, y1_max = min(y1_a, y1_b), max(y1_a, y1_b)
        x2_min, x2_max = min(x2_a, x2_b), max(x2_a, x2_b)
        y2_min, y2_max = min(y2_a, y2_b), max(y2_a, y2_b)

        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)

        inter_width = max(0.0, xi_max - xi_min)
        inter_height = max(0.0, yi_max - yi_min)
        inter_area = inter_width * inter_height

        # Union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area

        if union_area == 0:
            return 0.0
        return inter_area / union_area
