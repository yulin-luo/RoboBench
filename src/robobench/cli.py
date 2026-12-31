"""Command-line interface for RoboBench.

Entry points:
    robobench inspect-data -- Validate released questions and image files
    robobench inference    -- Run model inference
    robobench evaluate     -- Run evaluation on results
    robobench pipeline     -- Run full benchmark pipeline
    robobench report       -- Generate summary reports from evaluated results
"""

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from robobench.config import BenchmarkConfig
from robobench.pipeline.context import RunContext
from robobench.pipeline.executor import PipelineExecutor
from robobench.pipeline.node import (
    AggregateScoresNode,
    BuildPromptsNode,
    EvaluateNode,
    LoadDatasetNode,
    RunInferenceNode,
)
from robobench.scoring.aggregator import RunAggregator

logger = logging.getLogger("robobench")


def _load_config(
    args,
    *,
    optional_env_sections: Iterable[str] = (),
) -> BenchmarkConfig:
    config_path = args.config
    if not Path(config_path).exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    return BenchmarkConfig.from_yaml(
        config_path,
        optional_env_sections=optional_env_sections,
    )


def _safe_label(value: str) -> str:
    return value.replace("/", "_").replace("-", "_")


def _raw_path_matches_dimension(raw_path: Path, dimension: str) -> bool:
    task_label = raw_path.parent.name
    safe_dim = _safe_label(dimension)
    return task_label == safe_dim or task_label.startswith(f"{safe_dim}_")


def _raw_path_matches_subtask(raw_path: Path, dimension: str, subtask: str | None) -> bool:
    if subtask is None:
        return True
    return raw_path.parent.name == _safe_label(f"{dimension}_{subtask}")


def _raw_path_matches_model(raw_path: Path, models: list[str]) -> bool:
    if not models:
        return True
    if len(raw_path.parents) < 2:
        return False
    model_label = raw_path.parent.parent.name
    return model_label in {_safe_label(model) for model in models}


def _raw_path_matches_run(raw_path: Path, results_dir: Path, run_id: str | None) -> bool:
    if run_id is None:
        return True
    if not raw_path.is_relative_to(results_dir):
        return False
    relative = raw_path.relative_to(results_dir)
    return bool(relative.parts) and relative.parts[0] == run_id


def _select_dimensions(config: BenchmarkConfig, requested: list[str] | None):
    dimensions = config.get_enabled_dimensions()
    if requested is None:
        return dimensions
    unknown = sorted(set(requested) - set(dimensions))
    if unknown:
        raise ValueError(f"Unknown or disabled dimensions: {', '.join(unknown)}")
    return {name: dimensions[name] for name in requested}


def _select_models(config: BenchmarkConfig, requested: list[str] | None) -> list[str]:
    models = config.get_model_names()
    if requested is None:
        return models
    unknown = sorted(set(requested) - set(models))
    if unknown:
        raise ValueError(f"Models are not configured: {', '.join(unknown)}")
    return requested


def _select_subtasks(dimension: str, configured: list[str], requested: str | None) -> list[str]:
    if requested is None:
        return configured
    if requested not in configured:
        raise ValueError(f"Unknown subtask '{requested}' for dimension '{dimension}'")
    return [requested]


def cmd_inspect_data(args):
    """Validate released questions, prompts, and image paths."""
    from robobench.data.dataset import RoboBenchDataset

    config = _load_config(args, optional_env_sections=("api", "evaluation"))
    dimensions = _select_dimensions(config, args.dimension)
    if args.subtask is not None and len(dimensions) != 1:
        raise ValueError("--subtask requires exactly one --dimension")

    dataset = RoboBenchDataset(config.paths.data_root)
    total_questions = 0
    total_images = 0
    total_duplicates = 0
    global_ids: Counter[str] = Counter()
    print(f"Dataset root: {config.paths.data_root}")

    for dimension, dimension_config in dimensions.items():
        subtasks = _select_subtasks(dimension, dimension_config.subtasks, args.subtask)
        for subtask in subtasks:
            questions = dataset.load_questions(dimension, subtask)
            image_paths = [Path(path) for question in questions for path in question["image_urls"]]
            if not args.metadata_only:
                missing_images = [path for path in image_paths if not path.is_file()]
                if missing_images:
                    raise FileNotFoundError(
                        f"Missing {len(missing_images)} images for {dimension}/{subtask}; "
                        f"first missing path: {missing_images[0]}"
                    )
            subtask_ids = Counter(q["request_id"] for q in questions)
            subtask_dups = {uid: count for uid, count in subtask_ids.items() if count > 1}
            global_ids.update(subtask_ids)
            dup_note = ""
            if subtask_dups:
                dup_extra = sum(c - 1 for c in subtask_dups.values())
                total_duplicates += dup_extra
                dup_note = f" [WARNING: {len(subtask_dups)} duplicate unique_id(s)]"
                logger.warning(
                    "Duplicate unique_id(s) in %s/%s: %s",
                    dimension,
                    subtask,
                    sorted(subtask_dups)[:5],
                )
            print(
                f"  {dimension}/{subtask}: "
                f"questions={len(questions)} images={len(image_paths)}{dup_note}"
            )
            total_questions += len(questions)
            total_images += len(image_paths)

    cross_dups = sum(c - 1 for c in global_ids.values() if c > 1)
    summary = f"Validated: questions={total_questions} images={total_images}"
    if cross_dups:
        summary += f" duplicate_ids={cross_dups}"
        if total_duplicates != cross_dups:
            logger.warning(
                "Found %d duplicate unique_id occurrences across inspected subtasks",
                cross_dups,
            )
    print(summary)


def cmd_inference(args):
    """Run inference for specified models and dimensions."""
    config = _load_config(args, optional_env_sections=("evaluation",))
    run_id = args.run_id
    context = RunContext(run_id=run_id, config=config, seed=config.get_seed(0))

    dimensions = _select_dimensions(config, args.dimension)
    models = _select_models(config, args.model)
    if args.subtask is not None and len(dimensions) != 1:
        raise ValueError("--subtask requires exactly one --dimension")

    task_count = sum(
        len(_select_subtasks(dim_name, dim_config.subtasks, args.subtask))
        for dim_name, dim_config in dimensions.items()
    )
    print(f"Inference: {len(models)} models x {task_count} subtasks")

    for dim_name, dim_config in dimensions.items():
        subtasks = _select_subtasks(dim_name, dim_config.subtasks, args.subtask)
        for subtask in subtasks:
            for model_name in models:
                print(f"\n{'=' * 60}")
                print(f"Dimension: {dim_name} | Subtask: {subtask} | Model: {model_name}")
                print(f"{'=' * 60}")

                executor = PipelineExecutor(context)
                executor.add_node(LoadDatasetNode)
                executor.add_node(BuildPromptsNode)
                executor.add_node(RunInferenceNode)

                initial = {
                    "dimension": dim_name,
                    "subtask": subtask,
                    "model_name": model_name,
                    "vision": not args.text_only,
                    "max_samples": args.max_samples,
                }
                executor.run(initial)


def cmd_evaluate(args):
    """Run evaluation on existing results."""
    config = _load_config(args, optional_env_sections=("api",))
    dimensions = _select_dimensions(config, args.dimension)
    if args.subtask is not None and len(dimensions) != 1:
        raise ValueError("--subtask requires exactly one --dimension")

    for dim_name, dim_config in dimensions.items():
        _select_subtasks(dim_name, dim_config.subtasks, args.subtask)
        print(f"\nEvaluating: {dim_name} ({dim_config.eval_type})")

        eval_type = dim_config.eval_type
        # Find result files for this dimension.
        results_dir = Path(config.paths.results_root)
        raw_paths = [
            path
            for path in sorted(results_dir.rglob("raw.json"))
            if _raw_path_matches_dimension(path, dim_name)
            and _raw_path_matches_subtask(path, dim_name, args.subtask)
            and _raw_path_matches_model(path, args.model or [])
            and _raw_path_matches_run(path, results_dir, args.run_id)
        ]
        if not raw_paths:
            print(f"  No raw.json files found for {dim_name} under {results_dir}")

        for raw_path in raw_paths:
            print(f"  Evaluating file: {raw_path}")

            context = RunContext(run_id="eval", config=config)
            executor = PipelineExecutor(context)
            executor.add_node(EvaluateNode)

            inputs = {
                "raw_responses": str(raw_path),
                "eval_type": eval_type,
            }
            executor.run(inputs)


def _collect_run_scores(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Collect evaluated.json files under a run directory keyed by model -> task."""
    scores: Dict[str, Dict[str, Any]] = {}
    for eval_file in sorted(run_dir.rglob("evaluated.json")):
        with open(eval_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        task_label = eval_file.parent.name
        model_label = eval_file.parent.parent.name
        scores.setdefault(model_label, {})[task_label] = data
    return scores


def cmd_pipeline(args):
    """Run full benchmark pipeline end-to-end."""
    optional_sections = ("api", "evaluation") if args.dry_run else ()
    config = _load_config(args, optional_env_sections=optional_sections)
    repeats = args.repeats if args.repeats is not None else config.runs.num_repeats

    dimensions = _select_dimensions(config, getattr(args, "dimension", None))
    models = _select_models(config, getattr(args, "model", None))
    if args.subtask is not None and len(dimensions) != 1:
        raise ValueError("--subtask requires exactly one --dimension")
    for dim_name, dim_config in dimensions.items():
        _select_subtasks(dim_name, dim_config.subtasks, args.subtask)

    if args.dry_run:
        executor = PipelineExecutor(RunContext(run_id="dry_run", config=config))
        executor.add_node(LoadDatasetNode)
        executor.add_node(BuildPromptsNode)
        executor.add_node(RunInferenceNode)
        executor.add_node(EvaluateNode)
        if repeats > 1:
            executor.add_node(AggregateScoresNode)
        print("Pipeline graph:")
        for node_name in executor.dry_run():
            print(f"  - {node_name}")
        return

    print(f"Running full pipeline with {repeats} repeats")

    for run_idx in range(repeats):
        run_id = f"run_{run_idx}"
        seed = config.get_seed(run_idx)
        context = RunContext(run_id=run_id, config=config, seed=seed)

        print(f"\n{'=' * 60}")
        print(f"Run {run_idx + 1}/{repeats}: {run_id} (seed={seed})")
        print(f"{'=' * 60}")

        for dim_name, dim_config in dimensions.items():
            subtasks = _select_subtasks(dim_name, dim_config.subtasks, args.subtask)
            for subtask in subtasks:
                for model_name in models:
                    print(f"\n[{dim_name}] [{subtask}] [{model_name}]")

                    executor = PipelineExecutor(context)
                    executor.add_node(LoadDatasetNode)
                    executor.add_node(BuildPromptsNode)
                    executor.add_node(RunInferenceNode)
                    executor.add_node(EvaluateNode)

                    eval_type = dim_config.eval_type

                    initial = {
                        "dimension": dim_name,
                        "subtask": subtask,
                        "model_name": model_name,
                        "vision": True,
                        "eval_type": eval_type,
                        "max_samples": args.max_samples,
                    }
                    executor.run(initial)

    # Aggregate scores across runs
    if repeats > 1:
        print(f"\n{'=' * 60}")
        print("Aggregating scores across runs...")
        print(f"{'=' * 60}")

        context = RunContext(run_id="aggregate", config=config)
        executor = PipelineExecutor(context)
        executor.add_node(AggregateScoresNode)

        run_scores = []
        for run_idx in range(repeats):
            run_dir = Path(config.paths.results_root) / f"run_{run_idx}"
            if run_dir.exists():
                run_scores.append(_collect_run_scores(run_dir))

        executor.run({"run_scores": run_scores})


def cmd_report(args):
    """Generate summary reports from evaluated.json files under results_root."""
    config = _load_config(args, optional_env_sections=("api", "evaluation"))
    results_root = Path(config.paths.results_root)
    output_dir = Path(args.output)

    eval_files = sorted(results_root.rglob("evaluated.json")) if results_root.exists() else []
    if not eval_files:
        print(f"No evaluated.json files found under {results_root}.")
        print("Run 'robobench evaluate' or 'robobench pipeline' before generating reports.")
        return

    rows: List[Dict[str, Any]] = []
    runs_by_id: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for eval_file in eval_files:
        rel = eval_file.relative_to(results_root)
        parts = rel.parts
        # Expected layout: <run_id>/<model>/<dimension>_<subtask>/evaluated.json
        if len(parts) >= 4:
            run_id, model_label, task_label = parts[0], parts[1], parts[2]
        elif len(parts) == 3:
            run_id, model_label, task_label = "default", parts[0], parts[1]
        else:
            run_id, model_label, task_label = "default", "unknown", eval_file.parent.name

        with open(eval_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        score = RunAggregator.extract_score(data)
        rows.append(
            {
                "run_id": run_id,
                "model": model_label,
                "task": task_label,
                "score": round(score, 4) if score is not None else None,
                "path": str(eval_file),
            }
        )
        runs_by_id.setdefault(run_id, {}).setdefault(model_label, {})[task_label] = data

    aggregator = RunAggregator()
    aggregated = aggregator.aggregate(list(runs_by_id.values()))
    statistics = aggregator.compute_statistics(aggregated)

    output_dir.mkdir(parents=True, exist_ok=True)
    formats = set(config.output.report_formats or ["json"])

    written = []
    if "json" in formats:
        json_path = output_dir / "summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {"rows": rows, "aggregated": aggregated, "statistics": statistics},
                f,
                ensure_ascii=False,
                indent=2,
            )
        written.append(str(json_path))

    if "csv" in formats:
        csv_path = output_dir / "summary.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "model", "task", "score", "path"])
            writer.writeheader()
            writer.writerows(rows)
        written.append(str(csv_path))

    if "markdown" in formats:
        md_path = output_dir / "summary.md"
        lines = [
            "# RoboBench Evaluation Summary",
            "",
            "| Run | Model | Task | Score |",
            "| --- | --- | --- | ---: |",
        ]
        for row in rows:
            score_str = f"{row['score']:.2f}" if row["score"] is not None else "N/A"
            lines.append(f"| {row['run_id']} | {row['model']} | {row['task']} | {score_str} |")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(md_path))

    print(f"Found {len(rows)} evaluated result file(s) under {results_root}.")
    for path in written:
        print(f"  Wrote report: {path}")


def main():
    parser = argparse.ArgumentParser(
        prog="robobench",
        description="RoboBench: A comprehensive benchmark for evaluating MLLMs as embodied brains",
    )
    parser.add_argument(
        "--config",
        default="config/benchmark.yaml",
        help="Path to benchmark configuration YAML file",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    p_inspect = subparsers.add_parser(
        "inspect-data", help="Validate released questions and image files"
    )
    p_inspect.add_argument("--dimension", nargs="+", help="Specific dimensions to inspect")
    p_inspect.add_argument("--subtask", help="Specific subtask to inspect")
    p_inspect.add_argument(
        "--metadata-only",
        action="store_true",
        help="Validate question metadata without checking downloaded image files",
    )

    # inference command
    p_inference = subparsers.add_parser("inference", help="Run model inference")
    p_inference.add_argument("--model", nargs="+", help="Specific models to run")
    p_inference.add_argument("--dimension", nargs="+", help="Specific dimensions to run")
    p_inference.add_argument("--subtask", help="Specific configured subtask to run")
    p_inference.add_argument(
        "--max-samples",
        type=int,
        help="Maximum number of questions to load per selected subtask",
    )
    p_inference.add_argument("--run-id", default="run_0", help="Run identifier")
    p_inference.add_argument(
        "--text-only", action="store_true", help="Run without vision (text-only ablation)"
    )

    # evaluate command
    p_evaluate = subparsers.add_parser("evaluate", help="Evaluate model responses")
    p_evaluate.add_argument("--dimension", nargs="+", help="Specific dimensions to evaluate")
    p_evaluate.add_argument("--subtask", help="Specific configured subtask to evaluate")
    p_evaluate.add_argument("--model", nargs="+", help="Specific models to evaluate")
    p_evaluate.add_argument("--run-id", help="Specific run identifier to evaluate")

    # pipeline command
    p_pipeline = subparsers.add_parser("pipeline", help="Run full benchmark pipeline")
    p_pipeline.add_argument("--model", nargs="+", help="Specific models to run")
    p_pipeline.add_argument("--dimension", nargs="+", help="Specific dimensions to run")
    p_pipeline.add_argument(
        "--repeats", type=int, help="Number of repeated runs (overrides config)"
    )
    p_pipeline.add_argument("--subtask", help="Specific configured subtask to run")
    p_pipeline.add_argument(
        "--max-samples",
        type=int,
        help="Maximum number of questions to load per selected subtask",
    )
    p_pipeline.add_argument(
        "--dry-run", action="store_true", help="Show pipeline graph without executing"
    )

    # report command
    p_report = subparsers.add_parser("report", help="Generate reports")
    p_report.add_argument("--output", "-o", default=".", help="Output directory for reports")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "inspect-data":
        cmd_inspect_data(args)
    elif args.command == "inference":
        cmd_inference(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "pipeline":
        cmd_pipeline(args)
    elif args.command == "report":
        cmd_report(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
