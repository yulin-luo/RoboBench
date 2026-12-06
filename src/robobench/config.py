"""Configuration management for RoboBench.

Loads and validates benchmark.yaml using Pydantic models.
Supports environment variable substitution (e.g., ${ROBOBENCH_API_KEY}).
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, field_validator


class StrictConfigModel(BaseModel):
    """Reject unknown configuration fields."""

    model_config = ConfigDict(extra="forbid")


def _substitute_env_vars(value: Any, *, strict: bool = True) -> Any:
    """Recursively substitute ${VAR} patterns with environment variables."""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replacer(match):
            var_name = match.group(1)
            if var_name in os.environ:
                return os.environ[var_name]
            if not strict:
                return match.group(0)
            raise ValueError(
                f"Missing required environment variable '{var_name}' referenced in configuration. "
                f"Set {var_name} in your environment before running this command."
            )

        return pattern.sub(replacer, value)
    if isinstance(value, dict):
        return {k: _substitute_env_vars(v, strict=strict) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env_vars(item, strict=strict) for item in value]
    return value


class RetryBackoffConfig(StrictConfigModel):
    """API retry backoff configuration."""

    multiplier: float
    min: float
    max: float


class APIConfig(StrictConfigModel):
    """API calling configuration."""

    base_url: str
    api_key: str
    extra_body: Dict[str, Any]
    max_tokens: Optional[int]
    api_max_concurrent: int
    task_timeout: int
    retry_attempts: int
    retry_backoff: RetryBackoffConfig
    anthropic_native_images: bool = False


class ModelConfig(StrictConfigModel):
    """Model configuration."""

    name: str
    provider: str
    vision: bool


class RunConfig(StrictConfigModel):
    """Run configuration for repeat experiments."""

    num_repeats: int
    seed_strategy: Literal["incremental", "fixed", "random"]
    skip_existing: bool


class PathConfig(StrictConfigModel):
    """Path configuration."""

    data_root: str
    results_root: str
    cache_dir: str

    @field_validator("data_root", "results_root", "cache_dir")
    @classmethod
    def _resolve_path(cls, v: str) -> str:
        return os.path.expanduser(v)


class DimensionConfig(StrictConfigModel):
    """Configuration for a single evaluation dimension."""

    enabled: bool
    eval_type: Literal["multi_choice", "planning", "point", "iou", "trajectory"]
    subtasks: List[str]


class PlanningEvalConfig(StrictConfigModel):
    """Planning evaluation-specific configuration."""

    eval_model: str


class MultiChoiceEvalConfig(StrictConfigModel):
    """Multi-choice evaluation-specific configuration."""

    normalize_with_gpt: bool
    gpt_model: str


class EvaluationConfig(StrictConfigModel):
    """Evaluation configuration."""

    api: APIConfig
    planning: PlanningEvalConfig
    multi_choice: MultiChoiceEvalConfig


class OutputConfig(StrictConfigModel):
    """Output configuration."""

    save_raw_responses: bool
    report_formats: List[str]
    per_task_breakdown: bool


class BenchmarkConfig(StrictConfigModel):
    """Top-level benchmark configuration."""

    api: APIConfig
    models: List[ModelConfig]
    text_only_variants: List[Dict[str, str]]
    runs: RunConfig
    paths: PathConfig
    dimensions: Dict[str, DimensionConfig]
    evaluation: EvaluationConfig
    output: OutputConfig

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        optional_env_sections: Iterable[str] = (),
    ) -> "BenchmarkConfig":
        """Load configuration from a YAML file with env var substitution.

        Relative paths in 'paths' are resolved relative to the config file directory.
        Top-level sections listed in ``optional_env_sections`` keep unresolved
        ``${VAR}`` placeholders instead of raising when those variables are unset
        (useful for offline commands such as ``inspect-data``).
        """
        config_path = Path(path).resolve()
        config_dir = config_path.parent

        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        optional_sections = set(optional_env_sections)
        if isinstance(raw, dict):
            substituted = {
                k: _substitute_env_vars(v, strict=(k not in optional_sections))
                for k, v in raw.items()
            }
        else:
            substituted = _substitute_env_vars(raw, strict=True)

        # Expand ~ and resolve relative paths in 'paths' section
        if isinstance(substituted, dict) and isinstance(substituted.get("paths"), dict):
            for key in ["data_root", "results_root", "cache_dir"]:
                val = substituted["paths"].get(key)
                if isinstance(val, str):
                    expanded = os.path.expanduser(val)
                    if not Path(expanded).is_absolute():
                        substituted["paths"][key] = str((config_dir / expanded).resolve())
                    else:
                        substituted["paths"][key] = expanded

        return cls.model_validate(substituted)

    def get_enabled_dimensions(self) -> Dict[str, DimensionConfig]:
        """Return only enabled dimensions."""
        return {k: v for k, v in self.dimensions.items() if v.enabled}

    def get_model_names(self) -> List[str]:
        """Return list of model names to evaluate."""
        return [m.name for m in self.models]

    def get_seed(self, run_id: int) -> int:
        """Compute seed for a given run."""
        if self.runs.seed_strategy == "incremental":
            return run_id
        if self.runs.seed_strategy == "fixed":
            return 42
        # random: will be set at runtime
        return run_id
