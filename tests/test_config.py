from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from robobench.config import BenchmarkConfig


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("paths", "middle_file_dir", "data/extra"),
        ("paths", "old_prefix", "/old/root"),
    ],
)
def test_removed_path_fields_are_rejected(config_data, section, field, value):
    invalid = deepcopy(config_data)
    invalid[section][field] = value

    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(invalid)


def test_removed_dimension_prompt_field_is_rejected(config_data):
    invalid = deepcopy(config_data)
    invalid["dimensions"]["perception_reasoning"]["system_prompt_key"] = "perception"

    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(invalid)


def test_from_yaml_expands_tilde_before_resolving_relative(config_data, tmp_path):
    cfg = deepcopy(config_data)
    cfg["paths"]["data_root"] = "~/robobench_data"
    cfg["paths"]["results_root"] = "relative_results"
    cfg_path = tmp_path / "benchmark.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    loaded = BenchmarkConfig.from_yaml(cfg_path)

    assert Path(loaded.paths.data_root) == Path.home() / "robobench_data"
    assert Path(loaded.paths.results_root) == (tmp_path / "relative_results").resolve()


def test_from_yaml_missing_env_var_raises_clear_error(config_data, tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOBENCH_MISSING_VAR_XYZ", raising=False)
    cfg = deepcopy(config_data)
    cfg["api"]["api_key"] = "${ROBOBENCH_MISSING_VAR_XYZ}"
    cfg_path = tmp_path / "benchmark.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="ROBOBENCH_MISSING_VAR_XYZ"):
        BenchmarkConfig.from_yaml(cfg_path)


def test_from_yaml_optional_env_sections_allows_missing_judge_keys(
    config_data, tmp_path, monkeypatch
):
    monkeypatch.delenv("ROBOBENCH_UNSET_KEY", raising=False)
    monkeypatch.delenv("ROBOBENCH_UNSET_JUDGE_KEY", raising=False)
    cfg = deepcopy(config_data)
    cfg["api"]["api_key"] = "${ROBOBENCH_UNSET_KEY}"
    cfg["evaluation"]["api"]["api_key"] = "${ROBOBENCH_UNSET_JUDGE_KEY}"
    cfg_path = tmp_path / "benchmark.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    loaded = BenchmarkConfig.from_yaml(cfg_path, optional_env_sections=("api", "evaluation"))
    assert loaded.api.api_key == "${ROBOBENCH_UNSET_KEY}"
    assert loaded.api.anthropic_native_images is False


def test_anthropic_native_images_flag(config_data):
    cfg = deepcopy(config_data)
    default_loaded = BenchmarkConfig.model_validate(cfg)
    assert default_loaded.api.anthropic_native_images is False

    cfg["api"]["anthropic_native_images"] = True
    enabled_loaded = BenchmarkConfig.model_validate(cfg)
    assert enabled_loaded.api.anthropic_native_images is True
