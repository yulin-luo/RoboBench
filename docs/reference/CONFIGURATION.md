# Benchmark configuration

Copy [the benchmark configuration template](../../config/benchmark.example.yaml) to `config/benchmark.yaml`. See the [run guide](../guides/QUICKSTART.md) for environment variables and inference commands.

## API Settings

| Field | Description |
| --- | --- |
| `api.base_url` | OpenAI-compatible endpoint for the model being evaluated |
| `api.api_key` | API key for the model endpoint, usually supplied as `${ROBOBENCH_API_KEY}` |
| `api.extra_body` | Optional dictionary of provider-specific extra request body parameters (e.g. vLLM `chat_template_kwargs`) |
| `api.max_tokens` | Maximum tokens to generate (`null` uses provider default; required for Anthropic models) |
| `api.api_max_concurrent` | Request-level API concurrency |
| `api.task_timeout` | Per-request timeout in seconds |
| `api.retry_attempts` | Maximum retry attempts for transient failures (including timeouts, HTTP 429, and 5xx) |
| `api.retry_backoff` | Exponential backoff settings (`multiplier`, `min`, `max` seconds) |
| `api.anthropic_native_images` | Optional boolean (default `false`). Keep `false` for standard OpenAI-compatible endpoints (OpenAI, OpenRouter, LiteLLM, vLLM). Set `true` only if a proxy forwards Anthropic payloads verbatim and requires Anthropic-native `type: "image"` blocks for Claude models |
| `evaluation.planning.eval_model` | Model used to judge Planning Q1/Q2/Q3 responses |
| `evaluation.api` | Independent OpenAI-compatible API configuration (same fields as `api`) for Planning judging and optional MCQ answer normalization |

## Model Selection

Set `provider` to `"openai"`, `"anthropic"`, `"google"`, or `"local_hf"` (for local Hugging Face Transformers inference via `pip install -e ".[local]"`):

```yaml
models:
  - name: "gpt-5.4"
    provider: "openai"
    vision: true
  - name: "Qwen/Qwen3-VL-8B-Instruct"
    provider: "local_hf"
    vision: true

text_only_variants:
  - name: "gpt-5.4"
    suffix: "text_only"
```

## Dimension Selection

```yaml
dimensions:
  perception_reasoning:
    enabled: true
    eval_type: "multi_choice"
    subtasks:
      - static_attribute
      - spatial_relation
```

## Paths

Tilde (`~`) paths are expanded, and relative paths are resolved relative to the configuration file directory.

| Field | Description |
| --- | --- |
| `paths.data_root` | Local RoboBench dataset directory containing `system_prompt.json`, released `questions.json` files, and images |
| `paths.results_root` | Model outputs and evaluated scores |
| `paths.cache_dir` | Checkpoints and temporary files |
