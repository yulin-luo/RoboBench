import asyncio
import importlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from robobench.inference.checkpoint import CheckpointManager
from robobench.inference.local_hf_client import LocalHFAsyncClient
from robobench.pipeline.context import RunContext
from robobench.pipeline.node import BuildPromptsNode, PipelineNode, RunInferenceNode


@pytest.fixture
def client_module(monkeypatch):
    """Import robobench.inference.client, stubbing openai/tenacity only if absent."""
    try:
        import openai  # noqa: F401
        import tenacity  # noqa: F401
    except ImportError:
        fake_openai = ModuleType("openai")

        class _BaseAPIError(Exception):
            pass

        class APIStatusError(_BaseAPIError):
            def __init__(self, status_code=500):
                super().__init__(f"HTTP {status_code}")
                self.status_code = status_code

        fake_openai.APIConnectionError = type("APIConnectionError", (_BaseAPIError,), {})
        fake_openai.APIStatusError = APIStatusError
        fake_openai.APITimeoutError = type("APITimeoutError", (_BaseAPIError,), {})
        fake_openai.InternalServerError = type("InternalServerError", (_BaseAPIError,), {})
        fake_openai.RateLimitError = type("RateLimitError", (_BaseAPIError,), {})
        fake_openai.AsyncOpenAI = object

        fake_tenacity = ModuleType("tenacity")

        class AsyncRetrying:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            async def __call__(self, fn, *args, **kwargs):
                return await fn(*args, **kwargs)

        fake_tenacity.AsyncRetrying = AsyncRetrying
        fake_tenacity.retry_if_exception = lambda pred: pred
        fake_tenacity.stop_after_attempt = lambda n: n
        fake_tenacity.wait_exponential = lambda **kw: kw

        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        monkeypatch.setitem(sys.modules, "tenacity", fake_tenacity)
        sys.modules.pop("robobench.inference.client", None)

    return importlib.import_module("robobench.inference.client")


def test_anthropic_native_images_gated_by_config(benchmark_config, client_module):
    AsyncModelClient = client_module.AsyncModelClient
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        }
    ]

    # Default False: preserve standard OpenAI image_url even for Claude
    benchmark_config.api.anthropic_native_images = False
    client_default = AsyncModelClient(benchmark_config.api)
    adapted_default = client_default._adapt_messages_for_model(messages, "claude-sonnet-4-6")
    assert adapted_default[0]["content"][1]["type"] == "image_url"

    # Opt-in True: rewrite to Anthropic-native image block for Claude, but not OpenAI
    benchmark_config.api.anthropic_native_images = True
    client_native = AsyncModelClient(benchmark_config.api)
    adapted_claude = client_native._adapt_messages_for_model(messages, "claude-sonnet-4-6")
    assert adapted_claude[0]["content"][1]["type"] == "image"
    assert adapted_claude[0]["content"][1]["source"]["type"] == "base64"

    adapted_openai = client_native._adapt_messages_for_model(messages, "gpt-5.4")
    assert adapted_openai[0]["content"][1]["type"] == "image_url"


def test_should_retry_includes_timeout_errors(client_module):
    _should_retry_api_error = client_module._should_retry_api_error
    assert _should_retry_api_error(asyncio.TimeoutError()) is True
    assert _should_retry_api_error(TimeoutError()) is True
    assert _should_retry_api_error(ValueError("bad input")) is False


def test_async_client_reuses_single_client_and_saves_temp_results(
    benchmark_config, tmp_path, monkeypatch, client_module
):
    AsyncModelClient = client_module.AsyncModelClient
    created_clients = []

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            created_clients.append(self)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create),
            )

        async def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(client_module, "AsyncOpenAI", FakeAsyncOpenAI)

    client = AsyncModelClient(benchmark_config.api)
    prompts = [
        {"request_id": f"r{i}", "messages": [{"role": "user", "content": "hi"}]}
        for i in range(3)
    ]
    save_prefix = str(tmp_path / "nested" / "batch")
    results = asyncio.run(client.run_batch(prompts, model="gpt-5.4", save_path=save_prefix))

    assert len(created_clients) == 1
    assert [r["id"] for r in results] == ["r0", "r1", "r2"]
    assert all(r["response"] == "OK" for r in results)
    temp_file = tmp_path / "nested" / "batch_temp_result.json"
    assert temp_file.is_file()
    assert len(json.loads(temp_file.read_text(encoding="utf-8"))) == 3


def test_local_hf_async_client_resume_ignores_stale_checkpoint_ids(tmp_path):
    ckpt = CheckpointManager(tmp_path / "ckpt.json")
    ckpt.save(
        [
            {"id": "stale_old_id", "response": "old"},
            {"id": "req_1", "response": "cached_1"},
        ]
    )

    client = LocalHFAsyncClient(model_id="dummy/model")
    client._client = SimpleNamespace(generate=lambda messages, max_new_tokens=512: "fresh_2")

    prompts = [
        {"request_id": "req_1", "messages": [{"role": "user", "content": "q1"}]},
        {"request_id": "req_2", "messages": [{"role": "user", "content": "q2"}]},
    ]
    results = asyncio.run(client.run_batch(prompts, model="dummy/model", checkpoint=ckpt))

    assert results[0]["response"] == "cached_1"
    assert results[1]["response"] == "fresh_2"


def test_pipeline_node_defaults_and_build_prompts_node_namespacing(benchmark_config, tmp_path):
    class MinimalNode(PipelineNode):
        name = "minimal"

        def run(self, inputs):
            return {}

    ctx = RunContext(run_id="r0", config=benchmark_config)
    node = MinimalNode(ctx)
    node.validate_inputs({})  # Must not fail with TypeError on Field object

    bp = BuildPromptsNode(ctx)
    q = [
        {
            "request_id": "id1",
            "prompt": "hello",
            "image_urls": ["/missing/file.png"],
        }
    ]
    out1 = bp.run(
        {"questions": q, "vision": False, "dimension": "dim1", "subtask": "sub_a"}
    )
    out2 = bp.run(
        {"questions": q, "vision": False, "dimension": "dim1", "subtask": "sub_b"}
    )
    assert out1["prompts"] != out2["prompts"]
    assert "prompts_dim1_sub_a_text_only.jsonl" in out1["prompts"]
    assert "prompts_dim1_sub_b_text_only.jsonl" in out2["prompts"]


def test_run_inference_node_routes_local_hf_provider(benchmark_config, tmp_path, monkeypatch):
    benchmark_config.models[0].name = "Qwen/Qwen3-VL-8B-Instruct"
    benchmark_config.models[0].provider = "local_hf"
    ctx = RunContext(run_id="hf_run", config=benchmark_config)

    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        json.dumps(
            {
                "request_id": "q1",
                "messages": [{"role": "user", "content": "hi"}],
                "raw_question": {
                    "gt_answer": "A",
                    "task_type": ["2_perception_reasoning", "tool_usage"],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    called = {}

    class FakeLocalHFAsyncClient:
        def __init__(self, model_id, **kwargs):
            called["model_id"] = model_id

        async def run_batch(self, prompts, model, **kwargs):
            called["batch_len"] = len(prompts)
            return [{"id": p["request_id"], "response": "A", "model": model} for p in prompts]

    monkeypatch.setattr(
        "robobench.inference.local_hf_client.LocalHFAsyncClient",
        FakeLocalHFAsyncClient,
    )

    node = RunInferenceNode(ctx)
    out = node.run(
        {
            "prompts": str(prompts_file),
            "model_name": "Qwen/Qwen3-VL-8B-Instruct",
            "vision": True,
            "dimension": "perception_reasoning",
            "subtask": "tool_usage",
        }
    )
    assert called == {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "batch_len": 1}
    assert out["valid_count"] == 1
