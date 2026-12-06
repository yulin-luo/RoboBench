from types import SimpleNamespace

import pytest

from robobench.evaluation.multi_choice import MultiChoiceEvaluator


def evaluator_config(api, normalize_with_gpt=False):
    return {
        "gpt_model": "judge-model",
        "normalize_with_gpt": normalize_with_gpt,
        "api": api,
    }


def test_structured_answer_tag_is_scored_without_answer_word_pollution(benchmark_config):
    results = [
        {
            "request_id": "sample-1",
            "response": "<think>Reasoning mentions A and B.</think><answer>C</answer>",
            "gt_answer": "C",
        }
    ]

    scores = MultiChoiceEvaluator().evaluate(
        results,
        evaluator_config(benchmark_config.evaluation.api),
    )

    assert scores["correct"] == 1
    assert scores["accuracy"] == 1.0


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("(A)", "A"),
        ("**B**", "B"),
        ("Answer: C", "C"),
        ("Final Answer: (D).", "D"),
        ("**Answer**: A", "A"),
    ],
)
def test_common_formatted_answers_match_without_gpt(benchmark_config, response, expected):
    results = [{"request_id": "s1", "response": response, "gt_answer": expected}]
    scores = MultiChoiceEvaluator().evaluate(
        results,
        evaluator_config(benchmark_config.evaluation.api, normalize_with_gpt=False),
    )
    assert scores["correct"] == 1


def test_empty_response_counts_as_incorrect(benchmark_config):
    results = [
        {
            "request_id": "sample-1",
            "response": None,
            "gt_answer": "D",
        }
    ]

    scores = MultiChoiceEvaluator().evaluate(
        results,
        evaluator_config(benchmark_config.evaluation.api),
    )

    assert scores["total_questions"] == 1
    assert scores["correct"] == 0


def test_ambiguous_response_requires_explicit_normalization(benchmark_config):
    results = [
        {
            "request_id": "sample-1",
            "response": "I considered A, but the final answer is C.",
            "gt_answer": "C",
        }
    ]

    with pytest.raises(ValueError, match="normalize_with_gpt=true"):
        MultiChoiceEvaluator().evaluate(
            results,
            evaluator_config(benchmark_config.evaluation.api),
        )


def test_normalize_with_gpt_retries_transient_error_and_guards_none_content(monkeypatch):
    evaluator = MultiChoiceEvaluator()
    evaluator.gpt_model = "judge-model"
    evaluator.normalize_with_gpt = True

    calls = {"n": 0}

    def create_flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("transient timeout")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" B "))]
        )

    evaluator.judge_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_flaky))
    )
    monkeypatch.setattr("robobench.evaluation.multi_choice.time.sleep", lambda _: None)

    assert evaluator._normalize_with_gpt("some prose") == "B"
    assert calls["n"] == 2

    # Content None should raise a clear ValueError, not AttributeError
    evaluator.judge_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
                )
            )
        )
    )
    with pytest.raises(ValueError, match="empty multiple-choice answer"):
        evaluator._normalize_with_gpt("some prose")
