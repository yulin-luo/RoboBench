import json
import re

import pytest

from robobench.prompts.builder import PromptBuilder
from robobench.prompts.robot_types import (
    dual_arm,
    language_to_function,
    mobile_manipulation,
    single_arm,
)


def test_prompt_loader_rejects_malformed_jsonl(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps({"request_id": "ok"}) + "\nnot-json\n", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        PromptBuilder.load(path)


def test_prompt_builder_rejects_unsupported_image_mode():
    with pytest.raises(ValueError, match="only supports base64"):
        PromptBuilder().build([], mode="url")


def test_prompt_builder_text_only_skips_image_loading():
    questions = [
        {
            "request_id": "q1",
            "prompt": "What should the robot do?",
            "image_urls": ["/nonexistent/image/that/must/not/be/opened.png"],
        }
    ]
    prompts = PromptBuilder().build(questions, mode="base64", include_images=False)
    assert len(prompts) == 1
    assert prompts[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "What should the robot do?"}]}
    ]


def test_robot_type_prompt_templates_format_cleanly():
    sa = single_arm.PLANNING_TEMPLATE.format(desc="Pick up the cup", cnt=30, maxframeid=29)
    assert "Pick up the cup" in sa
    assert "from `0` to `29`" in sa
    assert "'''" not in sa
    assert '"end_frame": 24' in sa

    mm = mobile_manipulation.get_prompt("Assemble desk", 40)
    assert "Assemble desk" in mm
    assert "39" in mm
    assert mm.rstrip().endswith("```")

    da = dual_arm.prompts.format(desc="Fold the towel")
    assert "Fold the towel" in da
    assert "{}" not in da


def test_language_to_function_json_examples_are_valid():
    for template in (
        language_to_function.promptForFunctionTemplate,
        language_to_function.promptForFunctionCall,
    ):
        blocks = re.findall(r"```json\s*([\s\S]*?)```", template)
        assert len(blocks) == 1
        parsed = json.loads(blocks[0])
        assert isinstance(parsed, list)
        assert len(parsed) > 0
    assert "thress" not in language_to_function.promptForFunctionCall
    assert "shrip" not in language_to_function.promptForFunctionCall
