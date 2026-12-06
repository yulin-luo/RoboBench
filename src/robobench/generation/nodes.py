"""Data generation node scaffolding for the RoboBench pipeline.

These abstract interfaces document the benchmark construction stages. The
released Hugging Face dataset already contains the finalized questions, DAGs,
and system prompts, so running inference and evaluation does not require
executing these generation nodes.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class GenerationNode(ABC):
    """Base class for data generation nodes."""

    name: str = "base"

    @abstractmethod
    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the generation step.

        Args:
            inputs: Dictionary of input data

        Returns:
            Dictionary of output data
        """
        raise NotImplementedError


class MergeDataNode(GenerationNode):
    """Merge raw data sources (CSV metadata + planning JSONs).

    Input: Directory with images/, CSV file, planning JSON files
    Output: merged_planning.json + matched_data.csv
    """

    name = "merge_data"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge data from multiple sources."""
        raise NotImplementedError("MergeDataNode is a scaffolding placeholder.")


class GenerateExplicitQuestionsNode(GenerationNode):
    """Generate explicit planning questions (Q1/Q2/Q3).

    Input: merged_planning.json + matched_data.csv + template_planning.json
    Output: questions.json (explicit goals)
    """

    name = "generate_explicit_questions"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate explicit planning questions."""
        raise NotImplementedError("GenerateExplicitQuestionsNode is a scaffolding placeholder.")


class GenerateImplicitQuestionsNode(GenerationNode):
    """Generate implicit planning questions using an LLM.

    Input: merged_planning.json + images
    Output: implicit_instructions.json -> questions.json (implicit goals)
    """

    name = "generate_implicit_questions"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate implicit instruction questions."""
        raise NotImplementedError("GenerateImplicitQuestionsNode is a scaffolding placeholder.")


class GenerateRobotTypeQuestionsNode(GenerationNode):
    """Generate robot type classification questions.

    Input: matched_data.csv (per robot type) + template_qa.json
    Output: questions.json (robot type QA)
    """

    name = "generate_robot_type_questions"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate robot type questions."""
        raise NotImplementedError("GenerateRobotTypeQuestionsNode is a scaffolding placeholder.")


class GenerateViewTypeQuestionsNode(GenerationNode):
    """Generate camera view type classification questions.

    Input: image folders (folder names encode perspective)
    Output: questions.json (view type QA)
    """

    name = "generate_view_type_questions"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generate view type questions."""
        raise NotImplementedError("GenerateViewTypeQuestionsNode is a scaffolding placeholder.")


class TranslateToFunctionNode(GenerationNode):
    """Translate natural language steps to function calls.

    Input: questions.json + model responses
    Output: enriched planning data with function call annotations
    """

    name = "translate_to_function"

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Translate natural language to function calls."""
        raise NotImplementedError("TranslateToFunctionNode is a scaffolding placeholder.")


class GenerationPipeline:
    """Pipeline for composing GenerationNodes into a dataflow."""

    def __init__(self, nodes: Optional[List[GenerationNode]] = None):
        self.nodes = nodes or []

    def add_node(self, node: GenerationNode) -> "GenerationPipeline":
        self.nodes.append(node)
        return self

    def run(self, initial_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute all nodes in sequence."""
        data = initial_inputs.copy()
        for node in self.nodes:
            print(f"Running: {node.name}")
            try:
                outputs = node.run(data)
                data.update(outputs)
            except NotImplementedError as e:
                print(f"  Node not implemented: {e}")
                continue
        return data
