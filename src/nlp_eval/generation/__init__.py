"""Candidate generation and self-generated test synthesis package."""

from nlp_eval.generation.extract import (
    ExtractionOutcome,
    extract_and_sanitize_python,
    extract_and_validate_self_tests,
)
from nlp_eval.generation.prompts import (
    PROMPT_TEMPLATE_VERSION,
    build_code_messages,
    build_self_test_messages,
)
from nlp_eval.generation.runner import run_generate, run_generate_tests, select_pilot_subset

__all__ = [
    "ExtractionOutcome",
    "PROMPT_TEMPLATE_VERSION",
    "build_code_messages",
    "build_self_test_messages",
    "extract_and_sanitize_python",
    "extract_and_validate_self_tests",
    "run_generate",
    "run_generate_tests",
    "select_pilot_subset",
]
