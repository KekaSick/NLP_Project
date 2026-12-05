"""Versioned prompt templates for code generation and self-test synthesis.

ADR-0002 INVARIANT: Reads strictly from SelectionTaskView; never imports held-out data.
"""

from nlp_eval.datasets.selection import SelectionTaskView

PROMPT_TEMPLATE_VERSION = "v1.1"

_SYSTEM_CODE = (
    f"[{PROMPT_TEMPLATE_VERSION}] You are an expert Python programmer. "
    "Return a complete, self-contained Python solution inside a single ```python``` code block. "
    "Write concise, directly executable code only: do not include step-by-step reasoning, "
    "derivations, trace walkthroughs, or lengthy explanatory comments or docstrings."
)

_SYSTEM_SELF_TESTS_PY = (
    f"[{PROMPT_TEMPLATE_VERSION}] You are an expert Python test engineer. "
    "Given only the problem specification, write 5 diverse, self-contained `assert` statements "
    "testing normal and edge cases inside a ```python``` code block. "
    "Do not redefine the target function."
)

_SYSTEM_SELF_TESTS_IO = (
    f"[{PROMPT_TEMPLATE_VERSION}] You are an expert competitive programming test engineer. "
    "Given only the problem specification, return a JSON array of 5 objects "
    '[{"input": "...", "output": "..."}] covering normal and edge cases inside a ```json``` block.'
)


def build_code_messages(task: SelectionTaskView) -> list[dict[str, str]]:
    """Build deterministic chat messages for code generation from SelectionTaskView."""
    if task.execution_mode == "stdin_stdout":
        user_content = (
            "Solve the following competitive programming problem in Python 3. "
            "Read from standard input (stdin) and write to standard output (stdout).\n\n"
            f"{task.prompt}"
        )
    elif task.benchmark == "livecodebench":
        starter_block = (
            f"\n\nUse this exact starter code / signature:\n```python\n{task.starter_code}\n```"
            if task.starter_code.strip()
            else ""
        )
        user_content = (
            "Solve the following Python 3 programming problem by completing the required "
            f"function/class signature.{starter_block}\n\n{task.prompt}"
        )
    elif task.benchmark == "bigcodebench_hard" and task.variant == "instruct":
        starter_hint = f"\n\nRequired signature/imports:\n```python\n{task.starter_code}\n```" if (
            task.starter_code.strip()
        ) else ""
        user_content = (
            f"Implement the Python function `{task.entry_point or 'task_func'}` "
            f"satisfying this specification:{starter_hint}\n\n{task.prompt}"
        )
    else:
        user_content = (
            "Complete the following Python function specification. "
            "Include all necessary imports and the complete function definition.\n\n"
            f"```python\n{task.prompt}\n```"
        )
    return [
        {"role": "system", "content": _SYSTEM_CODE},
        {"role": "user", "content": user_content},
    ]


def build_self_test_messages(
    task: SelectionTaskView,
    *,
    attempt_idx: int,
) -> list[dict[str, str]]:
    """Build deterministic chat messages for synthesizing Self-Generated Tests."""
    focus = (
        "Focus on core functional behavior and standard inputs."
        if attempt_idx == 0
        else "Focus on boundary conditions, empty/minimal inputs, and subtle edge cases."
    )
    if task.execution_mode == "stdin_stdout":
        return [
            {"role": "system", "content": _SYSTEM_SELF_TESTS_IO},
            {
                "role": "user",
                "content": (
                    f"{focus}\nGenerate 5 distinct stdin/stdout test cases as a JSON array.\n\n"
                    f"{task.prompt}"
                ),
            },
        ]
    fn_name = task.entry_point or "task_func"
    return [
        {"role": "system", "content": _SYSTEM_SELF_TESTS_PY},
        {
            "role": "user",
            "content": (
                f"{focus}\nWrite 5 independent `assert` statements calling `{fn_name}(...)` "
                "using only literal inputs and expected outputs.\n\n"
                f"{task.prompt}"
            ),
        },
    ]
