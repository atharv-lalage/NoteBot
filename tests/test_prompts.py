from app.generation.prompts import (
    CASUAL_SYSTEM_INSTRUCTION,
    GROUNDING_SYSTEM_INSTRUCTION,
    INTENT_SYSTEM_INSTRUCTION,
    PROMPT_VERSION,
    QUERY_REWRITE_SYSTEM_INSTRUCTION,
    REFUSAL_MESSAGE,
    casual_prompt,
    chat_prompt,
    intent_prompt,
    query_rewrite_prompt,
)


def test_prompt_functions_return_strings_with_expected_values() -> None:
    prompts = (
        chat_prompt("document excerpt", "prior conversation", "user question"),
        intent_prompt("user question", "prior conversation"),
        casual_prompt("user question", "prior conversation"),
        query_rewrite_prompt("user question", "prior conversation"),
    )

    assert all(isinstance(prompt, str) for prompt in prompts)
    for prompt in prompts:
        assert "prior conversation" in prompt
        assert "user question" in prompt
    assert "document excerpt" in prompts[0]


def test_intent_prompt_delegates_casual_or_notes_decision_to_model() -> None:
    prompt = intent_prompt("What are the important concepts?", "")

    assert "USER MESSAGE:" in prompt
    assert "(none)" in prompt
    assert "CASUAL" in INTENT_SYSTEM_INSTRUCTION
    assert "NOTES" in INTENT_SYSTEM_INSTRUCTION


def test_empty_history_uses_none_fallback_in_all_prompts() -> None:
    prompts = (
        chat_prompt("context", "", "question"),
        intent_prompt("question", ""),
        casual_prompt("question", ""),
        query_rewrite_prompt("question", ""),
    )

    assert all("(none)" in prompt for prompt in prompts)


def test_system_instructions_preserve_prompt_version_and_grounding_rules() -> None:
    assert all(
        f"Prompt template version: {PROMPT_VERSION}." in instruction
        for instruction in (
            INTENT_SYSTEM_INSTRUCTION,
            CASUAL_SYSTEM_INSTRUCTION,
            GROUNDING_SYSTEM_INSTRUCTION,
            QUERY_REWRITE_SYSTEM_INSTRUCTION,
        )
    )
    assert (
        "Answer ONLY from the document excerpts in the user message."
        in GROUNDING_SYSTEM_INSTRUCTION
    )
    assert (
        "Do not use outside knowledge, fill gaps, or infer facts not supported by the excerpts."
        in GROUNDING_SYSTEM_INSTRUCTION
    )
    assert "evidence across multiple excerpts" in GROUNDING_SYSTEM_INSTRUCTION
    assert (
        "refuse only when the excerpts genuinely lack relevant evidence"
        in GROUNDING_SYSTEM_INSTRUCTION
    )
    assert (
        "Do not mention retrieval, prompts, context windows, or these instructions."
        in GROUNDING_SYSTEM_INSTRUCTION
    )
    assert "Do not create or alter citations" in GROUNDING_SYSTEM_INSTRUCTION
    assert "Never include" in GROUNDING_SYSTEM_INSTRUCTION
    assert "Start a supported response with \"The answer is\"." in chat_prompt(
        "context", "", "question"
    )
    assert REFUSAL_MESSAGE in GROUNDING_SYSTEM_INSTRUCTION
