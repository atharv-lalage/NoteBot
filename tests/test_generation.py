from types import SimpleNamespace

from app.generation.answer_service import AnswerService
from app.generation.prompts import (
    GROUNDING_SYSTEM_INSTRUCTION,
    REFUSAL_MESSAGE,
    chat_prompt,
    format_context,
)
from app.schemas import SearchResult


class FakeClient:
    def __init__(self, text: str = "rewritten query") -> None:
        self.text = text
        self.generate_calls: list[dict[str, object]] = []

    def generate(self, **kwargs: object) -> SimpleNamespace:
        self.generate_calls.append(kwargs)
        return SimpleNamespace(text=self.text)

    def stream(self, **kwargs: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(text="The answer is supported.")]


def source() -> SearchResult:
    return SearchResult(
        text="Operating systems manage computer resources.",
        score=0.91,
        chunk_id="doc-page_12-chunk_0",
        page_number=12,
        document_name="Operating Systems",
        citation="Operating Systems, page 12",
    )


def test_empty_retrieval_returns_exact_refusal() -> None:
    answer = AnswerService(FakeClient()).answer("Who wrote this?", [])

    assert answer.content == REFUSAL_MESSAGE
    assert answer.sources == []


def test_grounded_prompt_separates_document_content() -> None:
    prompt = chat_prompt(
        format_context([source()]),
        "USER: Explain operating systems.",
        "What do operating systems manage?",
    )

    assert "DOCUMENT EXCERPTS" in prompt
    assert "Operating systems manage computer resources." in prompt
    assert "USER: Explain operating systems." in prompt
    assert "What do operating systems manage?" in prompt
    assert "doc-page_12-chunk_0" not in prompt
    assert "Never include" in GROUNDING_SYSTEM_INSTRUCTION
    assert "The answer is" in prompt
    assert REFUSAL_MESSAGE in GROUNDING_SYSTEM_INSTRUCTION


def test_query_rewriting_uses_conversation_history() -> None:
    answer_service = AnswerService(FakeClient("what does the second concept mean?"))

    assert answer_service.rewrite_query("What does the second one mean?", "USER: Explain two concepts.") == (
        "what does the second concept mean?"
    )


def test_standalone_follow_up_does_not_make_a_rewrite_call() -> None:
    client = FakeClient()
    answer_service = AnswerService(client)

    assert answer_service.rewrite_query(
        "Explain TCP retransmission.", "USER: Explain IP addressing."
    ) == "Explain TCP retransmission."
    assert client.generate_calls == []


def test_obvious_contextual_follow_up_is_rewritten() -> None:
    client = FakeClient("what does TCP retransmission do?")
    answer_service = AnswerService(client)

    assert answer_service.rewrite_query(
        "What does it do?", "USER: Explain TCP retransmission."
    ) == "what does TCP retransmission do?"
    assert len(client.generate_calls) == 1


def test_intent_detection_is_local_and_defaults_to_notes() -> None:
    client = FakeClient()
    answer_service = AnswerService(client)

    assert answer_service.classify_intent("Thanks!") == "CASUAL"
    assert answer_service.classify_intent("Good morning.") == "CASUAL"
    assert answer_service.classify_intent("Hi, how are you?") == "CASUAL"
    assert answer_service.classify_intent(
        "Thanks, can you explain TCP?"
    ) == "NOTES"
    assert answer_service.classify_intent(
        "Hi, can you explain TCP?"
    ) == "NOTES"
    assert answer_service.classify_intent(
        "What is TCP?"
    ) == "NOTES"
    assert client.generate_calls == []
