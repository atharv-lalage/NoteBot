from types import SimpleNamespace

import pytest
from google.genai import types
from google.genai.errors import ClientError, ServerError
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.generation import llm_client
from app.generation.llm_client import GeminiAPIError, GeminiClient


class FakeModel:
    def __init__(self) -> None:
        self.invoke_calls: list[tuple[list[object], dict[str, object]]] = []
        self.stream_calls: list[tuple[list[object], dict[str, object]]] = []
        self.invoke_response: object = SimpleNamespace(content="generated text")
        self.stream_chunks: list[object] = []

    def invoke(self, messages: list[object], **kwargs: object) -> object:
        self.invoke_calls.append((messages, kwargs))
        if isinstance(self.invoke_response, Exception):
            raise self.invoke_response
        return self.invoke_response

    def stream(self, messages: list[object], **kwargs: object):
        self.stream_calls.append((messages, kwargs))
        yield from self.stream_chunks


def build_client(monkeypatch: pytest.MonkeyPatch, model: FakeModel) -> dict[str, object]:
    constructor_args: dict[str, object] = {}
    monkeypatch.setattr(
        llm_client,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: (constructor_args.update(kwargs) or model),
    )
    monkeypatch.setattr(
        llm_client.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(
            models=SimpleNamespace(embed_content=lambda **_: "embedding")
        ),
    )
    return constructor_args


def test_generate_invokes_configured_model_with_system_and_human_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    constructor_args = build_client(monkeypatch, model)
    client = GeminiClient(api_key="test-api-key")
    response_schema = {
        "type": "OBJECT",
        "properties": {"answer": {"type": "STRING"}},
        "required": ["answer"],
    }

    response = client.generate(
        model=settings.chat_model,
        contents="human prompt",
        config=types.GenerateContentConfig(
            system_instruction="system prompt",
            response_mime_type="application/json",
            response_schema=response_schema,
        ),
    )

    assert constructor_args == {
        "model": settings.chat_model,
        "google_api_key": "test-api-key",
        "max_retries": 1,
    }
    messages = model.invoke_calls[0][0]
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "system prompt"
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "human prompt"
    assert model.invoke_calls[0][1] == {
        "response_mime_type": "application/json",
        "response_schema": response_schema,
    }
    assert response.text == "generated text"


def test_generate_extracts_text_from_structured_content_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    model.invoke_response = SimpleNamespace(
        content=[
            {"type": "text", "text": "first"},
            {"type": "image", "url": "not returned"},
            {"type": "text", "text": " second"},
        ]
    )
    build_client(monkeypatch, model)
    client = GeminiClient(api_key="test-api-key")

    response = client.generate(contents="prompt")

    assert response.text == "first second"


def test_stream_yields_only_text_chunks_without_buffering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    model.stream_chunks = [
        SimpleNamespace(content="first"),
        SimpleNamespace(
            content=[
                {"type": "text", "text": " second"},
                {"type": "image", "url": "not returned"},
            ]
        ),
    ]
    build_client(monkeypatch, model)
    client = GeminiClient(api_key="test-api-key")
    tokens = client.stream(
        contents="human prompt",
        config=types.GenerateContentConfig(system_instruction="system prompt"),
    )

    assert next(tokens).text == "first"
    assert len(model.stream_calls) == 1
    assert next(tokens).text == " second"
    with pytest.raises(StopIteration):
        next(tokens)
    messages = model.stream_calls[0][0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_stream_does_not_retry_after_emitting_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PartialFailureModel(FakeModel):
        def stream(self, messages: list[object], **kwargs: object):
            self.stream_calls.append((messages, kwargs))
            yield SimpleNamespace(content="partial")
            raise ServerError(503, {"error": {"message": "stream interrupted"}})

    model = PartialFailureModel()
    build_client(monkeypatch, model)
    client = GeminiClient(api_key="test-api-key")
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    tokens = client.stream(contents="prompt")

    assert next(tokens).text == "partial"
    with pytest.raises(GeminiAPIError, match="temporarily unavailable"):
        next(tokens)
    assert len(model.stream_calls) == 1


def test_missing_model_is_reported_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    model.invoke_response = ClientError(
        404, {"error": {"message": "model is not available"}}
    )
    build_client(monkeypatch, model)
    client = GeminiClient(api_key="test-api-key")
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)

    with pytest.raises(GeminiAPIError, match="Check CHAT_MODEL"):
        client.generate(contents="prompt")

    assert len(model.invoke_calls) == settings.max_retries


def test_embeddings_still_use_google_genai_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedded: list[dict[str, object]] = []
    sdk_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: embedded.append(kwargs) or "embedding result"
        )
    )
    monkeypatch.setattr(llm_client.genai, "Client", lambda **_: sdk_client)
    monkeypatch.setattr(
        llm_client,
        "ChatGoogleGenerativeAI",
        lambda **_: SimpleNamespace(),
    )
    client = GeminiClient(api_key="test-api-key")

    result = client.embed_content(model="gemini-embedding-001", contents=["notes"])

    assert result == "embedding result"
    assert embedded == [
        {"model": "gemini-embedding-001", "contents": ["notes"]}
    ]
