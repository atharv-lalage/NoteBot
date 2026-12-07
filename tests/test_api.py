import asyncio
from types import SimpleNamespace

from fastapi.responses import StreamingResponse

from app.api import _unique_sources
from app import api
from app.api import ChatRequest
from app.schemas import SearchResult


class FakeSession:
    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def get(self, *_args: object) -> SimpleNamespace:
        return SimpleNamespace(id="assistant-message-id")

    def commit(self) -> None:
        return None


class FakeRepository:
    def __init__(self) -> None:
        self.conversation = SimpleNamespace(
            id="conversation-id",
            document_id="document-id",
            document_version_id="pinned-version-id",
        )
        self.conversation_lookups = 0
        self.added_messages: list[tuple[str, str, str]] = []
        self.updated_messages: list[tuple[str, str]] = []
        self.chunk_text_requests: list[tuple[str, int | None]] = []
        self.persisted_sources: list[tuple[list[SearchResult], int]] = []

    def get_conversation(self, conversation_id: str) -> SimpleNamespace:
        self.conversation_lookups += 1
        assert conversation_id == self.conversation.id
        return self.conversation

    def get_version(self, version_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            id=version_id,
            document_id=self.conversation.document_id,
        )

    def get_ready(self, version_id: str) -> SimpleNamespace:
        assert version_id == self.conversation.document_version_id
        return SimpleNamespace(version_number=3)

    def get_conversation_history(self, conversation_id: str) -> str:
        assert conversation_id == self.conversation.id
        return "USER: Earlier topic."

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        status: str,
        conversation_record: object = None,
        document_version: int = 1,
    ) -> SimpleNamespace:
        _ = conversation_id, conversation_record, document_version
        self.added_messages.append((role, content, status))
        return SimpleNamespace(id=f"{role}-message-id")

    def update_message(
        self, _message_id: str, *, content: str, status: str
    ) -> None:
        self.updated_messages.append((content, status))

    def add_message_sources(
        self, _message: object, sources: list[SearchResult], document_version: int
    ) -> None:
        self.persisted_sources.append((sources, document_version))

    def get_chunk_texts(
        self, version_id: str, *, limit: int | None = None
    ) -> list[str]:
        self.chunk_text_requests.append((version_id, limit))
        return ["[Document page 1]\nNotes."]


class FakeClient:
    def __init__(
        self,
        text: str = "The answer is supported.",
        rewritten_query: str = "TCP retransmission",
    ) -> None:
        self.text = text
        self.rewritten_query = rewritten_query
        self.stream_calls: list[dict[str, object]] = []
        self.generate_calls: list[dict[str, object]] = []

    def stream(self, **kwargs: object) -> list[SimpleNamespace]:
        self.stream_calls.append(kwargs)
        return [SimpleNamespace(text=self.text)]

    def generate(self, **kwargs: object) -> SimpleNamespace:
        self.generate_calls.append(kwargs)
        return SimpleNamespace(text=self.rewritten_query)


async def _read_response(response: StreamingResponse) -> str:
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    return "".join(chunks)


def test_unique_sources_collapses_chunks_from_same_page() -> None:
    sources = [
        SearchResult(
            text="first",
            score=0.95,
            chunk_id="doc-page_9-chunk_0",
            document_id="doc",
            document_name="Notes",
            page_number=9,
            citation="Notes, page 9",
        ),
        SearchResult(
            text="second",
            score=0.90,
            chunk_id="doc-page_9-chunk_1",
            document_id="doc",
            document_name="Notes",
            page_number=9,
            citation="Notes, page 9",
        ),
        SearchResult(
            text="third",
            score=0.85,
            chunk_id="doc-page_11-chunk_0",
            document_id="doc",
            document_name="Notes",
            page_number=11,
            citation="Notes, page 11",
        ),
    ]

    unique = _unique_sources(sources)

    assert [source.page_number for source in unique] == [9, 11]


def test_chat_streams_grounded_answer_from_conversation_pinned_version(
    monkeypatch,
) -> None:
    repository = FakeRepository()
    client = FakeClient()
    retrieved_versions: list[str] = []
    sources = [
        SearchResult(
            text="TCP retransmission recovers lost segments.",
            score=0.91,
            chunk_id="tcp-page-4",
            page_number=4,
            document_id="document-id",
            document_version_id="pinned-version-id",
            document_name="Networking",
            version_number=3,
            citation="Networking, Version 3, Page 4",
        )
    ]

    class FakeRetriever:
        def __init__(self, _embeddings: object, _store: object) -> None:
            pass

        def retrieve(
            self, query: str, *, version_id: str, k: int
        ) -> list[SearchResult]:
            _ = query, k
            retrieved_versions.append(version_id)
            return sources

    monkeypatch.setattr(api, "SessionLocal", FakeSession)
    monkeypatch.setattr(api, "DocumentRepository", lambda _session: repository)
    monkeypatch.setattr(api, "GeminiClient", lambda: client)
    monkeypatch.setattr(api, "Retriever", FakeRetriever)

    response = api.send_conversation_message(
        "conversation-id",
        ChatRequest(
            conversation_id="conversation-id",
            question="Explain TCP retransmission.",
        ),
    )
    answer = asyncio.run(_read_response(response))

    assert answer == "The answer is supported."
    assert retrieved_versions == ["pinned-version-id"]
    assert repository.conversation_lookups == 1
    assert repository.chunk_text_requests == []
    assert client.generate_calls == []
    assert "Explain TCP retransmission." in client.stream_calls[0]["contents"]
    assert '"page_number": 4' in response.headers["X-Citations"]
    assert repository.persisted_sources == [(sources, 3)]


def test_follow_up_rewrite_is_used_for_retrieval_not_answer_generation(
    monkeypatch,
) -> None:
    repository = FakeRepository()
    client = FakeClient()
    retrieved_queries: list[str] = []
    sources = [
        SearchResult(
            text="TCP retransmission recovers lost segments.",
            score=0.91,
            chunk_id="tcp-page-4",
            page_number=4,
            document_id="document-id",
            document_version_id="pinned-version-id",
            document_name="Networking",
            version_number=3,
            citation="Networking, Version 3, Page 4",
        )
    ]

    class FakeRetriever:
        def __init__(self, _embeddings: object, _store: object) -> None:
            pass

        def retrieve(
            self, query: str, *, version_id: str, k: int
        ) -> list[SearchResult]:
            retrieved_queries.append(query)
            assert version_id == "pinned-version-id"
            assert k > 0
            return sources

    monkeypatch.setattr(api, "SessionLocal", FakeSession)
    monkeypatch.setattr(api, "DocumentRepository", lambda _session: repository)
    monkeypatch.setattr(api, "GeminiClient", lambda: client)
    monkeypatch.setattr(api, "Retriever", FakeRetriever)

    response = api.send_conversation_message(
        "conversation-id",
        ChatRequest(
            conversation_id="conversation-id",
            question="What does it do?",
        ),
    )
    answer = asyncio.run(_read_response(response))

    assert answer == "The answer is supported."
    assert retrieved_queries == ["TCP retransmission"]
    assert len(client.generate_calls) == 1
    assert "What does it do?" in client.stream_calls[0]["contents"]


def test_casual_chat_skips_retrieval_and_note_loading(monkeypatch) -> None:
    repository = FakeRepository()
    client = FakeClient("You're welcome!")

    class UnexpectedRetriever:
        def __init__(self, *args: object) -> None:
            raise AssertionError("Casual messages must not construct retrieval services")

    monkeypatch.setattr(api, "SessionLocal", FakeSession)
    monkeypatch.setattr(api, "DocumentRepository", lambda _session: repository)
    monkeypatch.setattr(api, "GeminiClient", lambda: client)
    monkeypatch.setattr(api, "Retriever", UnexpectedRetriever)

    response = api.send_conversation_message(
        "conversation-id",
        ChatRequest(conversation_id="conversation-id", question="Thanks!"),
    )

    assert asyncio.run(_read_response(response)) == "You're welcome!"
    assert response.headers["X-Citations"] == "[]"
    assert repository.chunk_text_requests == []
    assert repository.conversation_lookups == 1


def test_generation_inputs_loads_only_the_requested_note_limit(monkeypatch) -> None:
    repository = FakeRepository()
    client = FakeClient()
    monkeypatch.setattr(api, "SessionLocal", FakeSession)
    monkeypatch.setattr(api, "DocumentRepository", lambda _session: repository)
    monkeypatch.setattr(api, "GeminiClient", lambda: client)

    result_client, notes = api._generation_inputs("pinned-version-id")

    assert result_client is client
    assert notes == ["[Document page 1]\nNotes."]
    assert repository.chunk_text_requests == [("pinned-version-id", 20)]
