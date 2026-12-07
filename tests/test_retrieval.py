from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy.dialects import postgresql

from app.retrieval.pgvector_store import PgVectorStore, _result


class FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self.rows = rows

    def all(self) -> list[object]:
        return self.rows

    def scalars(self) -> "FakeResult":
        return self


class FakeSession:
    def __init__(self, results: list[FakeResult]) -> None:
        self.results = results
        self.statements = []

    def execute(self, statement: object) -> FakeResult:
        self.statements.append(statement)
        return self.results.pop(0)


def _chunk(chunk_id: str, *, page_number: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        id=chunk_id,
        document_id="document-id",
        document_version_id="version-id",
        page_number=page_number,
        chunk_index=0,
        content=f"Content for {chunk_id}",
        version=SimpleNamespace(
            version_number=3,
            document=SimpleNamespace(name="Networking"),
        ),
    )


def test_retrieval_result_contains_citation_metadata() -> None:
    record = SimpleNamespace(
        id="doc-page_4-chunk_2",
        document_id="document-id",
        page_number=4,
        content="Relevant passage",
    )

    result = _result(record, 0.82)

    assert result.chunk_id == "doc-page_4-chunk_2"
    assert result.document_id == "document-id"
    assert result.page_number == 4
    assert result.score == 0.82
    assert "page 4" in result.citation


def test_vector_matches_remain_ahead_of_bounded_lexical_fallback() -> None:
    version_id = str(uuid4())
    vector_match = _chunk("vector-match")
    lexical_match = _chunk("lexical-match", page_number=8)
    session = FakeSession(
        [
            FakeResult([(vector_match, 0.92)]),
            FakeResult([(lexical_match, 0.8)]),
        ]
    )
    store = PgVectorStore(
        session,
        candidate_k=4,
        top_k=2,
        similarity_threshold=0.35,
        neighbor_window=1,
    )

    results = store.search(
        [0.1, 0.2],
        version_id=version_id,
        query_text="TCP retransmission",
    )

    assert [result.chunk_id for result in results] == [
        "vector-match",
        "lexical-match",
    ]
    lexical_statement = session.statements[1].compile(dialect=postgresql.dialect())
    lexical_sql = str(lexical_statement)
    assert "websearch_to_tsquery" in lexical_sql
    assert "to_tsvector" in lexical_sql
    assert " @@" in lexical_sql
    assert "ILIKE" not in lexical_sql
    assert "document_version_id" in lexical_sql
    assert 4 in lexical_statement.params.values()
