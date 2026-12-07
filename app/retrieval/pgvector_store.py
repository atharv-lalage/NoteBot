"""Persistent pgvector retrieval with filtering and citation metadata."""

from collections.abc import Sequence
import re
from typing import Optional
from uuid import UUID

from sqlalchemy import and_, func, literal_column, or_, select
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.db_models import ChunkRecord, DocumentVersionRecord
from app.schemas import SearchResult

_ENGLISH = literal_column("'english'")
_LEXICAL_STOP_WORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "more", "most", "my", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "our", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "with", "would",
    "you", "your",
}


def _result(record: ChunkRecord, score: float) -> SearchResult:
    document_id = str(getattr(record, "document_id", ""))
    document_version_id = str(getattr(record, "document_version_id", document_id))
    version = getattr(record, "version", None)
    document_name = version.document.name if version and version.document else document_id
    version_number = version.version_number if version else 0
    citation = (
        f"{document_name}, Version {version_number}, Page {record.page_number}"
        if version_number
        else f"{document_name}, page {record.page_number}"
    )
    return SearchResult(
        text=record.content,
        score=score,
        chunk_id=record.id,
        page_number=record.page_number,
        document_id=document_id,
        document_version_id=document_version_id,
        document_name=document_name,
        version_number=version_number,
        citation=citation,
    )


def _lexical_terms(query_text: Optional[str]) -> list[str]:
    if not query_text:
        return []
    terms = dict.fromkeys(
        term
        for term in re.findall(r"[^\W_]+", query_text.casefold())
        if len(term) >= 2 and term not in _LEXICAL_STOP_WORDS
    )
    return list(terms)[:8]


class PgVectorStore:
    """Runs the production retrieval pipeline against PostgreSQL."""

    def __init__(
        self,
        session: Session,
        *,
        candidate_k: int = settings.retrieval_candidate_k,
        top_k: int = settings.retrieval_top_k,
        similarity_threshold: float = settings.retrieval_similarity_threshold,
        neighbor_window: int = settings.retrieval_neighbor_window,
    ):
        if candidate_k < 1 or top_k < 1 or top_k > candidate_k:
            raise ValueError("top_k must be positive and no greater than candidate_k")
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if neighbor_window < 0:
            raise ValueError("neighbor_window must be non-negative")
        self.session = session
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.neighbor_window = neighbor_window

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        version_id: str,
        top_k: Optional[int] = None,
        query_text: Optional[str] = None,
    ) -> list[SearchResult]:
        """Return thresholded, citation-ready results from filtered candidates."""
        distance = ChunkRecord.embedding.cosine_distance(list(query_embedding))
        filters = [
            ChunkRecord.embedding.is_not(None),
            DocumentVersionRecord.status == "ready",
        ]
        filters.append(
            ChunkRecord.document_version_id == UUID(str(version_id))
        )

        candidate_rows = self.session.execute(
            select(ChunkRecord, (1 - distance).label("similarity"))
            .options(
                joinedload(ChunkRecord.version).joinedload(
                    DocumentVersionRecord.document
                )
            )
            .join(
                DocumentVersionRecord,
                DocumentVersionRecord.id == ChunkRecord.document_version_id,
            )
            .where(and_(*filters))
            .order_by(distance)
            .limit(self.candidate_k)
        ).all()

        candidates = [
            (record, float(score))
            for record, score in candidate_rows
            if float(score) >= self.similarity_threshold
        ]
        limit = min(top_k if top_k is not None else self.top_k, self.candidate_k)
        if limit < 1:
            raise ValueError("top_k must be positive")

        selected = list(candidates[:limit])
        selected_ids = {record.id for record, _ in selected}

        if len(selected) < limit:
            lexical_terms = _lexical_terms(query_text)
            if lexical_terms:
                search_vector = func.to_tsvector(_ENGLISH, ChunkRecord.content)
                search_query = func.websearch_to_tsquery(
                    _ENGLISH, " OR ".join(lexical_terms)
                )
                lexical_rank = func.ts_rank_cd(search_vector, search_query)
                lexical_rows = self.session.execute(
                    select(ChunkRecord, lexical_rank.label("lexical_rank"))
                    .options(
                        joinedload(ChunkRecord.version).joinedload(
                            DocumentVersionRecord.document
                        )
                    )
                    .join(
                        DocumentVersionRecord,
                        DocumentVersionRecord.id == ChunkRecord.document_version_id,
                    )
                    .where(
                        and_(
                            ChunkRecord.document_version_id == UUID(str(version_id)),
                            ChunkRecord.embedding.is_not(None),
                            DocumentVersionRecord.status == "ready",
                            search_vector.op("@@")(search_query),
                        )
                    )
                    .order_by(
                        lexical_rank.desc(),
                        ChunkRecord.page_number,
                        ChunkRecord.chunk_index,
                    )
                    .limit(self.candidate_k)
                ).all()
                for record, score in lexical_rows:
                    if record.id not in selected_ids:
                        selected.append((record, float(score)))
                        selected_ids.add(record.id)
                    if len(selected) == limit:
                        break

        if len(selected) < limit and self.neighbor_window and candidates:
            neighbor_conditions = [
                and_(
                    ChunkRecord.page_number == record.page_number,
                    ChunkRecord.chunk_index
                    >= record.chunk_index - self.neighbor_window,
                    ChunkRecord.chunk_index
                    <= record.chunk_index + self.neighbor_window,
                )
                for record, _ in candidates
            ]
            neighbors = self.session.execute(
                select(ChunkRecord)
                .options(
                    joinedload(ChunkRecord.version).joinedload(
                        DocumentVersionRecord.document
                    )
                )
                .join(
                    DocumentVersionRecord,
                    DocumentVersionRecord.id == ChunkRecord.document_version_id,
                )
                .where(
                    and_(
                        ChunkRecord.document_version_id == UUID(str(version_id)),
                        ChunkRecord.embedding.is_not(None),
                        DocumentVersionRecord.status == "ready",
                        or_(*neighbor_conditions),
                    )
                )
                .order_by(ChunkRecord.page_number, ChunkRecord.chunk_index)
                .limit(self.candidate_k * (2 * self.neighbor_window + 1))
            ).scalars().all()
            for record in neighbors:
                if record.id not in selected_ids:
                    selected.append((record, 0.0))
                    selected_ids.add(record.id)
                if len(selected) == limit:
                    break

        return [_result(record, score) for record, score in selected]
