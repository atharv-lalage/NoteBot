"""Index bounded lexical and version-scoped chunk retrieval.

Revision ID: 0007_lexical_search_indexes
Revises: 0006_store_pdf_files
"""

from alembic import op
import sqlalchemy as sa


revision = "0007_lexical_search_indexes"
down_revision = "0006_store_pdf_files"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "chunks_document_version_page_chunk_idx",
        "chunks",
        ["document_version_id", "page_number", "chunk_index"],
        postgresql_where=sa.text("embedding IS NOT NULL"),
    )
    op.execute(
        "CREATE INDEX chunks_content_search_gin_idx ON chunks "
        "USING gin (to_tsvector('english', content)) "
        "WHERE embedding IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS chunks_content_search_gin_idx")
    op.drop_index(
        "chunks_document_version_page_chunk_idx",
        table_name="chunks",
    )
