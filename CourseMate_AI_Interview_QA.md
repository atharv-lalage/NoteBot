# CourseMate AI Interview Q&A

### 1. Tell me about this project

CourseMate AI is an AI-powered study workspace for working with text-based PDF
notes. Users can ask questions grounded in a selected document version, open
the source PDF, and generate summaries, flashcards, and quizzes.

The application has a React/Vite frontend and a FastAPI backend. It uses
PostgreSQL with pgvector for persistent documents, page-aware chunks,
embeddings, conversations, citations, and generated study assets. Gemini
handles text generation through LangChain's `ChatGoogleGenerativeAI`; the
default chat model is `gemini-4-hydrogen`.

### 2. Describe the architecture

```mermaid
flowchart LR
    UI[React + Vite]
    API[FastAPI]
    Ingest[PDF ingestion]
    Retrieve[Custom retriever]
    Generate[Generation services]
    DB[(PostgreSQL + pgvector)]
    Gemini[Google Gemini API]

    UI <-->|REST and streamed text| API
    API --> Ingest --> DB
    API --> Retrieve --> DB
    Retrieve --> Gemini
    API --> Generate --> Gemini
    Generate --> DB
```

The API coordinates document ingestion, retrieval, generation, and persistence.
The retriever filters results to the conversation's pinned document version.

### 3. What are the high-level and low-level designs?

**High-level:** a React client calls FastAPI routes. Backend services use
PyMuPDF and LangChain text splitting for ingestion, a custom PostgreSQL/pgvector
retriever for search, and Gemini for embeddings and text generation.

**Low-level:** the API validates request and response data with Pydantic.
Documents are represented as immutable versions with extracted pages and
chunks. Conversations and citations are stored against those versions. Chat
uses streamed model output; summary, flashcard, and quiz services parse
structured model output into Pydantic objects before persistence.

### 4. What problem does CourseMate AI solve?

It reduces the manual effort of finding, reviewing, and studying information
inside PDF notes. Grounded retrieval supplies document excerpts and page
metadata to answer generation, while unsupported questions receive the
configured refusal rather than being presented as sourced answers.

### 5. What is the project's objective?

The objective is to provide one persistent workspace for document-grounded
study: chat with notes, inspect the original PDF, and create reusable study
materials without losing the source version or page references.

### 6. What are its main features?

1. Version-pinned chat with streamed answers and page citations.
2. PDF preview for the selected or conversation-pinned version.
3. Structured summaries with topics and study tips.
4. Flashcards with difficulty and source-page fields.
5. Quizzes with validated answers and local scoring.
6. Persistent conversations and generated assets in PostgreSQL.

### 7. What happens when a user uploads a PDF?

The API checks the content type, hashes the file, and reuses an identical
version when possible. Otherwise, PyMuPDF extracts page text, the ingestion
pipeline creates page-aware overlapping chunks, and document/version/page/chunk
records are saved. Chunks are embedded in batches using
`gemini-embedding-001`, then their vectors are stored with pgvector.

### 8. What happens when a user asks a question?

The API loads the conversation history and pinned document version. The
generation service classifies the message; a casual message can be answered
without document retrieval. For a notes question, a follow-up may be rewritten
using history, then the custom retriever searches only the pinned version.
Retrieved excerpts, history, and the question are sent to Gemini, and answer
text is streamed to the frontend. Source metadata is persisted with the
completed response.

### 9. Explain the RAG pipeline

**Ingestion:** PDF validation → page extraction → page-aware chunking →
Gemini embeddings → PostgreSQL/pgvector persistence.

**Question answering:** conversation history and pinned version → optional
follow-up rewrite → version-filtered retrieval → grounded prompt → streamed
Gemini response with persisted page-level source metadata.

### 10. Which technologies are used?

- **React and Vite:** browser study workspace.
- **FastAPI:** API routes and streaming responses.
- **Pydantic:** API and structured-output validation.
- **PyMuPDF:** PDF text extraction and previews.
- **LangChain:** text splitting, prompt templates, Gemini chat integration,
  and Pydantic output parsing.
- **Google Gemini:** chat generation and `gemini-embedding-001` embeddings.
- **PostgreSQL and pgvector:** persistent application data and vector search.
- **SQLAlchemy and Alembic:** database access and schema migrations.

### 11. What areas does the implementation cover?

The repository includes the UI, API, PDF ingestion pipeline, custom
version-scoped retrieval, Gemini integration, persistent storage, citations,
structured learning tools, tests, and technical documentation.

### 12. What are some significant engineering challenges?

Keeping retrieval scoped to the exact document version is important for
reproducible answers. The implementation also has to preserve page metadata
through chunking and retrieval, stream partial answers while recording their
status, and validate generated study assets before saving them.

### 13. What are embeddings?

Embeddings are numeric representations of text used to compare semantic
similarity. CourseMate AI embeds document chunks and user queries with
`gemini-embedding-001` so pgvector can retrieve potentially relevant passages.

### 14. Why use PostgreSQL with pgvector?

The project stores documents, versions, conversations, assets, and vectors in
PostgreSQL. pgvector provides vector similarity search within that persistent
database, while the custom retriever adds version filtering and application
specific ranking behavior.

### 15. Why use chunking and overlap?

Chunking keeps retrieved context focused instead of sending entire documents
for every question. The default configuration targets 800 characters with 200
characters of overlap, helping retain context near chunk boundaries.

### 16. How does retrieval select context?

The default settings request 16 initial vector candidates, apply a similarity
threshold, consider lexical matches and neighboring chunks, then return up to 6
useful results. Retrieval is constrained to the conversation's pinned
document version, and visible citations are deduplicated by page.

### 17. Which Gemini models does it use?

Text generation uses `CHAT_MODEL`, whose default is `gemini-4-hydrogen`.
Embeddings use `EMBED_MODEL`, whose default is `gemini-embedding-001`. Both can
be configured through environment variables. The application does not silently
switch to another chat model if the configured model is unavailable.

### 18. How is retrieval implemented?

The application uses its own retriever with PostgreSQL/pgvector. It combines
version-filtered vector candidates with lexical fallback and neighboring
chunks, then keeps source metadata for citations. It does not depend on an
in-memory-only vector index.

### 19. What could be improved in the future?

Possible future work includes OCR for scanned PDFs, authentication and
user-specific access control, editable generated assets, richer automated
retrieval evaluation, and production monitoring. These are not currently
implemented features.
