# Pairrotly

**A local-first personal knowledge assistant for searching, understanding, and summarizing your documents.**

Pairrotly is a Python application built around Retrieval-Augmented Generation (RAG). It turns a collection of PDF and TXT files into a searchable knowledge base, allowing users to ask questions in natural language and generate topic-focused summaries. Answers are generated from retrieved document context, with expandable source previews to help users inspect the passages supplied to the language model.

The application supports local inference through Ollama as well as optional OpenAI and Anthropic integrations. Its modular architecture separates document processing, retrieval, reranking, generation, and the user interface.

## Features

- **Document library:** upload and manage PDF and TXT files directly from the interface.
- **OCR fallback:** extract text from scanned PDF pages when native text extraction returns no text.
- **Conversational search:** rewrite questions using recent conversation history to resolve references and correct typing errors.
- **Hybrid retrieval:** combine dense semantic search and sparse BM25 retrieval using Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking:** refine candidate rankings using the query, document text, and available source names.
- **Source-aware answers:** stream responses and display retrieved source passages, document names, and page numbers where available in an expandable section below each chat answer.
- **Topic-focused summarization:** generate summaries from relevant document passages.
- **Flexible inference:** use local Ollama models or connect to OpenAI and Anthropic through server-side API keys.
- **Persistent knowledge base:** store document embeddings in Qdrant and switch the active collection after a successful index rebuild.

## Architecture

Pairrotly consists of two main pipelines: offline document indexing and online retrieval-augmented generation.

### Document indexing

```mermaid
flowchart LR
    A[PDF / TXT] --> B[Text extraction and OCR]
    B --> C[Recursive chunking]
    C --> D[Dense embeddings]
    C --> E[Sparse BM25 embeddings]
    D --> F[(Qdrant)]
    E --> F
```

Document metadata is preserved throughout indexing so retrieved passages can be traced back to their original files and PDF pages. Dense embeddings are generated in batches, validated, and L2-normalized. A new Qdrant collection is populated before the active collection alias is switched.

### Question answering

```mermaid
flowchart TD
    A[User question] --> B[Query rewriting]
    H[Recent conversation] --> B
    B --> C[Dense search]
    B --> D[Sparse BM25 search]
    Q[(Qdrant)] --> C
    Q --> D
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Metadata-aware cross-encoder reranking]
    F --> G[Source-aware context construction]
    G --> I[Language model]
    I --> J[Streamed answer]
    G --> K[Source previews]
```

Dense retrieval captures semantic similarity, while sparse retrieval provides complementary lexical matching. RRF combines the two rankings without requiring their raw scores to share the same scale. The cross-encoder then reranks the resulting candidates before a bounded, source-aware context is passed to the language model.

Query rewriting includes deterministic validation and falls back to the original question when rewriting fails or violates basic constraints. Grounding and language instructions guide the language model but do not guarantee factual correctness or consistent language selection.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11 |
| RAG and model integration | LangChain |
| User interface | Streamlit |
| Vector database | Qdrant |
| Dense embeddings | Ollama · `nomic-embed-text` |
| Sparse retrieval | FastEmbed · `Qdrant/bm25` |
| Reranking | Sentence Transformers · multilingual MiniLM cross-encoder |
| Language models | Ollama, OpenAI, Anthropic |
| Document processing | PyMuPDF, Tesseract OCR |
| Numerical operations | NumPy |
| Testing | pytest |
| Deployment | Docker Compose |

## Getting started

### Prerequisites

- Docker with Docker Compose
- [Ollama](https://ollama.com/) running on the host machine
- Sufficient local memory for the selected language and embedding models

### Run with Docker

From the repository root, download the default Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Create a local `.env` file from `.env.example`.

```bash
# Linux / macOS
cp .env.example .env
```

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

Start the application and Qdrant:

```bash
docker compose up --build -d
```

Open [http://localhost:8501](http://localhost:8501).

The Compose configuration connects the application container to Ollama on the host and to Qdrant through the internal Docker network. On Linux, host access may require additional Docker networking configuration.

To stop the services:

```bash
docker compose down
```

### Using Pairrotly

1. Select a language model in the sidebar. For local inference, choose an installed Ollama chat model.
2. Upload PDF or TXT documents and update the knowledge base.
3. Use **Chat** to ask questions about the indexed documents, or use the summarization mode for a topic-focused overview.
4. Expand the source previews to inspect the retrieved context behind an answer.

The first run may download additional embedding and reranking model files. Indexing time depends on document size, OCR requirements, and available hardware.

## Configuration

Environment-specific settings are loaded from `.env`. Retrieval and indexing defaults are centralized in `src/pairrotly/config.py`.

| Environment variable | Purpose |
| --- | --- |
| `OLLAMA_BASE_URL` | Ollama server address |
| `QDRANT_URL` | Qdrant server address |
| `QDRANT_COLLECTION_NAME` | Active collection alias |
| `EMBEDDING_MODEL` | Dense embedding model |
| `GENERATION_MODEL` | Default local chat model |
| `OPENAI_API_KEY` | Optional OpenAI credentials |
| `ANTHROPIC_API_KEY` | Optional Anthropic credentials |

The default chunk size is 1,000 characters with a 200-character overlap. The retrieval pipeline combines dense and sparse rankings into up to 15 candidates, then reranks them to select up to five passages for context construction.

API keys are optional when using Ollama and should never be committed to version control. When an external language model provider is selected, relevant document context and conversation data may be transmitted to that provider. Local inference avoids sending those inputs to an external LLM API; model downloads may still require an internet connection.

Changing the dense embedding model or chunking configuration requires rebuilding the knowledge base.

## Project structure

```text
pairrotly/
├── app.py                     # Streamlit entry point
├── src/pairrotly/
│   ├── indexing/              # Loading, OCR, chunking, and dense embeddings
│   ├── pre_retrieval/         # Conversational query rewriting
│   ├── retrieval/             # Dense, sparse, and hybrid search
│   ├── post_retrieval/        # Reranking and context construction
│   ├── generation/            # LLM providers, answers, and summaries
│   ├── orchestration/         # End-to-end RAG pipeline
│   ├── vector_store/          # Qdrant operations and collection state
│   ├── observability/         # Structured request metrics
│   ├── ui/                    # Interface components
│   ├── config.py              # Shared configuration
│   ├── library.py             # Document library management
│   └── sources.py             # Source metadata and previews
├── tests/                     # Automated tests
├── data/                      # Local document library
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Testing and observability

The unit test suite covers document processing, embedding validation, retrieval, reranking, generation, and other application components. With the project and its development dependencies installed in the active Python environment, run:

```bash
python -m pytest tests/unit -q
```

Structured request logs record operation type, latency, retrieved candidate count, model name, and execution status without explicitly logging question or answer text in the telemetry module.

## Limitations

Pairrotly is designed as a personal knowledge assistant rather than a multi-tenant production service.

- OCR is triggered only when a PDF page has no extracted text. Complex layouts, tables, and mixed text-image pages may require more specialized parsing.
- Knowledge base updates rebuild the index rather than performing incremental indexing. Inactive Qdrant collections may require manual cleanup.
- Retrieval quality depends on the corpus, embedding model, language, and question. Relevant evidence may be missed.
- Language models may generate incorrect or unsupported claims even when provided with relevant context. Source previews show the passages supplied to the chat model, not verified evidence for every claim.
- Formal retrieval and end-to-end answer quality benchmarks are not included in this release.

## License

GPL-3.0-only, as declared in the project metadata.
