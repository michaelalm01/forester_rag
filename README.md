# Forester RAG

A retrieval-augmented generation (RAG) assistant for Subaru Forester owner manuals. Ask questions in plain English and get answers backed by the manual, with page references.

## How it works

- **Hybrid search** — combines semantic vector search (ChromaDB) with BM25 keyword search for better retrieval
- **Flexible LLM** — runs locally via Ollama, or switch to OpenRouter for cloud models
- **PDF + Markdown** — ingests both file types from the `docs/` folder

## Setup

**1. Clone and install dependencies**

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure environment**

```bash
cp .env.example .env
```

Edit `.env` and add your OpenRouter API key if you plan to use it:

```
OPENROUTER_API_KEY=your-key-here
```

**3. Add your documents**

Place PDF or Markdown files in the `docs/` folder.

**4. Run**

```bash
python rag.py
```

On first run it will ingest the documents and build the indexes. Subsequent runs load the saved indexes directly.

## Configuration

Edit the constants at the top of `rag.py`:

| Setting | Default | Description |
|---|---|---|
| `USE_OPENROUTER` | `False` | Set to `True` to use OpenRouter instead of local Ollama |
| `OPENROUTER_MODEL` | `google/gemma-3-12b-it:free` | OpenRouter model to use |
| `OLLAMA_MODEL` | `llama3.2:3b` | Local Ollama model to use |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (via Ollama) |
| `TOP_K` | `6` | Number of chunks retrieved per search method |

## Commands

While running, type:

- Any question — get an answer with source citations
- `re-ingest` — reload and reindex all documents in `docs/`
- `quit` — exit

## Requirements

- [Ollama](https://ollama.com) running locally with `nomic-embed-text` and your chosen model pulled
- Or an [OpenRouter](https://openrouter.ai) API key for cloud inference
