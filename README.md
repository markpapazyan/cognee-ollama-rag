# Minimal Local Cognee + Ollama RAG (Dockerized)

A tiny FastAPI service that answers questions using **local** data only:

1. **cognee** ingests text and builds a knowledge graph in embedded local databases
   (SQLite + LanceDB + Kuzu).
2. On a query, cognee **retrieves relevant context** (`SearchType.CHUNKS`, no LLM).
3. The app (containerized) sends that context + the question to **Ollama running
natively on the Windows host** (GPU-accelerated) and returns the generated answer.

The FastAPI app runs in Docker; Ollama runs natively on the host for GPU access.
No cloud API keys required.

## Architecture

One containerized service (`app`) in `docker-compose.yml`, talking to native Ollama:

| Component     | Where            | Role                                              |
|---------------|------------------|---------------------------------------------------|
| `app`         | Docker container | FastAPI RAG service (this repo), on port 8000     |
| Ollama        | Native on host   | LLM (`llama3.1:8b`) + embeddings (`nomic-embed-text:v1.5`), GPU-accelerated |

The container reaches the host's Ollama at `http://host.docker.internal:11434`
(mapped via `extra_hosts: host-gateway`). cognee's databases persist in the
`cognee_data` / `cognee_system` named volumes.

> **Why native Ollama?** On this host (Docker Desktop + WSL2), containerized Ollama
> could see the GPU via `nvidia-smi` but its CUDA compute probe hung and fell back to
> CPU. Native Windows Ollama uses the GPU directly and reliably — queries run in ~1s
> with the model fully resident in VRAM.

## Prerequisites

- Docker + Docker Compose
- [Ollama](https://ollama.com) installed **natively on Windows** and running
- Pull the two models into native Ollama:

  ```bash
  ollama pull llama3.1:8b
  ollama pull nomic-embed-text:v1.5
  ```

## Run

```bash
docker compose up --build
```

First run builds the app image, then seeds a sample document (first `cognify()`
is the slow step — it makes many LLM calls to build the graph). The app is ready
when you see uvicorn listening on port 8000.

Server is exposed at `http://localhost:8000`.

Stop with `Ctrl+C`; tear down with `docker compose down` (add `-v` to also delete
the cognee data volumes). Native Ollama + its models are unaffected.

## Try it

### Web UI (easiest)

Open **http://localhost:8000** in your browser. The page has three panels:

- **Ask a question** — type a query, see the answer plus the context cognee retrieved.
- **Ingest text** — paste text into the knowledge base.
- **Ingest a file** — upload a **PDF** or text file (`.pdf`, `.txt`, `.md`, `.json`, `.csv`, `.html`).

A dot in the header shows app health. After ingesting, ask a question about the new content.

### Interactive API docs

Open **http://localhost:8000/docs** for the auto-generated Swagger UI.

### curl

```bash
# health
curl http://localhost:8000/health

# query the seeded data
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What does cognee do?"}'

# ingest new text, then query it
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"text":"Ada Lovelace wrote the first algorithm."}'

# ingest a PDF (or .txt/.md/...) file
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@/path/to/document.pdf"

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Who wrote the first algorithm?"}'
```

Each `/query` response includes `answer` (from Ollama) and `context_used` (what cognee retrieved).

## Configuration

Copy `.env.example` to `.env` first (the real `.env` is gitignored):

```bash
cp .env.example .env
```

`.env` holds the cognee + model settings. Its endpoint values default to
`localhost` (for running `python main.py` directly on the host); `docker-compose.yml`
overrides them to `host.docker.internal` so the container reaches the host's Ollama.

- To swap models, change `LLM_MODEL` / `EMBEDDING_MODEL` in `.env` and pull the new
  model into native Ollama (`ollama pull <model>`).
- `EMBEDDING_DIMENSIONS=768` matches `nomic-embed-text`. If you change the embedding
  model, update this to match or LanceDB will error. Changing the embedding model also
  requires rebuilding the vector store: `docker compose down -v && docker compose up --build`.
- **Model choice for cognify:** cognee's `cognify()` needs the LLM to return structured
  (schema-constrained) output, and small local models vary at this. This app uses
  `llama3.1:8b`; cognee treats it as a validated model. Note that in our testing
  `llama3.1:8b` sometimes raised `SummarizedContent` validation errors during ingest —
  cognee retries internally, but if ingestion fails repeatedly, `qwen2.5:7b` is a more
  reliable alternative for the structured extraction step.
- `COGNEE_SKIP_CONNECTION_TEST=true` is set in `.env`: native Ollama cold-loads a model
  into VRAM on first call, which can exceed cognee's 30s pre-flight connection-test
  deadline. The real calls work fine, so the pre-flight test is skipped.

## GPU

Ollama runs natively on the Windows host and uses the NVIDIA GPU directly — no Docker
GPU configuration needed. Confirm the model is GPU-resident with
`curl http://localhost:11434/api/ps` (look for `size_vram` ≈ `size`). Queries run in
~1s with ~70%+ GPU utilization during generation.

## Run without Docker

```bash
python -m venv .venv && .venv/Scripts/activate   # (source .venv/bin/activate on *nix)
pip install -r requirements.txt
# ensure native Ollama is running with the two models pulled
python main.py
```

