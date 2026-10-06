"""Minimal local RAG app: cognee (retrieval) + Ollama (generation) + FastAPI.

Flow:
  1. /ingest   -> cognee.add() + cognee.cognify() build a local knowledge graph
  2. /query    -> cognee.search(CHUNKS) retrieves context (no LLM),
                  then we call a local Ollama model directly to answer.

Everything runs locally; no cloud API keys required.
"""

# Load .env BEFORE importing cognee so it picks up the Ollama configuration.
from dotenv import load_dotenv

load_dotenv()

import asyncio
import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cognee
import httpx
from cognee.modules.search.types import SearchType
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cognee-rag")

STATIC_DIR = Path(__file__).parent / "static"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b")

SEED_TEXT = (
    "Cognee is an open-source engine that turns documents into AI memory by "
    "building a knowledge graph stored in local embedded databases. "
    "Ollama runs large language models locally on your own machine. "
    "This application combines them: cognee retrieves relevant context for a "
    "question, and a local Ollama model generates the final answer."
)


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class IngestRequest(BaseModel):
    text: str


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


# --------------------------------------------------------------------------- #
# Startup: seed cognee with a sample document so /query works immediately.
# Runs in the background so the HTTP server comes up right away even if the
# seed cognify is slow or Ollama is briefly busy.
# --------------------------------------------------------------------------- #
async def _seed() -> None:
    try:
        logger.info("Seeding cognee with sample document (background)...")
        await cognee.add(SEED_TEXT)
        await cognee.cognify()
        logger.info("Seed cognify complete.")
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Startup seed failed (is Ollama running with the required models?): %s",
            exc,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_seed())  # fire-and-forget; don't block server startup
    yield
    task.cancel()
    yield


app = FastAPI(title="Local Cognee + Ollama RAG", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _extract_text(payload) -> list[str]:
    """Pull plain chunk text out of a cognee CHUNKS result, defensively.

    A CHUNKS result item looks like::

        {"dataset_id": ..., "dataset_name": ...,
         "search_result": [ {"text": "...", "score": ..., ...}, ... ]}

    i.e. the actual chunk dicts (each with a "text" key) live under a nested
    "search_result" key. This helper unwraps that and also tolerates plain
    strings or bare chunk dicts/objects.
    """
    out: list[str] = []
    items = payload if isinstance(payload, list) else [payload]
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            # Unwrap the dataset-level wrapper to the inner chunk list if present.
            if isinstance(item.get("search_result"), list):
                out.extend(_extract_text(item["search_result"]))
                continue
            text = item.get("text") or item.get("chunk") or item.get("content")
            if text:
                out.append(str(text))
        else:
            # Unwrap a SearchResult pydantic object, else read a .text attribute.
            inner = getattr(item, "search_result", None)
            if inner is not None:
                out.extend(_extract_text(inner))
            else:
                text = getattr(item, "text", None)
                if text:
                    out.append(str(text))
    return out


async def _ask_ollama(prompt: str) -> str:
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/")
async def index():
    """Serve the minimal web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(req: IngestRequest):
    try:
        await cognee.add(req.text)
        await cognee.cognify()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"ingest failed: {exc}") from exc
    return {"status": "ingested", "source": "text", "chars": len(req.text)}


# Formats cognee can parse out of the box (PyPdfLoader, TextLoader, etc.).
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".json", ".csv", ".html", ".htm"}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Ingest an uploaded file (PDF, txt, md, ...) into cognee."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_SUFFIXES)}",
        )

    # Persist the upload to a temp path, since cognee.add() ingests by file path.
    tmp_dir = tempfile.mkdtemp(prefix="cognee_upload_")
    tmp_path = Path(tmp_dir) / (file.filename or f"upload{suffix}")
    try:
        with tmp_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        await file.close()

        await cognee.add(str(tmp_path))
        await cognee.cognify()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"file ingest failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"status": "ingested", "source": "file", "filename": file.filename}


@app.post("/query")
async def query(req: QueryRequest):
    # 1. Retrieve context from cognee (retrieval only, no LLM).
    try:
        results = await cognee.search(
            query_text=req.query,
            query_type=SearchType.CHUNKS,
            top_k=req.top_k,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"search failed: {exc}") from exc

    chunks: list[str] = []
    for result in results:
        chunks.extend(_extract_text(getattr(result, "search_result", result)))
    context = "\n\n".join(chunks).strip()
    logger.info("retrieved %d chunk(s), %d chars of context", len(chunks), len(context))

    # 2. Build the prompt.
    if context:
        prompt = (
            "You are a helpful assistant. Answer the question using only the "
            "context below. If the answer is not in the context, say you don't "
            "know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {req.query}\nAnswer:"
        )
    else:
        prompt = (
            "You are a helpful assistant. No context was retrieved from memory. "
            f"Answer the question if you can.\n\nQuestion: {req.query}\nAnswer:"
        )

    # 3. Generate the answer with the local Ollama model.
    try:
        answer = await _ask_ollama(prompt)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"ollama call failed: {exc}") from exc

    return {"query": req.query, "answer": answer, "context_used": context}


# --------------------------------------------------------------------------- #
# Knowledge graph
# --------------------------------------------------------------------------- #
def _node_label(props: dict, node_id: str) -> str:
    for key in ("name", "text", "label", "title", "id"):
        val = props.get(key)
        if val:
            s = str(val)
            return s[:60] + ("…" if len(s) > 60 else "")
    return node_id[:12]


@app.get("/graph")
async def graph(max_nodes: int = 250):
    """Return the knowledge graph as {nodes, edges} for visualization."""
    try:
        from cognee.api.v1.visualize.visualize import fetch_visualization_data

        graph_data, _events = await fetch_visualization_data(full=True, max_nodes=max_nodes)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"graph read failed: {exc}") from exc

    # fetch_visualization_data's graph_data may be a dict {"nodes","edges"} or a
    # tuple/list (nodes, edges). Normalize both.
    if isinstance(graph_data, dict):
        nodes_raw = graph_data.get("nodes") or []
        edges_raw = graph_data.get("edges") or graph_data.get("links") or []
    elif isinstance(graph_data, (list, tuple)) and len(graph_data) >= 2:
        nodes_raw, edges_raw = graph_data[0] or [], graph_data[1] or []
    else:
        nodes_raw, edges_raw = [], []

    nodes = []
    kept_ids = set()
    for node in nodes_raw:
        if isinstance(node, dict):
            props = node
            nid = str(props.get("id") or props.get("node_id") or "")
        elif isinstance(node, (list, tuple)) and node:
            nid = str(node[0])
            props = node[1] if len(node) > 1 and isinstance(node[1], dict) else {}
        else:
            nid, props = str(node), {}
        if not nid:
            continue
        kept_ids.add(nid)
        nodes.append(
            {
                "id": nid,
                "label": _node_label(props, nid),
                "type": str(props.get("type") or props.get("__node_type__") or props.get("label") or "node"),
            }
        )

    edges = []
    for edge in edges_raw:
        if isinstance(edge, dict):
            src = str(edge.get("source") or edge.get("from") or edge.get("source_node_id") or "")
            dst = str(edge.get("target") or edge.get("to") or edge.get("target_node_id") or "")
            label = str(edge.get("label") or edge.get("relationship_name") or edge.get("relation") or "")
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            src, dst = str(edge[0]), str(edge[1])
            label = str(edge[2]) if len(edge) > 2 and edge[2] else ""
        else:
            continue
        if src in kept_ids and dst in kept_ids:
            edges.append({"source": src, "target": dst, "label": label})

    return {
        "nodes": nodes,
        "edges": edges,
        "total_nodes": len(nodes_raw),
        "total_edges": len(edges_raw),
        "truncated": len(nodes_raw) >= max_nodes,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
