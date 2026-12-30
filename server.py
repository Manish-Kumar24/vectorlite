"""
VectorDB Engine — Python port (FastAPI + NumPy) of the original C++ project.

Run with:
    python server.py

Then open http://localhost:8080
"""
from __future__ import annotations

import os
import pathlib
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from vectordb.vector_db import VectorDB
from vectordb.document_db import DocumentDB
from vectordb.ollama_client import OllamaClient
from vectordb.chunker import chunk_text
from vectordb.demo_data import load_demo
from vectordb.distances import get_dist_fn

DIMS = 16  # demo vectors — doc embedding dims are inferred from Ollama at runtime

app = FastAPI(title="VectorDB Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = VectorDB(DIMS)
doc_db = DocumentDB()

# Swap embedding/generation backend via env var:
#   INFERENCE_PROVIDER=ollama       (default) -> local Ollama on OLLAMA_HOST:OLLAMA_PORT
#   INFERENCE_PROVIDER=huggingface  -> hosted Hugging Face Inference Providers
#   INFERENCE_PROVIDER=gemini       -> hosted Google Gemini API
# Both clients share the same interface: is_available() / embed() / generate()
INFERENCE_PROVIDER = os.environ.get("INFERENCE_PROVIDER", "ollama").lower()

PROVIDER_NAME = {"gemini": "Gemini", "huggingface": "Hugging Face"}.get(INFERENCE_PROVIDER, "Ollama")

if INFERENCE_PROVIDER == "gemini":
    from vectordb.gemini_client import GeminiClient
    ollama = GeminiClient(
        api_key=os.environ.get("GEMINI_API_KEY", ""),
        embed_model=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        gen_model=os.environ.get("GEMINI_GEN_MODEL", "gemini-3.5-flash-lite"),
    )
elif INFERENCE_PROVIDER == "huggingface":
    from vectordb.hf_client import HFInferenceClient
    ollama = HFInferenceClient(
        token=os.environ.get("HF_TOKEN", ""),
        embed_model=os.environ.get("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        gen_model=os.environ.get("HF_GEN_MODEL", "meta-llama/Llama-3.2-3B-Instruct"),
    )
else:
    ollama = OllamaClient(
        host=os.environ.get("OLLAMA_HOST", "127.0.0.1"),
        port=int(os.environ.get("OLLAMA_PORT", 11434)),
    )

load_demo(db)

INDEX_HTML_PATH = pathlib.Path(__file__).parent / "index.html"


# ── request bodies ──────────────────────────────────────────────────────

class InsertBody(BaseModel):
    metadata: str
    category: str = ""
    embedding: List[float]


class DocInsertBody(BaseModel):
    title: str
    text: str


class DocSearchBody(BaseModel):
    question: str
    k: int = 3


class DocAskBody(BaseModel):
    question: str
    k: int = 3


def embed_error() -> str:
    if INFERENCE_PROVIDER == "gemini":
        return f"Gemini embedding call failed ({ollama.last_error or 'empty response'})"
    if INFERENCE_PROVIDER == "huggingface":
        return ("Hugging Face embedding call failed. Check HF_TOKEN is set correctly "
                "and HF_EMBED_MODEL is a valid, currently-routed model id. "
                "See https://huggingface.co/docs/inference-providers")
    return ("Ollama unavailable. Install from https://ollama.com then run: "
            "ollama pull nomic-embed-text && ollama pull llama3.2")


def parse_vec(s: str) -> List[float]:
    if not s:
        return []
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


# ── demo vector endpoints ───────────────────────────────────────────────

@app.get("/search")
def search(v: str = Query(""), k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    q = parse_vec(v)
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"})

    out = db.search(q, k, metric, algo)
    return {
        "results": [
            {
                "id": h.id,
                "metadata": h.meta,
                "category": h.cat,
                "distance": round(h.dist, 6),
                "embedding": [round(float(x), 4) for x in h.emb],
            }
            for h in out.hits
        ],
        "latencyUs": out.us,
        "algo": out.algo,
        "metric": out.metric,
    }


@app.post("/insert")
def insert(body: InsertBody):
    if len(body.embedding) != DIMS:
        return JSONResponse({"error": "invalid body"})
    item_id = db.insert(body.metadata, body.category, body.embedding, get_dist_fn("cosine"))
    return {"id": item_id}


@app.delete("/delete/{item_id}")
def delete(item_id: int):
    ok = db.remove(item_id)
    return {"ok": ok}


@app.get("/items")
def items():
    return [
        {
            "id": v.id,
            "metadata": v.metadata,
            "category": v.category,
            "embedding": [round(float(x), 4) for x in v.emb],
        }
        for v in db.all()
    ]


@app.get("/benchmark")
def benchmark(v: str = Query(""), k: int = 5, metric: str = "cosine"):
    q = parse_vec(v)
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"})
    b = db.benchmark(q, k, metric)
    return {
        "bruteforceUs": b.bf_us,
        "kdtreeUs": b.kd_us,
        "hnswUs": b.hnsw_us,
        "itemCount": b.n,
    }


@app.get("/hnsw-info")
def hnsw_info():
    return db.hnsw_info()


# ── document + RAG endpoints ────────────────────────────────────────────

@app.post("/doc/insert")
def doc_insert(body: DocInsertBody):
    if not body.title or not body.text:
        return JSONResponse({"error": "need title and text"})

    chunks = chunk_text(body.text, 250, 30)
    ids = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if not emb:
            return JSONResponse({"error": embed_error()})
        chunk_title = f"{body.title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else body.title
        ids.append(doc_db.insert(chunk_title, chunk, emb))

    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()}


@app.delete("/doc/delete/{item_id}")
def doc_delete(item_id: int):
    ok = doc_db.remove(item_id)
    return {"ok": ok}


@app.get("/doc/list")
def doc_list():
    docs = doc_db.all()
    out = []
    for d in docs:
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        out.append({
            "id": d.id,
            "title": d.title,
            "preview": preview,
            "words": d.text.count(" ") + 1,
        })
    return out


@app.post("/doc/search")
def doc_search(body: DocSearchBody):
    if not body.question:
        return JSONResponse({"error": "need question"})
    q_emb = ollama.embed(body.question)
    if not q_emb:
        return JSONResponse({"error": embed_error()})
    hits = doc_db.search(q_emb, body.k)
    return {
        "contexts": [
            {"id": item.id, "title": item.title, "distance": round(d, 4)}
            for d, item in hits
        ]
    }


@app.post("/doc/ask")
def doc_ask(body: DocAskBody):
    if not body.question:
        return JSONResponse({"error": "need question"})

    q_emb = ollama.embed(body.question)
    if not q_emb:
        return JSONResponse({"error": embed_error()})

    hits = doc_db.search(q_emb, body.k)

    ctx_text = ""
    for i, (_, item) in enumerate(hits):
        ctx_text += f"[{i+1}] {item.title}:\n{item.text}\n\n"

    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{ctx_text}Question: {body.question}\n\nAnswer:"
    )

    answer = ollama.generate(prompt)

    return {
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [
            {"id": item.id, "title": item.title, "text": item.text, "distance": round(d, 4)}
            for d, item in hits
        ],
        "docCount": doc_db.size(),
    }


@app.get("/status")
def status():
    up = ollama.is_available()
    return {
        "ollamaAvailable": up,
        "provider": PROVIDER_NAME,
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": doc_db.size(),
        "docDims": doc_db.get_dims(),
        "demoDims": DIMS,
        "demoCount": db.size(),
    }


@app.get("/stats")
def stats():
    return {
        "count": db.size(),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    }


# ── frontend ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return INDEX_HTML_PATH.read_text(encoding="utf-8")


def main():
    port = int(os.environ.get("PORT", 8080))
    ollama_up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===")
    print(f"http://localhost:{port}")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(f"{PROVIDER_NAME}: {'ONLINE' if ollama_up else 'OFFLINE'}")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()