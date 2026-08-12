# VectorDB (Python) — Build a Vector Database from Scratch

A fully working **Vector Database** built from scratch in Python with a web UI.
Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, plus a **RAG pipeline** powered by a local LLM via Ollama.

> Originally built as a C++ project, then ported to Python (FastAPI + NumPy) to show the same "how does Pinecone/Weaviate/Chroma actually work under the hood" internals — but in a language ML/AI folks live in day to day.

![VectorDB UI](assets/index.PNG)
*(Add a screenshot of your running app here — see [Adding a Screenshot](#adding-a-screenshot) below)*

---

## What This Project Does

| Feature | Description |
|---|---|
| **3 Search Algorithms** | HNSW (production-grade), KD-Tree, Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | 20 pre-loaded semantic vectors across 4 categories (CS, Math, Food, Sports) |
| **2D PCA Scatter Plot** | Live visualization of semantic space — watch clusters form |
| **Real Document Embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768D) |
| **RAG Pipeline** | Ask questions about your documents → HNSW retrieves context → local LLM answers |
| **Full REST API** | CRUD endpoints: insert, delete, search, benchmark, hnsw-info |
| **No compiler needed** | Pure Python + NumPy — `pip install` and run |

---

## How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Python)                ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** is the same algorithm used by Pinecone, Weaviate, Chroma, and Milvus. It builds a multilayer graph where each layer is progressively sparser — searches start at the top layer and zoom in, achieving O(log N) complexity instead of O(N) for brute force.

---

## Project Structure

```
vectordb-py/
├── server.py                 ← FastAPI app — all REST routes
├── index.html                 ← Frontend (PCA scatter plot, chat UI, benchmark)
├── requirements.txt
├── README.md                   ← This file
└── vectordb/
    ├── __init__.py
    ├── types.py                 ← VectorItem dataclass
    ├── distances.py              ← cosine / euclidean / manhattan
    ├── brute_force.py             ← BruteForce — O(N·d) exact baseline
    ├── kdtree.py                   ← KDTree — axis-aligned partitioning
    ├── hnsw.py                      ← HNSW — the core multilayer graph algorithm
    ├── vector_db.py                  ← VectorDB — wraps all 3 algos (16D demo index)
    ├── document_db.py                 ← DocumentDB — HNSW over real Ollama embeddings (768D)
    ├── chunker.py                      ← chunk_text() — overlapping 250-word chunking
    ├── ollama_client.py                 ← OllamaClient — wraps Ollama's REST API
    └── demo_data.py                      ← 20 pre-loaded demo vectors
```

### Architecture

```
BruteForce          O(N·d)      Exact, baseline
KDTree               O(log N)    Exact, axis-aligned partitioning
HNSW                  O(log N)    Approximate, multilayer small-world graph

VectorDB              Unified interface over all 3 (16D demo vectors)
DocumentDB              HNSW-only index for real Ollama embeddings (768D)
OllamaClient              HTTP client → /api/embeddings + /api/generate
```

---

## Prerequisites

You need **2 things**:

1. **Python 3.9+**
2. **Ollama** (optional — only needed for the Documents / Ask AI / RAG tabs; the Search tab works without it)

No C++ compiler, no build step.

---

## Setup

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/vectordb-py.git
cd vectordb-py
```

*(Replace `YOUR_USERNAME` with your actual GitHub username)*

### Step 2 — Install dependencies

It's recommended to use a virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

pip install -r requirements.txt
```

If you're not using a venv and hit an "externally managed environment" error on Linux:

```bash
pip install -r requirements.txt --break-system-packages
```

### Step 3 — (Optional) Install Ollama for RAG features

The **Documents** and **Ask AI** tabs need Ollama running locally with two models pulled.

1. Go to **https://ollama.com** and download/install for your OS
2. Pull the two required models:
   ```bash
   ollama pull nomic-embed-text
   ```
   *(~274 MB — the embedding model)*
   ```bash
   ollama pull llama3.2
   ```
   *(~2 GB — the language model)*
3. Verify:
   ```bash
   ollama list
   ```
   You should see both models listed.
4. Ollama usually starts automatically in the background after install. If not:
   ```bash
   ollama serve
   ```

> **Minimum specs for Ollama:** 8GB RAM recommended. The models use ~3GB total.

### Step 4 — Run the server

```bash
python server.py
```

You should see:

```
=== VectorDB Engine (Python) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

Open your browser and go to:

```
http://localhost:8080
```

FastAPI also gives you free interactive API docs at `http://localhost:8080/docs`.

---

## Using the Application

### Tab 1: Search (Demo Vectors)

*Works without Ollama.*

- Type any concept in the search box: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose your algorithm: **HNSW**, **KD-Tree**, or **Brute Force**
- Choose distance metric: **Cosine**, **Euclidean**, or **Manhattan**
- Click **⚡ SEARCH** — results appear with distances, the matching point glows on the scatter plot
- Click **▶ COMPARE ALL ALGOS** to run all 3 algorithms and compare their speed

**The scatter plot** shows all 20 vectors projected to 2D using PCA. Notice how the 4 semantic categories (CS, Math, Food, Sports) form distinct clusters — this is what "semantic similarity" looks like visually.

### Tab 2: Documents (Real Embeddings)

*Requires Ollama.*

This uses Ollama to generate **real 768-dimensional embeddings** from any text.

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste any text — lecture notes, textbook paragraphs, Wikipedia articles
3. Click **⚡ EMBED & INSERT**
4. Long documents are automatically split into overlapping 250-word chunks
5. Each chunk gets its own embedding and is stored in the document HNSW index

### Tab 3: Ask AI (RAG Pipeline)

*Requires Ollama.*

1. Make sure you have inserted some documents in Tab 2 first
2. Type a question about your documents
3. Click **🤖 ASK AI**

What happens behind the scenes:

```
1. Your question → embedded with nomic-embed-text (768D vector)
2. HNSW search → finds top-k most semantically similar chunks
3. Retrieved chunks → sent as context to llama3.2
4. llama3.2 → generates an answer based on your documents
```

The answer streams in with a typewriter effect. Click the **context chips** to see exactly which chunks the AI used and their similarity distance.

---

## REST API Reference

The server exposes a full REST API at `http://localhost:8080`.

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/{id}` | Delete by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all 3 algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer stats |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document |
| `GET` | `/doc/list` | — | List all stored documents |
| `DELETE` | `/doc/delete/{id}` | — | Delete document chunk |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieval only (used by the UI to update the map) |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Full RAG: retrieve + generate |
| `GET` | `/status` | — | Ollama status and model info |

### Example: Search via curl

```bash
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

### Example: Insert a demo vector via curl

```bash
curl -X POST http://localhost:8080/insert \
  -H "Content-Type: application/json" \
  -d '{"metadata":"Merge Sort: divide and conquer sorting","category":"cs","embedding":[0.9,0.85,0.8,0.75,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]}'
```

### Example: Ask a question via curl

```bash
curl -X POST http://localhost:8080/doc/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is dynamic programming?","k":3}'
```

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)

Nodes are inserted into a multilayer graph. Each node randomly gets assigned a maximum layer. Layer 0 has all nodes with many connections; higher layers have exponentially fewer nodes with longer-range connections.

**Insert:** Start at the top layer, greedily find the nearest node, drop a layer, repeat. At each layer from the node's assigned max down to 0, run a beam search (`ef_construction=200`) and connect to the `M` nearest neighbors bidirectionally, pruning over-full neighbor lists back down to `M` (or `M0` at layer 0).

**Search:** Same greedy descent from the top layer. At layer 0, expand to `ef` nearest candidates using a bounded priority queue.

**Why it's fast:** The upper layers act like a highway — you quickly get to the right neighborhood, then zoom in at layer 0.

### KD-Tree (K-Dimensional Tree)

Binary space partitioning. Each node splits space along one dimension (cycling through all dimensions with tree depth). Search prunes entire subtrees when the closest possible point in that subtree can't beat the current best — the "ball within hyperslab" check.

**Weakness:** Degrades with high dimensions (curse of dimensionality). Works well for ≤20D, becomes close to brute force at 768D — which is why `DocumentDB` never uses KD-Tree for the 768D document embeddings, only HNSW (with brute-force fallback for very small collections).

### Why HNSW Wins at High Dimensions

KD-Tree pruning relies on axis-aligned distance bounds. In high dimensions, almost all the space is near the boundary of the hypersphere — no subtrees get pruned. HNSW's graph-based approach doesn't have this problem.

---

## Notes on the Python Port

This is a faithful, class-for-class port of the original C++ implementation:

| Original (C++) | Python |
|---|---|
| `httplib.h` HTTP server | FastAPI + uvicorn |
| Hand-rolled JSON string building | Pydantic models / dict → JSON |
| `std::vector<float>` + manual loops | NumPy arrays |
| `std::priority_queue` | Python's `heapq` |
| `std::unordered_map` | Python `dict` |
| `std::mutex` | `threading.Lock` |
| g++ compile step | none — just run it |

The algorithms themselves — HNSW's layer assignment, beam search, and neighbor pruning; KD-Tree's axis-cycling splits and hyperslab pruning; brute force — are unchanged in logic. One minor difference: the C++ version seeds `std::mt19937` with `42` for HNSW's random level assignment, while this port seeds Python's `random.Random(42)`. Both are deterministic per run, but the two RNG streams differ, so graph *shape* (which nodes land on which layers) won't be bit-identical between the two implementations — the algorithm's behavior and complexity guarantees are the same.

---

## Common Issues

| Problem | Fix |
|---|---|
| `Ollama: OFFLINE` in header | Run `ollama serve` in a terminal |
| `ModuleNotFoundError: fastapi` | `pip install -r requirements.txt` |
| "externally managed environment" pip error | `pip install -r requirements.txt --break-system-packages`, or use a venv |
| Embedding takes forever | Ollama is downloading the model on first use, wait a couple minutes |
| Port 8080 already in use | **Linux/macOS:** `lsof -i :8080` then `kill <pid>` · **Windows:** `netstat -ano \| findstr 8080` then `taskkill /PID <pid> /F` |
| LLM answer is slow | Normal — llama3.2 takes 10–30s on a laptop CPU. Use `llama3.2:1b` for faster answers |

### Use a Smaller/Faster LLM

If llama3.2 is too slow on your machine, switch to the 1B model:

```bash
ollama pull llama3.2:1b
```

Then edit `vectordb/ollama_client.py`:

```python
self.gen_model = "llama3.2:1b"   # change this
```

Restart the server.

---

## Adding a Screenshot

To make the README look good on GitHub:

1. Take a screenshot of the app running at `http://localhost:8080` (ideally with a search result and the scatter plot populated)
2. Create an `assets/` folder in the repo and save it as `assets/screenshot.png`
3. The `![VectorDB UI](assets/screenshot.png)` line near the top of this README will automatically pick it up

---

## License

MIT — use this however you want.