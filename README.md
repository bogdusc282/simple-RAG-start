# simple RAG start

A small, self-contained **RAG** (Retrieval-Augmented Generation) project written in Python. It lets you ask questions about a text document and get answers grounded in that document — using **local AI models** via [Ollama](https://ollama.com), with no cloud API keys required.

For terminology used throughout this project, see the [Key concepts](#key-concepts) section below.

---

## What does this project do?

Given a text document, you can ask questions such as:

- *"What is this document about?"*
- *"What are the pre-conditions described in the text?"*
- *"Summarize the main points from a specific section."*

A plain chatbot (like ChatGPT) only knows what it was trained on. It has **not** read your document. **RAG fixes this** by:

1. **Reading** your document
2. **Finding** the most relevant passages for your question
3. **Sending** those passages to a language model along with your question
4. **Generating** an answer based on your document — not on guesswork

The app ships with two sample plain-text documents: a **short excerpt** (`input.txt`) and a **longer document** (`input10.txt`). Pick either one from the **Source document** dropdown in the UI.

```
┌──────────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  input.txt or    │ ──▶ │ Split into   │ ──▶ │  Embeddings │ ──▶ │ Vector store │
│  input10.txt     │     │   chunks     │     │  (numbers)  │     │  (in memory) │
└──────────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                                                                      │
Your question ──▶ embed question ──▶ find similar chunks ◀───────────┘
                                              │
                                              ▼
                                    ┌──────────────────┐
                                    │  Llama 3.2 (LLM) │
                                    │  generates answer│
                                    └──────────────────┘
```

---

## Key concepts

| Term | Description |
|------|-------------------|
| **LLM** (Large Language Model) | An AI that reads and writes text. Examples: Llama, GPT. It predicts the next word to form sentences. |
| **RAG** | Retrieval-Augmented Generation. A technique that *retrieves* relevant text first, then *generates* an answer using that text as context. |
| **Embedding** | A list of numbers that represents the *meaning* of a piece of text. Similar meanings → similar numbers. Used to find relevant document chunks. |
| **Chunk** | A small piece of a long document. LLMs have limited context windows, so we split documents into chunks and search among them. |
| **Ollama** | A tool that runs AI models **locally** on your computer. No internet or API key needed after setup. |
| **Llama 3.2** | Meta's open-source language model. We use it here to write answers. |
| **nomic-embed-text** | An open embedding model from [Nomic AI](https://www.nomic.ai/), pulled through Ollama. Used only to create search vectors — it does not write answers. |
| **Cosine similarity** | A math score (0 to 1) measuring how similar two embeddings are. Higher = more relevant chunk. |
| **top-k** | How many of the best-matching chunks to send to the LLM. Default: 3. |

---

## What you need before starting

### 1. Python 3.10 or newer

Check your version:

```bash
python3 --version
```

### 2. Ollama

Install from [https://ollama.com](https://ollama.com), then verify:

```bash
ollama --version
```

Ollama must be **running** in the background (it usually starts automatically after install).

### 3. Two AI models

This project uses two models for two different jobs:

| Model | Role | Why two models? |
|-------|------|-----------------|
| `llama3.2` | Writes answers | Good at reasoning and natural language |
| `nomic-embed-text` | Finds relevant text | Optimized for semantic search (cheaper & faster for embeddings) |

**Where does `nomic-embed-text` come from, and where does it run?**

The model is published by Nomic AI and packaged for [Ollama](https://ollama.com/library/nomic-embed-text). You download it once with `ollama pull nomic-embed-text`; Ollama stores it on your machine like any other local model.

At runtime it is **not** executed inside Python or Streamlit. `rag.py` sends each chunk (and your question) to the **Ollama service** running on your computer via `ollama.embed()`. Ollama loads the model and returns the embedding vectors. That is the same local setup as `llama3.2` — no cloud API, no separate embedding service.

Download them once:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Check they are installed:

```bash
ollama list
```

You should see both models in the list.

---

## Installation

### Step 1 — Clone or open the project folder

```bash
cd "/path/to/simple RAG start"
```

### Step 2 — Create a virtual environment

A virtual environment keeps this project's Python packages isolated from the rest of your system.

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

Your terminal prompt should now show `(.venv)`.

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

This installs:

- **streamlit** — builds the web UI
- **ollama** — Python client to talk to Ollama
- **numpy** — fast math for similarity search

---

## Running the app

Make sure your virtual environment is active and Ollama is running, then:

```bash
streamlit run app.py
```

Your browser should open automatically at `http://localhost:8501`.

If it does not, open that URL manually.

### Using the UI

1. Choose a document in **Source document** (`input.txt` or `input10.txt`). Switching documents re-indexes the selected file.
2. Wait for the green message: *"Indexed N chunks from …"* (shows the selected document name)
3. Type a question in the text box
4. Optionally adjust **"Number of context chunks"** (1–5). More chunks = more context, but also more noise.
5. Click **Ask**
6. Read the **Answer** and the **Retrieved context** sections below it

The retrieved context shows exactly which parts of the document the system used. This is useful for checking whether the answer is trustworthy.

---

## Source documents

Two sample `.txt` files are included for trying the pipeline. Select either one in the **Source document** dropdown at the top of the app.

| File | Size | Best for |
|------|------|----------|
| **`input.txt`** | ~5 KB | Quick demos and focused Q&A on a short document |
| **`input10.txt`** | ~80 KB | Testing retrieval across a longer, multi-topic document |

Replace either file with your own plain text, or add another `.txt` file and register it in `AVAILABLE_DOCUMENTS` in `app.py`:

```python
AVAILABLE_DOCUMENTS = {
    "input.txt": PROJECT_DIR / "input.txt",
    "input10.txt": PROJECT_DIR / "input10.txt",
    "my-doc.txt": PROJECT_DIR / "my-doc.txt",
}
```

After changing files, reload the app in the browser — Streamlit re-indexes on reload. Switching the **Source document** dropdown also triggers re-indexing for that file.

Tips for good results:

- Use clear, well-structured text (headings and paragraphs help)
- Plain `.txt` is supported
- Very short documents (< 1 paragraph) may not benefit much from RAG

---

## Project structure

```
simple RAG start/
├── input.txt          # Knowledge base option 1
├── input10.txt        # Knowledge base option 2
├── rag.py             # Core RAG logic: chunking, search, generation
├── app.py             # Streamlit web interface
├── requirements.txt   # Python package list
├── README.md          # This file
└── .venv/             # Virtual environment (created by you, not in git)
```

---

## How it works (step by step)

All the logic lives in `rag.py`. Here is what happens when you ask a question.

### Phase 1 — Indexing (happens once at startup)

```python
rag = SimpleRAG("input.txt")  # or "input10.txt", or any path
rag.load_and_index()
```

1. **Read** the selected document as a single string
2. **Chunk** the text into overlapping pieces (~500 characters each, 100-character overlap)
3. **Embed** each chunk: `rag.py` calls `ollama.embed(model="nomic-embed-text", …)` → Ollama runs the model locally and returns a list of numbers per chunk
4. **Store** all embeddings in memory (a NumPy array)

### Phase 2 — Querying (happens each time you ask)

```python
answer, results = rag.query("What are the pre-conditions?", top_k=3)
```

1. **Embed** your question the same way
2. **Compare** the question embedding to every chunk embedding (cosine similarity)
3. **Select** the top `k` most similar chunks (default: 3)
4. **Build a prompt** containing those chunks + your question
5. **Send** the prompt to `llama3.2`, which writes the final answer
6. **Return** the answer and the retrieved chunks (for transparency)

### Why chunking?

Language models can only read a limited amount of text at once (the "context window"). Chunking lets us search a large document efficiently and send only the relevant parts to the model.

### Why overlap?

Chunks overlap by 100 characters so that sentences split across a boundary are not lost entirely from both neighboring chunks.

## Example questions to try

### With `input.txt` (short document)

| Question | What to expect |
|----------|----------------|
| *What is this document about?* | A summary drawn from the opening sections |
| *What are the pre-conditions?* | Facts from the pre-conditions section |
| *What happens in the service flow?* | Step-by-step details from the document |
| *What are the post-conditions?* | Outcomes described at the end of the flow |

### With `input10.txt` (longer document)

| Question | What to expect |
|----------|----------------|
| *What topics does this document cover?* | An overview spanning multiple sections |
| *What are the pre-conditions for edge resource exposure?* | Details from the matching section |
| *Summarize the connected vehicles topic* | Content from the relevant passage |
| *What requirements are listed near the end of a section?* | Retrieved bullets or numbered items |

If the answer seems wrong, look at the **Retrieved context** — the system may have picked the wrong chunks. Try increasing the number of context chunks.

---

## Customization

Open `rag.py` and adjust the constants at the top:

```python
LLM_MODEL = "llama3.2"          # Change to another Ollama chat model
EMBED_MODEL = "nomic-embed-text" # Change to another Ollama embedding model
DEFAULT_TOP_K = 3               # Default number of chunks retrieved
CHUNK_SIZE = 500                # Characters per chunk
CHUNK_OVERLAP = 100             # Overlap between consecutive chunks
```

After changing models, pull the new model with `ollama pull <model-name>` and restart the app.

---

## Running without the UI (Python script)

You can use the RAG engine directly from a script or the Python REPL:

```python
from pathlib import Path
from rag import SimpleRAG

document = Path("input10.txt")  # or Path("input.txt")
rag = SimpleRAG(document)
print(f"Indexed {rag.load_and_index()} chunks")

answer, results = rag.query("What are the post-conditions?")
print(answer)
for r in results:
    print(f"  [{r.score:.3f}] {r.chunk.text[:80]}...")
```

---

## Troubleshooting

### "Missing Ollama models"

Run:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### "Connection refused" or Ollama errors

Make sure Ollama is running:

```bash
ollama list
```

If that fails, start the Ollama app or service on your machine.

### Slow first response

The first query after startup is slower because models are loaded into memory. Subsequent queries are faster.

### Answer is vague or says "I don't have enough information"

- The answer may genuinely not be in the document
- Try increasing **context chunks** in the UI
- Check **Retrieved context** — if the right passage is missing, the chunk size or overlap may need tuning

### `pip install` fails with "externally-managed-environment"

Always use the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Streamlit port already in use

Run on a different port:

```bash
streamlit run app.py --server.port 8502
```

---

## What this project does NOT do (and why)

This project intentionally keeps scope narrow:

| Not included | Why |
|--------------|-----|
| Database / vector store (e.g. Chroma, Pinecone) | Embeddings are kept in RAM — sufficient for one document at a time |
| PDF / Word parsing | Only plain `.txt` for now |
| Chat history | Each question is independent |
| Cloud APIs (OpenAI, etc.) | Everything runs locally via Ollama |
| Fine-tuning | RAG avoids retraining models entirely |

---

## Possible extensions

1. **Add or swap documents** — edit `input.txt` / `input10.txt`, or extend `AVAILABLE_DOCUMENTS` in `app.py`
2. **Tune `top_k`** — adjust how many chunks are passed to the LLM
3. **Refine prompts** — edit the system message in `rag.py`
4. **Add a vector database** — [ChromaDB](https://www.trychroma.com/) persists embeddings across restarts
5. **Support PDFs** — libraries like `pypdf` can extract text before chunking
6. **Further reading** — [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/)

---

## Quick reference

```bash
# One-time setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text

# Every time you want to use the app
source .venv/bin/activate
streamlit run app.py
```

---

## License

Use and modify this project freely.

---

## Advanced

### How cosine similarity is implemented here

Cosine similarity is computed in `rag.py` inside `SimpleRAG._cosine_similarity()` using NumPy:

```python
query_norm = query / (np.linalg.norm(query) + 1e-10)
matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
return matrix_norm @ query_norm
```

What this does step by step:

1. **Normalize the query embedding** (`query_norm`) to unit length.
2. **Normalize every chunk embedding** (`matrix_norm`) row-wise to unit length.
3. **Compute dot products** between each normalized chunk vector and the normalized query vector with `matrix_norm @ query_norm`.

Because both sides are normalized, each dot product equals cosine similarity:

\[
\cos(\theta) = \frac{a \cdot b}{\|a\|\|b\|}
\]

### Relation to semantic search

In this project, **semantic search** means retrieving chunks by meaning (embedding space), not by exact keyword match.

- `nomic-embed-text` converts the query and each chunk into embeddings.
- Cosine similarity scores how close those embeddings are in direction.
- Higher score means "more semantically related," so that chunk ranks higher.

So cosine similarity is the **ranking metric** inside semantic search, while semantic search is the full pipeline (embed -> score -> rank -> retrieve top-k).

Practical notes for this implementation:

- The `+ 1e-10` term avoids division-by-zero if a vector norm is extremely small.
- The output is one score per chunk (`np.ndarray` shape `(num_chunks,)`).
- In `query()`, scores are sorted descending with `np.argsort(scores)[::-1][:top_k]` to select the most relevant chunks.
