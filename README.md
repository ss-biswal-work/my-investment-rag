# Local FOMC Financial RAG Assistant

A local Retrieval-Augmented Generation (RAG) system built in Python to query Federal Open Market Committee (FOMC) minutes, economic projections, and monetary policy statements with verifiable source citations.

## How It Works
1. **Document Chunking & Embedding (`build_index.py`):** Extracts text from local PDF filings, splits passages into overlapping 800-character chunks, and generates 384-dimensional semantic vectors locally using `all-MiniLM-L6-v2` saved to `index.npz`.
2. **Semantic Retrieval & Grounded Q&A (`ask.py`):** Converts user questions into embeddings, ranks the top 4 matching excerpts via cosine similarity, and queries a local `mistral` model via Ollama using strict citation rules to prevent hallucination.

## Project Files
- `build_index.py` — Parses PDFs and builds the local `index.npz` vector store.
- `ask.py` — Interactive CLI for querying indexed documents and viewing source similarity scores.
- `requirements.txt` — Python dependencies (`pypdf`, `sentence-transformers`, `numpy`, `ollama`).
- `setup_on_new_pc.bat` — Windows helper script to set up the virtual environment on a new machine.
- `fomc*.pdf` / `monetary*.pdf` — Sample 2026 FOMC meeting minutes, projections, and policy statements.

## Setup & Usage (Windows)
1. **Create and activate a virtual environment:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
