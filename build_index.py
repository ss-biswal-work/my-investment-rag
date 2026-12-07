from pathlib import Path
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

chunks = []
sources = []

# 1. Loop through every PDF in the current folder
for pdf_path in sorted(Path(".").glob("*.pdf")):
    print(f"Reading {pdf_path.name}...")
    reader = PdfReader(pdf_path)
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)

    # 2. Slice into 800-character chunks with a 100-character overlap
    step = 700
    size = 800
    for start in range(0, len(full_text), step):
        # Clean extra line breaks/spaces into single spaces
        piece = " ".join(full_text[start : start + size].split())
        if len(piece) > 80:
            chunks.append(piece)
            sources.append(pdf_path.name)

# 3. Load the local embedding model and convert every chunk into 384 numbers
print("Converting text chunks into vectors...")
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

# 4. Save everything into one searchable file
np.savez(
    "index.npz",
    vectors=vectors,
    chunks=np.array(chunks, dtype=object),
    sources=np.array(sources, dtype=object),
)
print(f"Done! Indexed {len(chunks)} passages from {len(set(sources))} PDFs into index.npz.")