import numpy as np
from ollama import chat
from sentence_transformers import SentenceTransformer

# 1. Load your saved vector library and embedding model once
print("Loading index and embedding model...")
data = np.load("index.npz", allow_pickle=True)
vectors = data["vectors"]
chunks = data["chunks"]
sources = data["sources"]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
print(f"Ready! Loaded {len(chunks)} passages from {len(set(sources))} PDF(s).\n")

# 2. Interactive Q&A loop
while True:
    question = input("Ask a research question (or type 'exit' to quit): ").strip()
    if not question:
        continue
    if question.lower() in {"exit", "quit"}:
        break

    # Convert your question into numbers and find the top 4 closest chunks
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q_vec
    top_indices = np.argsort(scores)[::-1][:4]

    excerpts = []
    for idx in top_indices:
        excerpts.append(f"[{sources[idx]} | Match: {scores[idx]:.2f}]\n{chunks[idx]}")
    context = "\n\n---\n\n".join(excerpts)

    # Ask the local LLM to answer strictly from those excerpts
    print("\nAnalyzing retrieved passages...\n")
    response = chat(
        model="mistral",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an unbiased investment research assistant. "
                    "Answer strictly using ONLY the provided excerpts. "
                    "Cite the exact source filename in brackets for every claim. "
                    "If the excerpts do not contain the answer, say 'Not found in provided excerpts.'"
                ),
            },
            {
                "role": "user",
                "content": f"EXCERPTS:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
        options={"temperature": 0.1},
    )

    print("=== ANSWER ===\n")
    print(response.message.content)
    print("\n=== TOP MATCHED EXCERPTS (EVIDENCE) ===\n")
    print(context)
    print("\n" + "=" * 60 + "\n")