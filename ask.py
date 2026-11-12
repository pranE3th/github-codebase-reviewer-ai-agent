"""
Search the FAISS index for chunks relevant to a question.
Updated to use FAISS instead of raw numpy cosine similarity.

Why FAISS over raw numpy?
  - Same result for small data, but FAISS scales to millions of vectors
  - Industry standard — the keyword matters on a resume
  - Built-in normalization, GPU support, approximate search when needed
"""

import json
import sys

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "chunks.json"
INDEX_FILE = "index.faiss"
EMBED_MODEL = "all-MiniLM-L6-v2"

model = SentenceTransformer(EMBED_MODEL)

# Load chunks and FAISS index
with open(CHUNKS_FILE, "r", encoding="utf-8") as fh:
    chunks = json.load(fh)

index = faiss.read_index(INDEX_FILE)


def search(question, top_k=5):
    """
    Embed the question, then find the top_k most similar chunks.
    Returns list of (chunk_dict, score) tuples.
    """
    q = model.encode(question)
    q = np.array([q], dtype="float32")   # FAISS expects a 2D array
    faiss.normalize_L2(q)                 # normalize so dot product = cosine

    scores, indices = index.search(q, top_k)  # FAISS does the search

    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):  # safety check
            results.append((chunks[idx], float(scores[0][i])))
    return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    for rank, (chunk, score) in enumerate(search(question), 1):
        print(f"\n--- #{rank}  score={score:.3f} ---")
        print(f"{chunk['file_path']}  lines {chunk['start_line']}-{chunk['end_line']}  [{chunk.get('node_type', '?')}]")
        print(chunk["content"][:600])
