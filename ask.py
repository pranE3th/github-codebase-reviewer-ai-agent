"""Search the index for chunks relevant to a question. No LLM yet - retrieval only."""

import pickle
import sys
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("index.pkl", "rb") as fh:
    data = pickle.load(fh)

chunks = data["chunks"]
embeddings = np.array(data["embeddings"])


def search(question, top_k=5):
    q = model.encode(question)
    q = q / np.linalg.norm(q)                                    # normalize the question
    matrix = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)  # normalize every chunk, at once
    scores = matrix @ q                                          # dot product of question vs every chunk, in one shot
    best = np.argsort(scores)[::-1][:top_k]                      # indices of the top 5 scores, highest first
    return [(chunks[i], scores[i]) for i in best]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    for rank, (chunk, score) in enumerate(search(question), 1):
        print(f"\n--- #{rank}  score={score:.3f} ---")
        print(f"{chunk['file_path']}  lines {chunk['start_line']}-{chunk['end_line']}")
        print(chunk["content"][:600])