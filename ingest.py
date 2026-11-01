"""Walk the cloned repo, split into chunks, embed them, save to index.pkl."""

import json
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer

REPO_PATH = "data/requests"
CHUNKS_FILE = "chunks.json"
INDEX_FILE = "index.pkl"
CHUNK_LINES = 40
OVERLAP_LINES = 10

model = SentenceTransformer("all-MiniLM-L6-v2") #model used to convert chunks to embeddings


def find_python_files(repo_path):
    return [p for p in Path(repo_path).rglob("*.py") if ".git" not in p.parts]


def chunk_file(path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chunks = []
    step = CHUNK_LINES - OVERLAP_LINES
    start = 0
    while start < len(lines):
        window = lines[start:start + CHUNK_LINES]
        if any(line.strip() for line in window):
            chunks.append({
                "file_path": str(path),
                "start_line": start + 1,
                "end_line": start + len(window),
                "content": "\n".join(window),
            })
        start += step
    return chunks


def main():
    files = find_python_files(REPO_PATH)
    print(f"Found {len(files)} Python files")

    all_chunks = []
    for f in files:
        all_chunks.extend(chunk_file(f))
    print(f"Split into {len(all_chunks)} chunks")

    with open(CHUNKS_FILE, "w", encoding="utf-8") as fh:
        json.dump(all_chunks, fh, indent=2)

    print("Embedding chunks (first run downloads the model, ~90MB, one-time)...")
    embeddings = model.encode(
        [c["content"] for c in all_chunks],
        show_progress_bar=True,
    )

    with open(INDEX_FILE, "wb") as fh:
        pickle.dump({"chunks": all_chunks, "embeddings": embeddings}, fh)

    print(f"Saved {len(all_chunks)} embedded chunks to {INDEX_FILE}")


if __name__ == "__main__":
    main()