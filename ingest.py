"""
AST-aware ingestion: chunk Python files by function/class boundaries,
never splitting mid-function. Then embed and save to a FAISS index.

Why AST-aware?
  Python's `ast` module parses code into a tree of nodes — each function,
  class, or top-level statement is a node with a start line and end line.
  We chunk along those real boundaries instead of arbitrary line counts.

Why FAISS instead of pickle?
  pickle + numpy cosine similarity works, but FAISS is a purpose-built
  vector search library. It's faster, uses less memory, and is the industry
  standard. It's also a keyword you want on your resume.
""" 

import ast
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- Config ---
CHUNKS_FILE = "chunks.json"
INDEX_FILE = "index.faiss"          # FAISS index replaces index.pkl
EMBED_MODEL = "all-MiniLM-L6-v2"   # 384-dimensional embeddings
MAX_CHUNK_LINES = 60                # if a function is longer than this, split it
MIN_CHUNK_LINES = 3                 # skip tiny fragments (imports, blank lines)

model = SentenceTransformer(EMBED_MODEL)


# ──────────────────────────────────────────────
# Step 1: Find files
# ──────────────────────────────────────────────

def find_python_files(repo_path):
    """Walk the repo and return all .py files, skipping hidden dirs."""
    return [p for p in Path(repo_path).rglob("*.py") if ".git" not in p.parts]


# ──────────────────────────────────────────────
# Step 2: AST-aware chunking
# ──────────────────────────────────────────────

def split_node(lines, start, end, file_path, node_type, header=""):
    """Turn one AST node (function, method, or class) into 1+ chunks."""
    node_lines = lines[start:end]
    if len(node_lines) < MIN_CHUNK_LINES:
        return []

    if len(node_lines) <= MAX_CHUNK_LINES:
        return [{
            "file_path": str(file_path),
            "start_line": start + 1,
            "end_line": end,
            "content": header + "\n".join(node_lines),
            "node_type": node_type,
        }]

    # Only fall back to overlapping windows if a single method/function is still huge
    chunks = []
    step = MAX_CHUNK_LINES - 10  # 10-line overlap
    pos = 0
    while pos < len(node_lines):
        window = node_lines[pos:pos + MAX_CHUNK_LINES]
        chunks.append({
            "file_path": str(file_path),
            "start_line": start + pos + 1,
            "end_line": start + pos + len(window),
            "content": header + "\n".join(window),
            "node_type": node_type,
        })
        if pos + MAX_CHUNK_LINES >= len(node_lines):
            break
        pos += step
    return chunks


def get_ast_chunks(source_code, file_path):
    """
    Parse Python source into an AST.
    - Small classes & top-level functions stay whole.
    - Large classes are split into their individual methods (with class name attached).
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return fallback_chunk(source_code, file_path)

    lines = source_code.splitlines()
    chunks = []

    for node in ast.iter_child_nodes(tree):
        if not hasattr(node, "lineno"):
            continue

        start = node.lineno - 1
        end = node.end_lineno

        # If a class is too big, split it into its methods instead of random 60-line slices
        if isinstance(node, ast.ClassDef) and (end - start) > MAX_CHUNK_LINES:
            header = f"# class {node.name}\n"
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    chunks.extend(
                        split_node(
                            lines,
                            child.lineno - 1,
                            child.end_lineno,
                            file_path,
                            f"Method ({node.name})",
                            header=header,
                        )
                    )
        else:
            chunks.extend(
                split_node(lines, start, end, file_path, type(node).__name__)
            )

    return chunks


def fallback_chunk(source_code, file_path):
    """
    Fallback for files that can't be parsed (syntax errors, etc.).
    Same fixed-window approach as your original ingest.py.
    """
    lines = source_code.splitlines()
    chunks = []
    step = MAX_CHUNK_LINES - 10
    pos = 0
    while pos < len(lines):
        window = lines[pos:pos + MAX_CHUNK_LINES]
        if any(line.strip() for line in window):
            chunks.append({
                "file_path": str(file_path),
                "start_line": pos + 1,
                "end_line": pos + len(window),
                "content": "\n".join(window),
                "node_type": "unknown",
            })
        pos += step
    return chunks


# ──────────────────────────────────────────────
# Step 3: Embed and save
# ──────────────────────────────────────────────

def ingest_repo(repo_path):
    """Full pipeline: find files → chunk → embed → save FAISS index."""
    files = find_python_files(repo_path)
    print(f"Found {len(files)} Python files in {repo_path}")

    # Chunk all files
    all_chunks = []
    for f in files:
        try:
            source = f.read_text(encoding="utf-8", errors="ignore")
            all_chunks.extend(get_ast_chunks(source, f))
        except Exception as e:
            print(f"  Skipping {f}: {e}")

    print(f"Split into {len(all_chunks)} chunks (AST-aware)")

    # Save chunk metadata (text + file paths) as JSON
    with open(CHUNKS_FILE, "w", encoding="utf-8") as fh:
        json.dump(all_chunks, fh, indent=2)

    # Embed all chunks
    print("Embedding chunks...")
    texts = [c["content"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Normalize vectors (so FAISS inner-product = cosine similarity)
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    dimension = embeddings.shape[1]  # 384 for MiniLM
    index = faiss.IndexFlatIP(dimension)  # IP = Inner Product (cosine after normalization)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    print(f"Saved FAISS index ({len(all_chunks)} vectors, {dimension}d) to {INDEX_FILE}")


# ──────────────────────────────────────────────
# Run it
# ──────────────────────────────────────────────

if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else "data/requests"
    ingest_repo(repo)
