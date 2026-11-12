"""
RAG pipeline: retrieve relevant code chunks, then ask the LLM to answer.
This is the bridge between ask.py (retrieval) and ai.py (LLM).
"""

import sys
from ask import search          # reuse the search function you already built
from ai import client, MODEL    # reuse the LLM client we just set up


def build_context(chunks_with_scores):
    """
    Take the retrieved chunks and format them into a string the LLM can read.

    Why a separate function? Later we might change how we format context
    (add line numbers, truncate long chunks, etc.) — one place to change.
    """
    pieces = []
    for chunk, score in chunks_with_scores:
        pieces.append(
            f"--- {chunk['file_path']} (lines {chunk['start_line']}-{chunk['end_line']}, "
            f"relevance: {score:.2f}) ---\n"
            f"{chunk['content']}"
        )
    return "\n\n".join(pieces)


def ask_with_context(question, top_k=5):
    """
    The full RAG pipeline in one function:
    1. Retrieve relevant chunks
    2. Build a prompt with those chunks as context
    3. Send to LLM
    4. Return the answer
    """
    # Step 1: Retrieve
    results = search(question, top_k=top_k)
    context = build_context(results)

    # Step 2: Build the prompt
    # This is called a "system prompt" — it tells the LLM HOW to behave.
    # The user's question goes in the "user" message.
    system_prompt = (
        "You are a code expert. The user will ask a question about a codebase. "
        "Below is the relevant source code retrieved from the repository.\n\n"
        "Rules:\n"
        "- Answer based ONLY on the code provided below. Do not guess.\n"
        "- If the code doesn't contain enough info to answer, say so.\n"
        "- Reference specific file names and line numbers when possible.\n\n"
        f"Retrieved code:\n\n{context}"
    )

    # Step 3: Send to LLM
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_tokens=1024,
    )

    # Step 4: Return the answer
    return response.choices[0].message.content


# --- Run it ---
if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")

    print(f"\n🔍 Searching for relevant code...")
    print(f"📤 Sending to LLM...")
    print(f"\n💬 Answer:\n")
    print(ask_with_context(question))
