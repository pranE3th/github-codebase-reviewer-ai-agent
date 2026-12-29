"""
Eval script for search quality (ask.py).

Runs each question in eval/questions.json through ask.search(question, top_k=5)
and checks whether every expected text appears in the top-5 chunks.

Also counts how many top-5 results came from tests/ (noise).
"""

import json
import os
import sys
from pathlib import Path

# Add project root to Python path so `from ask import search` works
# when running `python eval/run_eval.py` from anywhere.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # ask.py reads chunks.json and index.faiss using relative paths

from ask import search  # noqa: E402

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"
TOP_K = 5


def to_list(value):
    """Allow 'expected' to be either one string or a list of strings."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [v for v in value if isinstance(v, str) and v.strip()]


def is_from_tests(file_path):
    """Return True if a chunk came from a tests/ folder (works on Windows & Linux)."""
    return "tests" in Path(file_path).parts


def main():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as fh:
        all_items = json.load(fh)

    # Skip unfinished empty slots so you can run the script while writing questions
    items = [
        item for item in all_items
        if item.get("question", "").strip() and to_list(item.get("expected", []))
    ]

    if not items:
        print("No filled questions found in eval/questions.json yet.")
        return

    passed = 0
    total_results = 0
    total_from_tests = 0

    print(f"\nRunning eval on {len(items)} question(s) (top_k={TOP_K})...\n")

    for i, item in enumerate(items, 1):
        question = item["question"].strip()
        expected_list = to_list(item["expected"])

        results = search(question, top_k=TOP_K)
        chunks = [chunk for chunk, _score in results]
        combined_text = "\n".join(c["content"] for c in chunks)

        # Count how many of the top-5 results came from tests/
        test_hits = sum(1 for c in chunks if is_from_tests(c["file_path"]))
        total_results += len(chunks)
        total_from_tests += test_hits

        # Check every expected snippet (supports multi-place questions)
        missing = [exp for exp in expected_list if exp not in combined_text]
        ok = len(missing) == 0
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] Q{i}: {question}")
        print(f"       expected: {expected_list}")
        if missing:
            print(f"       missing:  {missing}")
        print(f"       tests/:   {test_hits}/{len(chunks)}")

    print("\n" + "=" * 40)
    print(f"Score:        {passed}/{len(items)}")
    print(f"From tests/:  {total_from_tests}/{total_results}")
    print("=" * 40)

    if len(items) < len(all_items):
        print(
            f"(Note: skipped {len(all_items) - len(items)} empty slot(s) "
            f"in eval/questions.json)"
        )


if __name__ == "__main__":
    main()
