"""CLI orchestrator connecting Retrieval -> Agent 1 (Answerer) <-> Agent 2 (Checker)."""

import argparse

from agents import AnswererAgent, CheckerAgent, get_groq_client
from retriever import format_chunks_for_prompt, retrieve_chunks


def run_policy_query(question: str, max_retries: int = 2) -> None:
    """Run the 2-agent RAG pipeline for a single user question."""
    chunks = retrieve_chunks(question)
    if not chunks:
        print("\nNo policy chunks found in ChromaDB. Run `python ingest.py` first.")
        return

    chunks_text = format_chunks_for_prompt(chunks)
    print("\n--- Retrieved Top 3 Chunks ---")
    for idx, chunk in enumerate(chunks, start=1):
        print(f"  {idx}. {chunk['source']} (Page {chunk['page']}, distance={chunk['distance']})")

    client = get_groq_client()
    answerer = AnswererAgent(client=client)
    checker = CheckerAgent(client=client)

    draft_answer = ""
    feedback = None
    verification: dict = {}

    for attempt in range(1, max_retries + 2):
        print(f"\n[Agent 1 - Answerer] Attempt {attempt}...")
        draft_answer = answerer.generate_answer(
            question=question,
            chunks_text=chunks_text,
            previous_answer=draft_answer or None,
            checker_feedback=feedback,
        )

        print("[Agent 2 - Checker] Verifying statements against retrieved chunks...")
        verification = checker.verify_answer(
            question=question,
            chunks_text=chunks_text,
            draft_answer=draft_answer,
        )

        if verification["approved"]:
            print("[Agent 2 - Checker] APPROVED.")
            break

        issues = verification.get("issues") or ["Unspecified verification issue."]
        feedback = verification.get("feedback") or "; ".join(issues)
        print("[Agent 2 - Checker] REJECTED. Issues found:")
        for issue in issues:
            print(f"  - {issue}")

        if attempt <= max_retries:
            print("-> Sending feedback back to Agent 1 for revision...")

    print("\n=== Final Policy Answer ===")
    if not verification.get("approved"):
        print("(Warning: Checker could not fully verify all statements after max retries.)\n")
    print(draft_answer)
    print("===========================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-agent Policy Assistant using Groq + ChromaDB.")
    parser.add_argument("-q", "--question", type=str, help="Ask a single question and exit.")
    parser.add_argument("--retries", type=int, default=2, help="Max Answerer-Checker revision loops.")
    args = parser.parse_args()

    if args.question:
        run_policy_query(args.question, max_retries=args.retries)
        return

    print("Policy Assistant ready. Type a question (or 'exit' to quit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        run_policy_query(question, max_retries=args.retries)


if __name__ == "__main__":
    main()
