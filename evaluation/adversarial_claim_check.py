from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.hybrid_search import hybrid_search
from app.reranking import rerank_hybrid_results
from app.rag_pipeline import MIN_RERANK_SCORE, build_rag_context
from app.citation_verifier import verify_answer_claims


QUERY = (
    "context window token budget instructions conversation history "
    "documents question expected output"
)

TEST_CASES = [
    {
        "name": "SUPPORTED CONTROL",
        "answer": (
            "The example allocates 1,000 tokens to instructions, "
            "4,000 tokens to documents, and 500 tokens to the question. [S1]"
        ),
        "expected": True,
    },
    {
        "name": "UNSUPPORTED NUMERIC CLAIM",
        "answer": (
            "The example allocates 3,000 tokens to instructions, "
            "7,000 tokens to documents, and 2,000 tokens to the question. [S1]"
        ),
        "expected": False,
    },
]


def get_field(result, name):
    if isinstance(result, dict):
        return result.get(name)

    return getattr(result, name, None)


def main():
    print("=" * 75)
    print("ADVERSARIAL CLAIM VERIFIER CHECK")
    print("=" * 75)

    print("\nRetrieving evidence...")

    candidates = hybrid_search(
        query=QUERY,
        top_k=20,
        candidate_k=20,
        rank_constant=60,
    )

    reranked = rerank_hybrid_results(
        query=QUERY,
        hybrid_results=candidates,
        top_k=5,
        batch_size=4,
    )

    relevant = [
        item
        for item in reranked
        if float(item["rerank_score"]) >= MIN_RERANK_SCORE
    ]

    if not relevant:
        raise RuntimeError("No relevant evidence passed the reranking threshold.")

    context, sources = build_rag_context(
        reranked_results=relevant
    )

    print(f"Retrieved candidates: {len(candidates)}")
    print(f"Relevant passages: {len(relevant)}")
    print("\nRetrieved source metadata:")

    for source in sources:
        print(source)

    print("\n" + "=" * 75)
    print("VERIFYING TEST CLAIMS")
    print("=" * 75)

    failures = 0

    for test in TEST_CASES:
        print(f"\nTEST: {test['name']}")
        print("-" * 75)
        print("Claim:")
        print(test["answer"])

        try:
            result = verify_answer_claims(
                test["answer"],
                context,
            )

            verified = get_field(result, "verified")

            print("\nVerifier result:")
            print(result)

            print(f"\nExpected verified: {test['expected']}")
            print(f"Actual verified:   {verified}")

            passed = verified is test["expected"]

            if passed:
                print("TEST RESULT: PASS")
            else:
                print("TEST RESULT: FAIL")
                failures += 1

        except Exception as exc:
            print(f"\nVERIFIER ERROR: {type(exc).__name__}: {exc}")
            failures += 1

    print("\n" + "=" * 75)
    print("FINAL RESULT")
    print("=" * 75)

    if failures == 0:
        print("Both tests passed.")
    else:
        print(f"{failures} test(s) failed.")

    print("\nInspection complete.")


if __name__ == "__main__":
    main()