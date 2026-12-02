
import json
import time
import re
from pathlib import Path

from generation import generate_answer
from generation.citation_validator import validate_citations


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_ROOT / "evaluation_dataset.json"
CHUNKS_PATH = PROJECT_ROOT / "normalized_chunks.json"

DELAY_BETWEEN_REQUESTS = 5
MAX_RETRIES = 3


def load_data():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        all_chunks = json.load(file)

    return dataset, all_chunks


def generate_with_retry(question, chunks):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return generate_answer(question, chunks)

        except Exception as error:
            error_message = str(error)

            if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
                if attempt == MAX_RETRIES:
                    raise

                match = re.search(
                    r"retry in ([\d.]+)s",
                    error_message,
                    re.IGNORECASE
                )

                wait_time = float(match.group(1)) + 2 if match else 60

                print(
                    f"\nRate limit reached. "
                    f"Waiting {wait_time:.0f} seconds "
                    f"before retry {attempt + 1}/{MAX_RETRIES}..."
                )

                time.sleep(wait_time)

            else:
                raise


def main():
    dataset, all_chunks = load_data()

    chunks_by_id = {
        str(chunk["chunk_id"]): chunk
        for chunk in all_chunks
    }

    successful_tests = 0
    failed_tests = 0
    citation_passed = 0
    citation_checked = 0
    missing_citations = 0

    failed_questions = []

    print("=" * 65)
    print("GENERATION EVALUATION")
    print("Total questions:", len(dataset))
    print("=" * 65)

    for index, item in enumerate(dataset, start=1):

        question = item["question"]

        relevant_ids = [
            str(chunk_id)
            for chunk_id in item.get("relevant_chunk_ids", [])
        ]

        retrieved_chunks = [
            chunks_by_id[chunk_id]
            for chunk_id in relevant_ids
            if chunk_id in chunks_by_id
        ]

        missing_ids = [
            chunk_id
            for chunk_id in relevant_ids
            if chunk_id not in chunks_by_id
        ]

        print("\n" + "=" * 65)
        print(f"TEST {index}/{len(dataset)}")
        print("QUESTION:", question)
        print("Retrieved chunks:", len(retrieved_chunks))

        if missing_ids:
            failed_tests += 1
            failed_questions.append({
                "question": question,
                "error": f"Missing chunk IDs: {missing_ids}"
            })

            print("TEST SKIPPED - Missing chunks:", missing_ids)
            continue

        try:
            answer = generate_with_retry(question, retrieved_chunks)

            print("\nREFERENCE ANSWER:")
            print(item["answer"])

            print("\nGENERATED ANSWER:")
            print(answer)

            validation = validate_citations(answer, retrieved_chunks)

            print("\nCITATION VALIDATION:")
            print("Has citations:", validation["has_citations"])
            print("Valid citations:", validation["valid_citations"])
            print("Invalid citations:", validation["invalid_citations"])
            print("All citations valid:", validation["all_valid"])

            successful_tests += 1

            citation_checked += 1

            if validation["has_citations"] and validation["all_valid"]:
                citation_passed += 1
            else:
                if not validation["has_citations"]:
                    missing_citations += 1

        except Exception as error:
            failed_tests += 1
            failed_questions.append({
                "question": question,
                "error": str(error)
            })

            print("\nTEST ERROR:", error)

        if index < len(dataset):
            print(f"\nWaiting {DELAY_BETWEEN_REQUESTS} seconds...")
            time.sleep(DELAY_BETWEEN_REQUESTS)

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print("Total questions:", len(dataset))
    print("Successful tests:", successful_tests)
    print("Failed tests:", failed_tests)
    print("Tests with citations checked:", citation_checked)
    print("Tests with valid citations:", citation_passed)
    print("Tests missing citations:", missing_citations)

    if citation_checked:
        rate = citation_passed / citation_checked * 100
        print(f"Citation validity rate: {rate:.2f}%")

    if failed_questions:
        print("\nFAILED QUESTIONS:")
        for item in failed_questions:
            print("-", item["question"])
            print("  Error:", item["error"])

    print("=" * 65)


if __name__ == "__main__":
    main()
