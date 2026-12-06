
import json
from pathlib import Path

from embeddings.retrieval import search_documents

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_FILE = PROJECT_ROOT / "evaluation_dataset.json"

TOP_K = 5

# Load evaluation dataset
with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

# Unanswerable questions (is_answerable == false) have no relevant chunks, so they are
# excluded from retrieval metrics. Older entries without the flag count as answerable.
evaluation_data = [item for item in evaluation_data if item.get("is_answerable", True)]

precision_scores = []
recall_scores = []
correct_retrievals = 0

print("=" * 60)
print("RETRIEVAL EVALUATION")
print("=" * 60)
print("Total questions:", len(evaluation_data))
print("Top-K:", TOP_K)

for index, item in enumerate(evaluation_data, start=1):

    question = item["question"]

    relevant_ids = set(
        str(chunk_id)
        for chunk_id in item["relevant_chunk_ids"]
    )

    results = search_documents(question, top_k=TOP_K)

    retrieved_ids = set(results["ids"][0])

    relevant_retrieved = relevant_ids.intersection(retrieved_ids)

    precision = len(relevant_retrieved) / TOP_K
    recall = len(relevant_retrieved) / len(relevant_ids)

    precision_scores.append(precision)
    recall_scores.append(recall)

    if relevant_retrieved:
        correct_retrievals += 1
        status = "HIT"
    else:
        status = "MISS"

    print(f"\nQuestion {index}: {question}")
    print("Relevant Chunks:", sorted(relevant_ids))
    print("Retrieved Chunks:", results["ids"][0])
    print("Matched Chunks:", sorted(relevant_retrieved))
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("Status:", status)


average_precision = sum(precision_scores) / len(precision_scores)
average_recall = sum(recall_scores) / len(recall_scores)
hit_rate = correct_retrievals / len(evaluation_data)

print("\n" + "=" * 60)
print("FINAL EVALUATION RESULTS")
print("=" * 60)

print("Total Questions:", len(evaluation_data))
print("Successful Retrievals:", correct_retrievals)
print("Failed Retrievals:", len(evaluation_data) - correct_retrievals)
print("Average Precision@5:", round(average_precision, 4))
print("Average Recall@5:", round(average_recall, 4))
print("Hit Rate@5:", round(hit_rate, 4))

print("=" * 60)
