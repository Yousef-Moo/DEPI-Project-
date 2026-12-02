
from embeddings.retrieval import search_documents
from generation import generate_answer
from generation.citation_validator import validate_citations


def run_rag_pipeline(question: str, top_k: int = 5) -> str:

    # Step 1: Validate input
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Step 2: Retrieve relevant chunks
    results = search_documents(question, top_k=top_k)

    retrieved_chunks = []

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if documents and documents[0]:
        metadata_list = metadatas[0] if metadatas else []

        for document, metadata in zip(documents[0], metadata_list):

            if not document or not metadata:
                continue

            source = metadata.get("source")
            pages = metadata.get("page_numbers")

            if not source or pages is None:
                continue

            retrieved_chunks.append({
                "text": document,
                "source": source,
                "page_numbers": pages
            })

    # Step 3: Display retrieved chunks
    print("\nRetrieved Chunks:")

    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\n--- Chunk {i} ---")
        print("Source:", chunk["source"])
        print("Page:", chunk["page_numbers"])
        print("Text:", chunk["text"])

    # Step 4: Generate answer
    answer = generate_answer(question, retrieved_chunks)

    # Step 5: Validate citations
    validation = validate_citations(answer, retrieved_chunks)

    print("\nCitation Validation:")
    print("Has citations:", validation["has_citations"])
    print("Valid citations:", validation["valid_citations"])
    print("Invalid citations:", validation["invalid_citations"])
    print("All citations valid:", validation["all_valid"])

    return answer


if __name__ == "__main__":

    question = "What are the applications of Natural Language Processing?"

    print("\nQuestion:")
    print(question)

    print("\nGenerating answer...\n")

    answer = run_rag_pipeline(question)

    print("\nFinal Answer:")
    print(answer)
