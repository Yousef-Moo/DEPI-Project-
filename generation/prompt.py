
def build_prompt(question: str, retrieved_chunks: list) -> str:

    if not retrieved_chunks:
        return """
You are a document question-answering assistant.
No relevant document passages were retrieved.
Do not use general knowledge.
State clearly that the available documents
do not contain enough information to answer.
"""

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        text = chunk.get("text", "")
        source = chunk.get("source", "Unknown source")
        pages = chunk.get(
            "page_numbers",
            chunk.get("page", "Unknown page")
        )

        context_parts.append(
            f"[{index}]\n"
            f"Source: {source}\n"
            f"Page: {pages}\n"
            f"Content: {text}"
        )

    context = "\n\n".join(context_parts)

    return f"""
You are a precise document question-answering assistant.

STRICT RULES:

1. Answer using ONLY the provided context.
2. Directly answer the user's question.
3. Include only information relevant to the question.
4. Distinguish between applications, goals,
   processes, techniques, and components.
5. Answer all parts of the question explicitly.
6. When asked to compare two concepts, explain both
   concepts and state their key difference.
7. Do not classify a related concept as an application
   unless the context explicitly supports that classification.
8. Do not add facts from your general knowledge.
9. If evidence is insufficient, clearly state that.
10. Cite every factual claim using this exact format:
   (filename.pdf, page X)

11. Use the exact filename and page number
   provided in the context.

12. Never use numbered citations such as [1, p. 4].
    Never invent or modify citations.
13. Prefer concise and clear answers.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
