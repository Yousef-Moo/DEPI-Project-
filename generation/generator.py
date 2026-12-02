
from .llm_client import generate_text
from .prompt import build_prompt


def generate_answer(question: str, retrieved_chunks: list) -> str:
    """
    Generate an answer grounded in retrieved document chunks.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return (
            "I could not find relevant information in the "
            "available documents to answer this question."
        )

    prompt = build_prompt(question, retrieved_chunks)

    answer = generate_text(prompt)

    return answer
