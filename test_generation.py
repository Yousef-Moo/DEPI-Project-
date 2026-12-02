
from generation import generate_answer

# Simulated retrieved document chunks
retrieved_chunks = [
    {
        "text": (
            "Natural Language Processing (NLP) is a field "
            "of Artificial Intelligence that enables computers "
            "to understand, interpret, and generate human language."
        ),
        "source": "NLP_Lecture.pdf",
        "page_numbers": [3]
    },
    {
        "text": (
            "NLP applications include machine translation, "
            "sentiment analysis, text summarization, and chatbots."
        ),
        "source": "NLP_Lecture.pdf",
        "page_numbers": [4]
    }
]

question = "What is NLP and what are some of its applications?"

answer = generate_answer(question, retrieved_chunks)

print("\nQuestion:")
print(question)

print("\nGenerated Answer:")
print(answer)
