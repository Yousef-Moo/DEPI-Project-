
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Connect to the existing ChromaDB database
CHROMA_PATH = PROJECT_ROOT / "chroma_db"

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

# Access the existing collection
collection = client.get_collection(name="nlp_lectures")

# Load the same embedding model used for documents
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Retrieval system initialized successfully!")
print("Total stored chunks:", collection.count())



def search_documents(query, top_k=5):
    # Convert the user query into an embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    print("Query embedding dimensions:", len(query_embedding))

    # Search for the most similar documents
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    return results





# Test semantic search
test_query = "What is Natural Language Processing?"

results = search_documents(test_query)

print("\nSearch Results:")

for i, (chunk_id, document, metadata, distance) in enumerate(
    zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ),
    start=1
):
    print(f"\n--- Result {i} ---")
    print(f"Chunk ID: {chunk_id}")
    print(f"Source: {metadata['source']}")
    print(f"Page: {metadata['page_numbers']}")
    print(f"Cosine Distance: {distance:.4f}")
    print(f"Text: {document}")
