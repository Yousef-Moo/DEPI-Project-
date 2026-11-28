
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_ROOT / "normalized_chunks.json"


# Load processed chunks
def load_chunks(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks


chunks = load_chunks(CHUNKS_FILE)

print(f"Number of chunks: {len(chunks)}")
print("\nFirst chunk:")
print(chunks[0])


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Test embedding on one chunk
sample_text = chunks[0]["text"]
sample_embedding = model.encode(sample_text)

print("\nOriginal text:")
print(sample_text)

print("\nEmbedding dimensions:")
print(len(sample_embedding))


# Extract text from all chunks
texts = [chunk["text"] for chunk in chunks]

print("\nNumber of texts:", len(texts))

# Generate embeddings for all chunks
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nEmbeddings shape:", embeddings.shape)
print("First embedding dimensions:", len(embeddings[0]))



import chromadb

# Create a persistent ChromaDB client
CHROMA_PATH = PROJECT_ROOT / "chroma_db"

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

print("ChromaDB client created successfully!")



# Create a collection to store document embeddings
collection = client.get_or_create_collection(
    name="nlp_lectures",
    metadata={"hnsw:space": "cosine"}
)

print("Collection created successfully!")


# Store embeddings and their metadata in ChromaDB
collection.upsert(
    ids=[str(chunk["chunk_id"]) for chunk in chunks],
    embeddings=embeddings.tolist(),
    documents=texts,
    metadatas=[
        {
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page_numbers": ", ".join(
                str(page) for page in chunk["page_numbers"]
            )
        }
        for chunk in chunks
    ]
)

print("All embeddings stored successfully!")
print("Total stored chunks:", collection.count())



# Test retrieving stored data
stored_data = collection.get(
    ids=["1"],
    include=["documents", "metadatas"]
)

print("\nRetrieved document:")
print(stored_data["documents"][0])

print("\nRetrieved metadata:")
print(stored_data["metadatas"][0])
