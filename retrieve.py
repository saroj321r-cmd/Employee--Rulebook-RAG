
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Starting retrieval system...")

# Step 1: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")

# Step 2: Connect to existing ChromaDB
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="employee_rulebook"
)

print("Vector database connected!")

# Step 3: Take question from user
query = input("\nAsk a question about the PDF: ")

# Step 4: Search for relevant chunks
query_vector = embeddings.embed_query(query)

results = vector_store._collection.query(
    query_embeddings=[query_vector],
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

retrieved_ids = results["ids"][0]
retrieved_documents = results["documents"][0]
retrieved_metadatas = results["metadatas"][0]

# Step 5: Display retrieved information
print("\nRelevant information found:")

for i, (chunk_id, doc, metadata) in enumerate(
    zip(retrieved_ids, retrieved_documents, retrieved_metadatas)
):

    print(f"\nResult {i + 1}:")

    print("Chunk ID:", chunk_id)

    print("Text:")
    print(doc)

    print("\nSource:")
    print(metadata.get("source", "Unknown"))

    print("Page:")
    print(metadata.get("page", "Unknown"))

print("\nRetrieved Chunk IDs:", retrieved_ids)

print("\nRetrieval completed!")
