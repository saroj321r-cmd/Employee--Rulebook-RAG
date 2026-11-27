
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Loading Cross Encoder...")

# Step 1: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Connect to ChromaDB
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="employee_rulebook"
)

# Step 3: Load Cross Encoder model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross Encoder loaded!")


def rerank_documents(question, top_k=5, fetch_k=10):

    # Step 4: Retrieve initial documents
    documents = vector_store.similarity_search(
        question,
        k=fetch_k
    )

    # Step 5: Prepare question-document pairs
    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]

    # Step 6: Calculate relevance scores
    scores = reranker.predict(pairs)

    # Step 7: Combine documents with scores
    ranked_documents = []

    for doc, score in zip(documents, scores):

        ranked_documents.append({
            "text": doc.page_content,
            "score": float(score),
            "metadata": doc.metadata
        })

    # Step 8: Sort by relevance score
    ranked_documents.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # Step 9: Return top K documents
    return ranked_documents[:top_k]
