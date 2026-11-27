
import os
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Program started!")

# Step 1: Load PDF
folder_path = "pdfs"
all_documents = []

for file in os.listdir(folder_path):
    if file.lower().endswith(".pdf"):

        print("Loading PDF:", file)

        file_path = os.path.join(folder_path, file)

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        all_documents.extend(documents)

print("PDF loading completed!")
print("Total pages:", len(all_documents))

# Step 2: Clean text
cleaned_documents = []

for doc in all_documents:

    text = re.sub(r'\s+', ' ', doc.page_content)
    text = text.strip()

    if text:
        doc.page_content = text
        cleaned_documents.append(doc)

print("Text cleaning completed!")

# Step 3: Recursive Character Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunks = text_splitter.split_documents(cleaned_documents)

print("Total chunks:", len(chunks))

# Step 4: Load embedding model
print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")

# Step 5: Store embeddings in ChromaDB
print("\nCreating vector database...")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="employee_rulebook"
)

print("\nEmbeddings stored successfully!")
print("Vector database created!")

print("\nProgram completed successfully!")
