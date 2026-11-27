
import os
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

# Step 3: Create recursive text splitter
print("Starting chunking...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

# Step 4: Split documents
chunks = text_splitter.split_documents(cleaned_documents)

print("Chunking completed!")

# Step 5: Display results
print("\nTotal pages:", len(cleaned_documents))
print("Total chunks:", len(chunks))

# Step 6: Display first 3 chunks
for i, chunk in enumerate(chunks[:3]):

    print(f"\nChunk {i + 1}:")
    print(chunk.page_content)

    print("\nMetadata:")
    print(chunk.metadata)

print("\nProgram completed successfully!")
