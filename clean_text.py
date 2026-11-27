import re
from langchain_community.document_loaders import PyPDFLoader

# Step 1: Load PDF
folder_path = "pdfs"
all_documents = []

import os

for file in os.listdir(folder_path):
    if file.lower().endswith(".pdf"):
        file_path = os.path.join(folder_path, file)

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        all_documents.extend(documents)

# Step 2: Clean extracted text
cleaned_documents = []

for doc in all_documents:

    text = doc.page_content

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove unwanted special characters
    text = re.sub(r'[^\w\s.,!?;:()\-/%&]', '', text)

    # Remove leading and trailing spaces
    text = text.strip()

    # Keep only non-empty documents
    if text:
        doc.page_content = text
        cleaned_documents.append(doc)

# Step 3: Display results
print("Total pages before cleaning:", len(all_documents))
print("Total pages after cleaning:", len(cleaned_documents))

# Step 4: Display cleaned text
for doc in cleaned_documents[:3]:
    print("\nCleaned Text:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)
