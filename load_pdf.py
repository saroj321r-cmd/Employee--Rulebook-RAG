import os
from langchain_community.document_loaders import PyPDFLoader

folder_path = "pdfs"

all_documents = []

if not os.path.exists(folder_path):
    print("PDF folder does not exist!")

else:
    for file in os.listdir(folder_path):

        if file.lower().endswith(".pdf"):

            file_path = os.path.join(folder_path, file)

            loader = PyPDFLoader(file_path)

            documents = loader.load()

            all_documents.extend(documents)

            print(file, "loaded successfully!")

    print("\nTotal pages loaded:", len(all_documents))

    for doc in all_documents[:3]:
        print("\nPage content:")
        print(doc.page_content)

        print("\nMetadata:")
        print(doc.metadata)
