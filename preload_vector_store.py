from embeddings import VectorStore
import os
import pickle

vector_store = VectorStore()

pdf_folder = "pdfs/"
for file in os.listdir(pdf_folder):
    if file.endswith(".pdf"):
        print(f"Processing {file}...")
        vector_store.add_documents_from_pdf(os.path.join(pdf_folder, file))

with open("vector_store.pkl", "wb") as f:
    pickle.dump(vector_store, f)

print("Vector store created successfully!")
