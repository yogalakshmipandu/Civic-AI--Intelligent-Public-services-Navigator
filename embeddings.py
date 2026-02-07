# embeddings.py

from sentence_transformers import SentenceTransformer
import os
import json
import pdfplumber

class VectorStore:
    def __init__(self):
        # Use any sentence-transformers model you like
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.text_chunks = []
        self.embeddings = []

    def add_documents_from_pdf(self, pdf_path, chunk_size=300):
        """
        Extract text from PDF, split into chunks, and create embeddings
        """
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        # Split into chunks
        chunks = []
        sentences = text.split("\n")
        current_chunk = ""
        for sent in sentences:
            if len(current_chunk.split()) + len(sent.split()) > chunk_size:
                chunks.append(current_chunk.strip())
                current_chunk = sent
            else:
                current_chunk += " " + sent
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Embed each chunk and store
        for chunk in chunks:
            embedding = self.model.encode(chunk)
            self.text_chunks.append(chunk)
            self.embeddings.append(embedding)

    def search(self, query, top_k=3):
        """
        Return top_k relevant chunks for the query
        """
        query_emb = self.model.encode(query)
        from numpy import dot
        from numpy.linalg import norm
        import numpy as np

        scores = []
        for emb in self.embeddings:
            sim = dot(query_emb, emb) / (norm(query_emb) * norm(emb))
            scores.append(sim)

        if not scores:
            return []

        scores = np.array(scores)
        top_idx = scores.argsort()[-top_k:][::-1]
        return [self.text_chunks[i] for i in top_idx]
