from langchain_community.vectorstores.faiss import FAISS

class VectorStoreManager:
    def __init__(self, embedding_function, index_path="faiss_index"):
        self.embedding_function = embedding_function
        self.vectorstore = None

    def add_embeddings(self, chunks):
        if self.vectorstore is None:
            # Initialize new FAISS store
            self.vectorstore = FAISS.from_documents(chunks, self.embedding_function)
        else:
            # Append to existing FAISS store
            new_vectorstore = FAISS.from_documents(chunks, self.embedding_function)
            self.vectorstore.merge_from(new_vectorstore)  # ✅ Append new docs

    def as_retriever(self, k=5):
        if not self.vectorstore:
            raise ValueError("Vector store not initialized.")
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
