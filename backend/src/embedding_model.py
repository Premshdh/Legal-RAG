from langchain_huggingface import HuggingFaceEmbeddings

class EmbeddingGenerator:
    def __init__(self, model_name: str):
        self._embedder = HuggingFaceEmbeddings(model_name=model_name)
