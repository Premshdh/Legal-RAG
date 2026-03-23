from langchain.text_splitter import RecursiveCharacterTextSplitter


class DocumentChunker:
    def __init__(self):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=50
        )

    def chunk(self, documents):
        return self._splitter.split_documents(documents)
