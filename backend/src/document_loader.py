from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader,
    CSVLoader
)
from pathlib import Path
from datetime import datetime
import tempfile
import os
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self, file_bytes: bytes, filename: str):
        self.file_bytes = file_bytes
        self.filename = filename

    def load(self):
        ext = Path(self.filename).suffix.lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(self.file_bytes)
            tmp.flush()
            tmp_path = tmp.name

        try:
            documents = []

            if ext == ".pdf":
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()

            elif ext == ".docx":
                loader = Docx2txtLoader(tmp_path)
                text = loader.load()[0].page_content
                documents = [Document(page_content=text)]

            elif ext == ".txt":
                loader = TextLoader(tmp_path)
                documents = loader.load()

            elif ext == ".md":
                loader = UnstructuredMarkdownLoader(tmp_path)
                documents = loader.load()

            elif ext == ".pptx":
                loader = UnstructuredPowerPointLoader(tmp_path)
                documents = loader.load()

            elif ext == ".xlsx":
                loader = UnstructuredExcelLoader(tmp_path)
                documents = loader.load()

            elif ext == ".csv":
                loader = CSVLoader(file_path=tmp_path)
                documents = loader.load()

            else:
                raise ValueError(f"Unsupported file type: {ext}")

            enriched_documents = []
            for i, doc in enumerate(documents):
                doc.metadata.update({
                    "source": self.filename,
                    "upload_time": datetime.now().isoformat(),
                    "chunk_index": i
                })
                enriched_documents.append(doc)

            logger.info(f"✅ Loaded {len(enriched_documents)} document(s) from {self.filename}")
            return enriched_documents

        finally:
            os.unlink(tmp_path)
