from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict
from io import BytesIO
import os
import logging
from dotenv import load_dotenv
from pydantic import BaseModel
import langchain

#from langchain_core.documents import Document
#from langchain.chains import create_history_aware_retriever, create_retrieval_chain
#from langchain.chains.combine_documents import create_stuff_documents_chain
#from langchain_core.prompts.chat import ChatPromptTemplate, MessagesPlaceholder
#from langchain_core.messages import HumanMessage, AIMessage

#from src.medialoader import transcribe_audio
from src.ragchain import build_rag_chain, build_fallback_chain
from src.llm_model import get_llm
from src.document_loader import DocumentLoader
from src.text_splitter import DocumentChunker
from src.embedding_model import EmbeddingGenerator
from src.vectorstore import VectorStoreManager

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# FastAPI app setup
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-2.5-flash"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

embedding_model = EmbeddingGenerator(model_name=EMBEDDING_MODEL_NAME)
llm = get_llm(api_key=GEMINI_API_KEY, model_name=LLM_MODEL_NAME)

# In-memory stores
session_histories: Dict[str, List] = {}
session_vectorstores: Dict[str, any] = {}


class QueryRequest(BaseModel):
    session_id: str
    question: str


@app.post("/uploadfile")
async def upload_file(request: Request, files: List[UploadFile] = File(...)):
    session_id = request.headers.get("session-id")
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session-id header.")

    vectorstore = session_vectorstores.get(session_id) or VectorStoreManager(
        embedding_function=embedding_model._embedder
    )
    all_chunks_preview = []
    uploaded_files = []

    for file in files:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"{file.filename} is empty.")

        # ✅ Direct JSON handling without chunking
        if file.filename.lower().endswith(".json"):
            import json
            try:
                json_data = json.loads(content.decode("utf-8"))

                # Keep JSON as is, but in string form
                if isinstance(json_data, (dict, list)):
                    text_data = json.dumps(json_data, indent=2)
                else:
                    text_data = str(json_data)

                doc = Document(page_content=text_data, metadata={"source": file.filename})

                # Directly embed without chunking
                vectorstore.add_embeddings([doc])
                uploaded_files.append(file.filename)

                all_chunks_preview.append({
                    "filename": file.filename,
                    "chunk_number": 1,
                    "preview": doc.page_content[:200]
                })

                continue  # ✅ Skip the rest of the normal flow for JSON files

            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail=f"{file.filename} is not valid JSON.")

        # 📝 Regular non-JSON handling with chunking
        chunker = DocumentChunker()
        loader = DocumentLoader(content, file.filename)
        documents = loader.load()
        chunks = chunker.chunk(documents)

        if chunks and isinstance(chunks[0], str):
            chunks = [
                Document(page_content=c, metadata={"source": file.filename})
                for c in chunks
            ]

        vectorstore.add_embeddings(chunks)
        uploaded_files.append(file.filename)

        for idx, chunk in enumerate(chunks):
            all_chunks_preview.append({
                "filename": file.filename,
                "chunk_number": idx + 1,
                "preview": chunk.page_content[:200]
            })

    session_vectorstores[session_id] = vectorstore

    return {
        "filenames": uploaded_files,
        "message": "Files uploaded and embedded successfully.",
        "chunks_preview": all_chunks_preview
    }


@app.post("/query")
async def query_docs(request: QueryRequest):
    session_id = request.session_id
    question = request.question

    chat_history = session_histories.setdefault(session_id, [])

    if session_id in session_vectorstores:
        vs = session_vectorstores[session_id]
        retriever = vs.as_retriever(k=3)

        rag_chain = build_rag_chain(llm, retriever)
        response = rag_chain.invoke({"input": question, "chat_history": chat_history})

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=response["answer"]))

        return {
            "answer": response["answer"],
            "sources": [doc.metadata.get("source", "Unknown") for doc in response.get("source_documents", [])]
        }

    else:
        fallback_chain = build_fallback_chain(llm)
        response = fallback_chain.invoke({"input": question, "chat_history": chat_history})

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=response.content))

        return {
            "answer": response.content,
            "sources": []
        }


@app.post("/uploadmedia")
async def upload_media(request: Request, files: List[UploadFile] = File(...)):
    session_id = request.headers.get("session-id")
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session-id header.")

    chunker = DocumentChunker()
    vectorstore = session_vectorstores.get(session_id) or VectorStoreManager(
        embedding_function=embedding_model._embedder
    )
    all_texts = []
    any_success = False

    for file in files:
        content = await file.read()
        if not content:
            continue

        try:
            result = transcribe_audio(content, file.filename)
            text = result["text"]
            metadata = result["metadata"]

            all_texts.append(text)

            doc = Document(page_content=text, metadata=metadata)
            chunks = chunker.chunk([doc])

            if chunks and isinstance(chunks[0], str):
                chunks = [
                    Document(page_content=c, metadata=metadata)
                    for c in chunks
                ]

            vectorstore.add_embeddings(chunks)
            any_success = True

        except Exception as e:
            logger.error(f"Failed to process {file.filename}: {e}")

    if not any_success:
        raise HTTPException(status_code=500, detail="All media files failed to process.")

    session_vectorstores[session_id] = vectorstore

    return {
        "status": "ok",
        "texts": all_texts,
        "message": "Media files processed and embedded successfully."
    }
