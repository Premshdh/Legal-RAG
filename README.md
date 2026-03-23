# synq_ai_conversation
#  AI-Powered RAG Assistant (FastAPI + LangChain + Gemini + HuggingFace)

This project is an end-to-end **Retrieval-Augmented Generation (RAG)** system that allows users to:
- Upload documents (PDF, DOCX, TXT, MD, PPTX, CSV, Excel)
- Upload and transcribe audio files
- Ask context-aware questions from uploaded content
- Get concise, accurate, and source-grounded answers using Google Gemini LLM and SentenceTransformers embeddings

---

##  Features

- **Contextual Q&A** using Gemini LLM + LangChain
- **Multi-format file support** (.pdf, .docx, .txt, .md, .pptx, .xlsx, .csv)
- **Speech-to-text** using Facebook Wav2Vec2 (for .wav, etc.)
- **In-memory vector storage** per user session
- **FastAPI backend** with session-based document processing
- **Fallback chain** for general questions (when no data is uploaded)
- **Environment-based API key management**

---

## Backend command 
- ***uvicorn api.main_api:app --reload**

## Frontend command
- **npm start**

# Synq AI Conversation
cd C:/Users/selvi/OneDrive/Documents/python/legal_ai
venv/Scripts/activate

This project implements a multilingual AI conversation system using OpenAI's Whisper model for speech-to-text transcription.

## Overview

-  Built with OpenAI's [`whisper`](https://github.com/openai/whisper)
- Supports multilingual audio input
- Uses the `small.pt` Whisper model (~150MB), managed via **Git LFS**

---

## Important: Git LFS Required

> This project uses **Git Large File Storage (LFS)** for managing the Whisper model file.

### Before cloning the repository, install Git LFS:

####  Windows (Git Bash / CMD):
```bash

- **git lfs install**

## pdf_to_json
- converts pdf file to json 
    - step1 - run json_extractor.py 
    - step2 - run json_cleaner.py  
                - cleaned.json
