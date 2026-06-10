# AI Text Summarizer + RAG Document Q&A

An end-to-end AI-powered NLP web application.

## Features
- Text Summarization using Facebook BART
- PDF Document Q&A using RAG (Retrieval-Augmented Generation)
- REST API with auto-generated Swagger UI
- Containerized with Docker

## Tech Stack
| Category | Technology |
|-----------|------------|
| Language | Python 3.11 |
| Summarization Model | facebook/bart-large-cnn |
| Q&A Model | google/flan-t5-base |
| Vector Store | FAISS |
| RAG Framework | LangChain |
| API Framework | FastAPI |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Deployment | Docker |

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Health check |
| POST | /summarize | Text summarization |
| POST | /upload-pdf | Upload PDF document |
| POST | /ask | Ask questions about PDF |

## Installation & Setup
`bash
pip install -r requirements.txt
uvicorn main:app --reload 
## Usage
Open http://localhost:8000/docs for Swagger UI

## Model Performance
- BART ROUGE-1: 44.16%
- BART ROUGE-2: 21.28%
- BART ROUGE-L: 40.90%

## Author
Aiswarya Biju | AI/ML Engineer | aiswaryabiju30@gmail.com
