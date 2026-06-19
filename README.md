# AIRMAN Aviation Document AI Chat

A document-grounded Retrieval-Augmented Generation (RAG) system for Aviation Documents.

## Features
- **Hybrid Retrieval**: BM25 + FAISS Vector Search + Cross-Encoder Reranking
- **Strict Hallucination Control**: Refuses to answer if info isn't in uploaded docs
- **MCQ Answer Format**: Detects multiple-choice questions and formats answers properly
- **PDF Upload UI**: Drag-and-drop interface with processing stats
- **Citation Tracking**: Every answer includes document name + page number
- **Debug Mode**: View retrieved chunks with relevance scores

## Quick Start

### 1. Create virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup Environment (create `.env`)
```
GEMINI_API_KEY=your_gemini_api_key_here
```
> **Note**: Without an API key, the system uses a keyword-matching fallback for answers.

### 4. Start the server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the UI
Navigate to `http://127.0.0.1:8000` in your browser.

### 6. Upload & Process
1. Upload your aviation PDF documents using drag-and-drop
2. Click **Process Documents**
3. Wait for chunking and embedding to complete
4. Start asking questions!

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health check |
| `/upload` | POST | Upload PDF files |
| `/ingest` | POST | Process uploaded PDFs |
| `/ask` | POST | Ask a question |

### POST /ask
```json
{
  "question": "Flight levels are referenced to:\nA. Mean Sea Level\nB. Aerodrome elevation\nC. Standard pressure datum\nD. Local QNH",
  "debug": true
}
```

### Response Format
```json
{
  "answer": "Correct Answer: C. Standard pressure datum\n\nExplanation: ...",
  "citations": [{"document": "aviation.pdf", "page": 12}],
  "confidence": 87.5,
  "retrieved_chunks": [...]
}
```

## Retrieval Pipeline

```
Question → BM25 Search → FAISS Vector Search → Merge (RRF) → Cross-Encoder Rerank → Top Chunks → LLM
```

## Evaluation

```bash
python evaluate.py --questions evaluation/questions.json --report evaluation/report.md
```

## Docker

```bash
docker build -t airman-rag .
docker run -p 8000:8000 --env-file .env airman-rag
```
