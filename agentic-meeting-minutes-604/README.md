# FastAPI + React Transcript Extraction App

This project provides:

- FastAPI backend for transcript ingestion and analysis
- Embedding generation using sentence-transformers
- LangGraph agent workflow to extract meeting attributes
- React frontend to upload transcript files and display extracted results

## Features Implemented

1. User uploads transcript from the React UI.
2. Backend receives the file in FastAPI.
3. Backend generates embeddings for transcript chunks.
4. Backend runs a LangGraph-based extraction agent.
5. Agent follows a deep-search-style approach:
   - Plan node
   - Extraction node
   - Evaluation node
   - Retry loop based on quality check
6. Frontend displays extracted attributes and embedding details.

## Project Structure

```text
optum-agentic-meeting-minutes-604/
  backend/
    agent.py
    config.py
    embeddings.py
    main.py
    schemas.py
  frontend-react/
    src/App.jsx
    src/main.jsx
    src/styles.css
    package.json
    vite.config.js
  requirements.txt
  .env.example
```

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create environment file:

```bash
copy .env.example .env
```

4. Optional: set `OPENAI_API_KEY` in `.env` for LLM extraction. If not set, fallback extraction is used.

## Run

Run backend in terminal 1:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Run React frontend in terminal 2:

```bash
cd frontend-react
npm install
npm run dev
```

Open:

- Frontend: http://127.0.0.1:5173
- Backend health: http://127.0.0.1:8000/health

## API

### POST /analyze

Multipart form fields:

- `file`: transcript text file
- `requested_attributes`: comma-separated list (example: `action items, notes, minutes, summary, date`)

Returns:

- extracted attributes
- embedding metadata
- evaluation from LangGraph loop
