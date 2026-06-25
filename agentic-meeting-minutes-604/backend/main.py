from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .agent import run_extraction_workflow
from .embeddings import embedding_service
from .schemas import AnalysisResponse, EmbeddingSummary

app = FastAPI(title="Meeting Minutes Extraction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_transcript(
    file: UploadFile = File(...),
    requested_attributes: str = Form("action items, notes, minutes, summary, date"),
) -> AnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    content = await file.read()
    transcript = content.decode("utf-8", errors="ignore").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript file is empty.")

    requested = [item.strip() for item in requested_attributes.split(",") if item.strip()]
    if not requested:
        requested = ["action items", "notes", "minutes", "summary", "date"]

    embedding_result = embedding_service.generate(transcript)
    extracted, evaluation = run_extraction_workflow(transcript=transcript, requested_attributes=requested)

    return AnalysisResponse(
        filename=file.filename,
        requested_attributes=requested,
        embeddings=EmbeddingSummary(
            model_name=embedding_result.model_name,
            dimensions=embedding_result.dimensions,
            chunk_count=embedding_result.chunk_count,
            preview_vector=embedding_result.preview_vector,
        ),
        extracted_attributes=extracted,
        evaluation=evaluation,
    )
