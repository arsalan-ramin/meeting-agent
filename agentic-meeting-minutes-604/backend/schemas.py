from pydantic import BaseModel, Field


class MeetingAttributes(BaseModel):
    action_items: list[str] = Field(default_factory=list)
    notes: str = ""
    minutes: str = ""
    summary: str = ""
    date: str | None = None
    additional_attributes: dict[str, str] = Field(default_factory=dict)


class EmbeddingSummary(BaseModel):
    model_name: str
    dimensions: int
    chunk_count: int
    preview_vector: list[float]


class AnalysisResponse(BaseModel):
    filename: str
    requested_attributes: list[str]
    embeddings: EmbeddingSummary
    extracted_attributes: MeetingAttributes
    evaluation: dict[str, str | bool | list[str]]
