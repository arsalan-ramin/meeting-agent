from __future__ import annotations

import re
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .config import config
from .schemas import MeetingAttributes


class ExtractionState(TypedDict):
    transcript: str
    requested_attributes: list[str]
    extraction_plan: list[str]
    extraction_guidance: str
    extracted: MeetingAttributes
    evaluation: dict[str, str | bool | list[str]]
    retry_count: int


def _first_date(text: str) -> str | None:
    patterns = [
        r"\\b\\d{4}-\\d{2}-\\d{2}\\b",
        r"\\b\\d{1,2}/\\d{1,2}/\\d{4}\\b",
        r"\\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\\s+\\d{1,2},\\s+\\d{4}\\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _fallback_extract(transcript: str, requested_attributes: list[str], guidance: str) -> MeetingAttributes:
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    text = "\n".join(lines)

    action_items: list[str] = []
    for line in lines:
        lower = line.lower()
        if (
            lower.startswith(("action:", "todo:", "next step:"))
            or " action item" in lower
            or lower.startswith("-")
        ):
            cleaned = line.lstrip("- ").strip()
            if cleaned:
                action_items.append(cleaned)

    if not action_items:
        # Fallback to a few imperative-looking sentences.
        sentences = re.split(r"(?<=[.!?])\\s+", text)
        for sentence in sentences:
            if re.search(r"\\b(need to|must|will|should|follow up|assign)\\b", sentence, re.IGNORECASE):
                action_items.append(sentence.strip())
            if len(action_items) >= 5:
                break

    summary_sentences = re.split(r"(?<=[.!?])\\s+", text)
    summary = " ".join(summary_sentences[:4]).strip()

    attributes = MeetingAttributes(
        action_items=action_items[:10],
        notes="\n".join(lines[:20]),
        minutes=text[:2500],
        summary=summary,
        date=_first_date(transcript),
        additional_attributes={},
    )

    standard = {"action items", "notes", "minutes", "summary", "date"}
    for attr in requested_attributes:
        key = attr.strip().lower()
        if key and key not in standard:
            attributes.additional_attributes[key] = f"No dedicated extractor for '{key}'. Guidance used: {guidance[:160]}"

    return attributes


def _llm_extract(transcript: str, requested_attributes: list[str], guidance: str) -> MeetingAttributes:
    llm = ChatOpenAI(api_key=config.openai_api_key, model=config.openai_model, temperature=0)
    structured_llm = llm.with_structured_output(MeetingAttributes)

    prompt = f"""
    You are a meeting intelligence agent.

    Extract the requested attributes from this transcript.
    Requested attributes: {requested_attributes}

    Extraction guidance from previous loop: {guidance}

    Requirements:
    - action_items: concise actionable tasks.
    - notes: key notes as a concise paragraph.
    - minutes: chronological short minutes.
    - summary: executive summary.
    - date: meeting date if present, else null.
    - additional_attributes: include requested attributes outside the standard five.

    Transcript:
    {transcript}
    """

    return structured_llm.invoke(prompt)


def _plan_node(state: ExtractionState) -> ExtractionState:
    plan = [f"Extract: {name.strip()}" for name in state["requested_attributes"] if name.strip()]
    state["extraction_plan"] = plan
    state["extraction_guidance"] = "Initial extraction"
    return state


def _extract_node(state: ExtractionState) -> ExtractionState:
    transcript = state["transcript"]
    requested = state["requested_attributes"]
    guidance = state.get("extraction_guidance", "")

    if config.openai_api_key:
        extracted = _llm_extract(transcript=transcript, requested_attributes=requested, guidance=guidance)
    else:
        extracted = _fallback_extract(transcript=transcript, requested_attributes=requested, guidance=guidance)

    state["extracted"] = extracted
    return state


def _evaluate_node(state: ExtractionState) -> ExtractionState:
    extracted = state["extracted"]
    missing: list[str] = []

    if not extracted.summary.strip():
        missing.append("summary")
    if not extracted.notes.strip():
        missing.append("notes")
    if not extracted.minutes.strip():
        missing.append("minutes")

    passed = len(missing) == 0
    comment = "Extraction quality is acceptable." if passed else f"Missing or weak fields: {missing}"

    state["evaluation"] = {
        "pass": passed,
        "comment": comment,
        "missing_fields": missing,
    }
    return state


def _retry_node(state: ExtractionState) -> ExtractionState:
    state["retry_count"] = state.get("retry_count", 0) + 1
    missing_fields = state["evaluation"].get("missing_fields", [])
    state["extraction_guidance"] = f"Retry {state['retry_count']}: improve fields {missing_fields}"
    return state


def _route_after_evaluation(state: ExtractionState) -> str:
    passed = bool(state["evaluation"].get("pass"))
    if passed:
        return "done"
    if state.get("retry_count", 0) >= config.max_extraction_retries:
        return "done"
    return "retry"


def build_graph():
    graph = StateGraph(ExtractionState)
    graph.add_node("plan", _plan_node)
    graph.add_node("extract", _extract_node)
    graph.add_node("evaluate", _evaluate_node)
    graph.add_node("retry", _retry_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "extract")
    graph.add_edge("extract", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        _route_after_evaluation,
        {
            "retry": "retry",
            "done": END,
        },
    )
    graph.add_edge("retry", "extract")
    return graph.compile()


extraction_graph = build_graph()


def run_extraction_workflow(transcript: str, requested_attributes: list[str]) -> tuple[MeetingAttributes, dict[str, str | bool | list[str]]]:
    initial_state: ExtractionState = {
        "transcript": transcript,
        "requested_attributes": requested_attributes,
        "extraction_plan": [],
        "extraction_guidance": "",
        "extracted": MeetingAttributes(),
        "evaluation": {"pass": False, "comment": "Not evaluated", "missing_fields": []},
        "retry_count": 0,
    }

    final_state = extraction_graph.invoke(initial_state)
    return final_state["extracted"], final_state["evaluation"]
