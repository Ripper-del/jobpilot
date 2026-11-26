from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["met", "unmet", "unknown"]
Seniority = Literal["intern", "junior", "middle", "senior", "lead", "principal", "unspecified"]


class Vacancy(BaseModel):
    id: str                 # "<source>:<external id>"
    source: str
    url: str
    title: str
    company: str = ""
    description: str = ""
    published: str = ""
    queries: list[str] = []   # which feed queries returned this vacancy


class FactChunk(BaseModel):
    id: int
    section: str            # e.g. "CONFIRMED experience"
    status: Literal["confirmed", "not_done", "unknown"]
    text: str


class Hit(BaseModel):
    chunk: FactChunk
    score: float            # cosine similarity, higher is closer


class RawRequirement(BaseModel):
    text: str
    mandatory: bool


class Extraction(BaseModel):
    """What the model reads out of a vacancy, before any comparison with the candidate."""
    relevant: bool
    seniority: Seniority
    years_required: float = Field(description="-1 when not stated")
    language: Literal["uk", "en"]
    requirements: list[RawRequirement]
    red_flags: list[str] = []
    summary: str = ""


class Verdict(BaseModel):
    index: int
    status: Status
    evidence_ids: list[int] = []
    rationale: str = ""


class Requirement(BaseModel):
    text: str
    mandatory: bool
    status: Status
    evidence: list[str] = []     # quotes of the facts that justify the status
    rationale: str = ""
    downgraded: bool = False     # True when the grounding guard overrode the model


class Assessment(BaseModel):
    relevant: bool
    seniority: Seniority
    years_required: float
    language: Literal["uk", "en"]
    requirements: list[Requirement]
    red_flags: list[str] = []
    summary: str = ""


class Decision(BaseModel):
    action: Literal["skip", "hard_skip", "approve", "auto"]
    reason: str
    unmet: list[str] = []


class Outcome(BaseModel):
    vacancy_id: str
    assessment: Assessment
    decision: Decision
    letter: str = ""
    check_ok: bool | None = None
    check_issues: list[str] = []
    liveness: str = "not_checked"      # open | closed | unknown | not_checked
    # skipped | ready_for_review | needs_attention. Nothing is ever sent automatically.
    status: Literal["skipped", "ready_for_review", "needs_attention"]


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "boolean"},
        "seniority": {"type": "string",
                      "enum": ["intern", "junior", "middle", "senior", "lead", "principal", "unspecified"]},
        "years_required": {"type": "number"},
        "language": {"type": "string", "enum": ["uk", "en"]},
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "mandatory": {"type": "boolean"}},
                "required": ["text", "mandatory"],
                "additionalProperties": False,
            },
        },
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["relevant", "seniority", "years_required", "language", "requirements", "red_flags", "summary"],
    "additionalProperties": False,
}

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "status": {"type": "string", "enum": ["met", "unmet", "unknown"]},
                    "evidence_ids": {"type": "array", "items": {"type": "integer"}},
                    "rationale": {"type": "string"},
                },
                "required": ["index", "status", "evidence_ids", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ok", "issues"],
    "additionalProperties": False,
}
