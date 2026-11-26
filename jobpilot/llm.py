"""The model layer. `LLM` is a small interface with four steps:

  extract  read requirements out of a vacancy
  judge    decide met / unmet / unknown for each requirement from retrieved evidence
  write    draft a letter from verified facts only
  check    verify the letter against the facts

`ClaudeLLM` talks to the Anthropic API; `FakeLLM` is deterministic and offline so the
whole pipeline can be tested without a key.
"""
from __future__ import annotations

import json
import re
from typing import Protocol

import anthropic

from .config import Settings
from .models import (
    CHECK_SCHEMA,
    EXTRACTION_SCHEMA,
    VERDICT_SCHEMA,
    Extraction,
    FactChunk,
    Hit,
    RawRequirement,
    Vacancy,
    Verdict,
)

MAX_DESCRIPTION = 12000


class LLMRefusal(Exception):
    pass


class LLM(Protocol):
    def extract(self, v: Vacancy) -> Extraction: ...

    def judge(self, requirements: list[RawRequirement], evidence: dict[int, list[Hit]]) -> list[Verdict]: ...

    def write(self, v: Vacancy, language: str, unmet: list[str], facts: list[FactChunk], rules: str) -> str: ...

    def check(self, letter: str, language: str, facts: list[FactChunk]) -> tuple[bool, list[str]]: ...


def _vacancy_block(v: Vacancy) -> str:
    return (f"SOURCE: {v.source}\nURL: {v.url}\nTITLE: {v.title}\nCOMPANY: {v.company}\n\n"
            f"DESCRIPTION:\n{v.description[:MAX_DESCRIPTION]}")


def _facts_block(facts: list[FactChunk]) -> str:
    return "\n".join(f"[{f.id}] ({f.status}) {f.text}" for f in facts)


EXTRACT_SYSTEM = """You read a job vacancy and return structured data. Do not compare it with any candidate.
- relevant: true for software development, QA/test automation, AI/LLM engineering, process automation,
  scraping, data engineering. false for non-IT work.
- seniority and years_required (-1 if not stated).
- language: "uk" if the text is mostly Ukrainian or Russian, otherwise "en".
- requirements: up to 12 concrete requirements. mandatory=true for must-haves, false for nice-to-have.
- red_flags: unpaid work, MLM, requests for money, obvious scam signs.
- summary: one English sentence."""

JUDGE_SYSTEM = """You compare job requirements with a candidate's verified facts.
For each requirement you get a few retrieved facts with ids and a status tag:
  (confirmed) the candidate really has it, (not_done) the candidate does NOT have it,
  (unknown) it is not proven.
Rules: answer "met" ONLY if at least one confirmed fact supports it and cite that fact id in
evidence_ids. Answer "unmet" if a not_done fact covers it or the candidate clearly lacks it
(including a years-of-experience requirement above the candidate's). Answer "unknown" when the
facts do not cover it. Never use knowledge outside the facts."""

WRITER_SYSTEM = """You write a short job-application letter in the first person, using ONLY the facts given.
Follow the writing rules strictly. Return the letter text only, no preface, no markdown headings."""

CHECKER_SYSTEM = """You verify a job-application letter against a facts list. List every claim that is not supported
by a (confirmed) fact, contradicts a (not_done) or (unknown) fact, or is an invented number, tool or
employer. Also flag the wrong language. ok=true only when there are no issues."""


class ClaudeLLM:
    def __init__(self, settings: Settings):
        self.s = settings
        self.client = anthropic.Anthropic()

    @staticmethod
    def _text(resp) -> str:
        if getattr(resp, "stop_reason", "") == "refusal":
            raise LLMRefusal(str(getattr(resp, "stop_details", "")))
        return next((b.text for b in resp.content if b.type == "text"), "").strip()

    def _json(self, model: str, system: str, user: str, schema: dict) -> dict:
        resp = self.client.messages.create(
            model=model, max_tokens=4000, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
        return json.loads(self._text(resp))

    def extract(self, v: Vacancy) -> Extraction:
        data = self._json(self.s.scorer_model, EXTRACT_SYSTEM, _vacancy_block(v), EXTRACTION_SCHEMA)
        return Extraction.model_validate(data)

    def judge(self, requirements: list[RawRequirement], evidence: dict[int, list[Hit]]) -> list[Verdict]:
        parts = []
        for i, req in enumerate(requirements):
            facts = "\n".join(f"  [{h.chunk.id}] ({h.chunk.status}) {h.chunk.text}" for h in evidence.get(i, []))
            parts.append(f"{i}. {req.text} (mandatory={req.mandatory})\n{facts or '  (no facts retrieved)'}")
        data = self._json(self.s.scorer_model, JUDGE_SYSTEM, "\n\n".join(parts), VERDICT_SCHEMA)
        return [Verdict.model_validate(x) for x in data["verdicts"]]

    def write(self, v: Vacancy, language: str, unmet: list[str], facts: list[FactChunk], rules: str) -> str:
        user = (f"{_vacancy_block(v)}\n\nWRITE THE LETTER IN: {'Ukrainian' if language == 'uk' else 'English'}\n"
                f"UNMET OR UNPROVEN MANDATORY REQUIREMENTS (mention the key one honestly, briefly): {unmet}\n\n"
                f"FACTS:\n{_facts_block(facts)}\n\nWRITING RULES:\n{rules}")
        kwargs = dict(model=self.s.writer_model, max_tokens=3000, system=WRITER_SYSTEM,
                      messages=[{"role": "user", "content": user}], output_config={"effort": "low"})
        try:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        except TypeError:  # older SDK without the fallbacks parameter
            resp = self.client.messages.create(**kwargs)
        return self._text(resp)

    def check(self, letter: str, language: str, facts: list[FactChunk]) -> tuple[bool, list[str]]:
        user = f"VACANCY LANGUAGE: {language}\n\nFACTS:\n{_facts_block(facts)}\n\nLETTER ({len(letter)} chars):\n{letter}"
        data = self._json(self.s.checker_model, CHECKER_SYSTEM, user, CHECK_SCHEMA)
        return bool(data["ok"]), list(data["issues"])


class FakeLLM:
    """Deterministic stand-in with a little rule-based understanding. Requirements are the "- "
    bullets of the vacancy text; seniority, years and relevance are read from the title and text.
    `optimistic=True` makes `judge` say "met" for everything, which lets tests prove that the
    grounding guard in the pipeline overrides an over-eager model. Explicit `seniority` and
    `relevant` arguments override the rules."""

    _NOT_IT = re.compile(r"\b(sales|driver|accountant|cook|nurse|teacher|cleaner|lawyer|hr manager)\b", re.IGNORECASE)
    _LEVELS = (("principal", r"principal"), ("lead", r"\blead\b|head of"), ("senior", r"senior"),
               ("middle", r"\bmiddle\b|\bmid\b"), ("intern", r"intern|trainee"), ("junior", r"junior"))

    def __init__(self, optimistic: bool = False, seniority: str | None = None, relevant: bool | None = None):
        self.optimistic, self.seniority, self.relevant = optimistic, seniority, relevant

    def _seniority(self, title: str) -> str:
        if self.seniority:
            return self.seniority
        for name, rx in self._LEVELS:
            if re.search(rx, title, re.IGNORECASE):
                return name
        return "unspecified"

    def extract(self, v: Vacancy) -> Extraction:
        reqs = [RawRequirement(text=m.group(1).strip(), mandatory=True)
                for m in re.finditer(r"^\s*-\s+(.+)$", v.description, re.MULTILINE)]
        years = [float(m.group(1)) for m in re.finditer(r"(\d+)\+?\s*years", v.description, re.IGNORECASE)]
        relevant = self.relevant if self.relevant is not None else not self._NOT_IT.search(v.title)
        return Extraction(relevant=relevant, seniority=self._seniority(v.title),
                          years_required=min(years) if years else -1,
                          language="en", requirements=reqs, red_flags=[], summary="fake")

    def judge(self, requirements: list[RawRequirement], evidence: dict[int, list[Hit]]) -> list[Verdict]:
        out = []
        for i, _ in enumerate(requirements):
            hits = evidence.get(i, [])
            ids = [h.chunk.id for h in hits]
            if self.optimistic:
                out.append(Verdict(index=i, status="met", evidence_ids=ids, rationale="optimistic"))
                continue
            top = hits[0].chunk if hits else None
            if top is None or top.status == "unknown":
                out.append(Verdict(index=i, status="unknown", evidence_ids=[]))
            elif top.status == "not_done":
                out.append(Verdict(index=i, status="unmet", evidence_ids=[top.id]))
            else:
                out.append(Verdict(index=i, status="met", evidence_ids=[top.id]))
        return out

    def write(self, v: Vacancy, language: str, unmet: list[str], facts: list[FactChunk], rules: str) -> str:
        used = "; ".join(f.text for f in facts[:3])
        return f"Hello! I am applying for {v.title}. {used}"[:900]

    def check(self, letter: str, language: str, facts: list[FactChunk]) -> tuple[bool, list[str]]:
        return True, []
