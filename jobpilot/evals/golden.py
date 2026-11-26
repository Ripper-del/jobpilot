"""Golden set: vacancies with the labels a human assigned to them.

Each item carries the vacancy text itself (a snapshot), so an evaluation run is
reproducible even after the vacancy disappears from the site.

Labels (what YOU decide, independently of the system):
  relevant     is this a role you would consider at all?
  seniority    intern | junior | middle | senior | lead | principal | unspecified
  decision     skip     do not apply (irrelevant, too senior, hopeless)
               approve  worth a look but a human must decide (several requirements you lack)
               auto     a clear match, would apply without further thought
  unmet_terms  words from the vacancy naming requirements you do NOT meet
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..models import Seniority, Vacancy

Decision = Literal["skip", "approve", "auto"]


class GoldItem(BaseModel):
    id: str
    source: str = ""
    url: str = ""
    title: str
    company: str = ""
    description: str
    relevant: bool | None = None
    seniority: Seniority | None = None
    decision: Decision | None = None
    unmet_terms: list[str] = []

    @property
    def labelled(self) -> bool:
        return self.relevant is not None and self.seniority is not None and self.decision is not None

    def vacancy(self) -> Vacancy:
        return Vacancy(id=self.id, source=self.source or "gold", url=self.url, title=self.title,
                       company=self.company, description=self.description)


def load_items(path: Path) -> list[GoldItem]:
    if not path.exists():
        return []
    return [GoldItem.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def save_items(path: Path, items: list[GoldItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.model_dump(), ensure_ascii=False) + "\n")
