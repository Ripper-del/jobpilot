"""Turn the facts file into small, status-tagged chunks.

One bullet = one chunk, so retrieval returns a precise fact together with the
section it came from (CONFIRMED / NOT DONE / UNKNOWN). The status travels with the
chunk and is later used by the grounding guard in the pipeline.

A bullet may continue on the next lines (indented, no new "-"); the continuation belongs
to the same chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import FactChunk

_BULLET = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")


@dataclass
class ParsedFacts:
    chunks: list[FactChunk]
    rules: str          # "Writing rules" section, passed to the writer verbatim


def _status_for(heading: str) -> str | None:
    h = heading.upper()
    if "WRITING RULES" in h:
        return None
    if "NOT DONE" in h:
        return "not_done"
    if "UNKNOWN" in h:
        return "unknown"
    if "CONFIRMED" in h:
        return "confirmed"
    return None


def parse_facts(markdown: str) -> ParsedFacts:
    chunks: list[FactChunk] = []
    rules: list[str] = []
    heading = ""
    status: str | None = None
    in_rules = False
    current: list[str] | None = None     # lines of the bullet being read

    def flush() -> None:
        nonlocal current
        if current is not None and status is not None:
            chunks.append(FactChunk(id=len(chunks) + 1, section=heading, status=status,
                                    text=" ".join(part.strip() for part in current)))
        current = None

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("## "):
            flush()
            heading = line[3:].strip()
            in_rules = "WRITING RULES" in heading.upper()
            status = _status_for(heading)
            continue
        if in_rules:
            if line.strip():
                rules.append(line)
            continue
        if status is None:
            continue
        m = _BULLET.match(line)
        if m:
            flush()
            current = [m.group(1)]
        elif current is not None and line.strip() and line[:1] in (" ", "\t"):
            current.append(line)         # continuation of the previous bullet
        else:
            flush()
    flush()
    return ParsedFacts(chunks=chunks, rules="\n".join(rules))
