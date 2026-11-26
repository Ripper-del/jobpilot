"""Pure decision rules: no network, no model, fully unit-tested."""
from __future__ import annotations

from .config import Settings
from .models import Assessment, Decision


def unmet_requirements(a: Assessment, count_unknown: bool) -> list[str]:
    bad = {"unmet", "unknown"} if count_unknown else {"unmet"}
    return [r.text for r in a.requirements if r.mandatory and r.status in bad]


def decide(a: Assessment, settings: Settings) -> Decision:
    if not a.relevant:
        return Decision(action="skip", reason="not a relevant role")
    if a.red_flags:
        return Decision(action="approve", reason="red flags: " + "; ".join(a.red_flags))
    if a.seniority in settings.hard_skip_seniority:
        return Decision(action="hard_skip", reason=f"seniority {a.seniority}")
    if 0 <= settings.hard_skip_years_at_least <= a.years_required:
        return Decision(action="hard_skip", reason=f"requires {a.years_required:g}+ years")
    unmet = unmet_requirements(a, settings.count_unknown_as_unmet)
    if len(unmet) >= settings.approval_unmet_threshold:
        return Decision(action="approve", reason=f"{len(unmet)} unmet mandatory requirements", unmet=unmet)
    return Decision(action="auto", reason=f"{len(unmet)} unmet mandatory requirements", unmet=unmet)
