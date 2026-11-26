"""Pick a varied sample of real vacancies to label.

Only vacancies you could realistically consider (relevant role, junior/middle/unspecified,
asking up to 3 years) are sampled, spread over sources and levels so the golden set is not
all one kind of vacancy. The seed is fixed: the same database gives the same sample.
"""
from __future__ import annotations

import random
from collections import defaultdict

from ..analytics import is_relevant, level, min_years
from ..models import Vacancy
from .golden import GoldItem


def eligible(v: Vacancy) -> bool:
    years = min_years(v)
    return is_relevant(v) and level(v) in ("junior", "middle", "unspecified") and (years is None or years <= 3)


def build_sample(vacancies: list[Vacancy], n: int = 80, seed: int = 42,
                 exclude_ids: set[str] | None = None) -> list[GoldItem]:
    exclude = exclude_ids or set()
    buckets: dict[tuple[str, str], list[Vacancy]] = defaultdict(list)
    seen_keys: set[str] = set()
    for v in sorted(vacancies, key=lambda x: x.id):
        if v.id in exclude or not eligible(v) or len(v.description) < 200:
            continue
        key = f"{v.company.casefold()}|{v.title.casefold()}"
        if v.company and key in seen_keys:
            continue                              # same company posted the same title twice
        seen_keys.add(key)
        buckets[(v.source, level(v))].append(v)
    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)
    order = sorted(buckets)
    picked: list[Vacancy] = []
    while len(picked) < n and any(buckets.values()):
        for key in order:
            if buckets[key] and len(picked) < n:
                picked.append(buckets[key].pop())
    return [GoldItem(id=v.id, source=v.source, url=v.url, title=v.title, company=v.company,
                     description=v.description) for v in picked]
