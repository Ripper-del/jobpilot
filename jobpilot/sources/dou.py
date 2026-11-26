from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from ..models import Vacancy
from . import fetch_all, html_to_text, parse_published


def parse_feed(xml_text: str) -> list[Vacancy]:
    out: list[Vacancy] = []
    for item in ET.fromstring(xml_text).iter("item"):
        link = (item.findtext("link") or "").strip()
        m = re.search(r"/vacancies/(\d+)/", link)
        if not m:
            continue
        full = html_to_text(item.findtext("title") or "")
        title, company = full, ""
        # "Title в Company, від $600, Київ"
        mt = re.match(r"^(.*?)\s+в\s+(.+?)(?:,.*)?$", full)
        if mt:
            title, company = mt.group(1).strip(), mt.group(2).strip()
        out.append(Vacancy(
            id=f"dou:{m.group(1)}", source="dou", url=link.split("?")[0], title=title, company=company,
            description=html_to_text(item.findtext("description") or ""),
            published=parse_published(item.findtext("pubDate") or ""),
        ))
    return out


def fetch_vacancies(feeds: list[str]) -> list[Vacancy]:
    return fetch_all(feeds, parse_feed)
