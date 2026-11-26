from pathlib import Path

from jobpilot.sources import djinni, dou, html_to_text

FIX = Path(__file__).parent / "fixtures"


def test_dou_feed_parsing():
    items = dou.parse_feed((FIX / "dou.xml").read_text(encoding="utf-8"))
    assert items
    v = items[0]
    assert v.id.startswith("dou:") and v.url.startswith("https://jobs.dou.ua/")
    assert "utm_source" not in v.url and v.title and v.description and v.published


def test_dou_company_is_split_from_the_title():
    items = dou.parse_feed((FIX / "dou.xml").read_text(encoding="utf-8"))
    assert all("," not in v.company for v in items)
    assert any(v.company for v in items)


def test_djinni_feed_parsing():
    items = djinni.parse_feed((FIX / "djinni.xml").read_text(encoding="utf-8"))
    assert items
    assert all(v.id.startswith("djinni:") and v.title and v.description for v in items)


def test_html_to_text_keeps_list_structure():
    assert html_to_text("<ul><li>One</li><li>Two &amp; three</li></ul>") == "- One\n- Two & three"
