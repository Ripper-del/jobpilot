"""Interactive labelling in the terminal. Resumable: progress is written after every item."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .golden import GoldItem, load_items, save_items

SENIORITY_KEYS = {"i": "intern", "j": "junior", "m": "middle", "s": "senior", "l": "lead", "u": "unspecified"}
DECISION_KEYS = {"s": "skip", "a": "approve", "p": "auto"}

HELP = """
Label what YOU would do, before looking at what the system says.
  relevant     y / n          would you consider this kind of role at all?
  seniority    i j m s l u    intern, junior, middle, senior, lead, unspecified
  decision     s skip         irrelevant, too senior or hopeless
               a approve      worth a look, but you lack several requirements: a human decides
               p apply        a clear match, you would apply without further thought
  unmet        words from the vacancy naming requirements you do NOT meet, comma separated
               (for example: kubernetes, rabbitmq, 3+ years). Empty if you meet everything.
  Type q at any prompt to save and quit, b to skip this vacancy for now.
"""


class Quit(Exception):
    pass


class Back(Exception):
    pass


def _ask(prompt: str, valid: dict[str, str] | None, read: Callable[[str], str]) -> str:
    while True:
        raw = read(prompt).strip().lower()
        if raw == "q":
            raise Quit
        if raw == "b":
            raise Back
        if valid is None:
            return raw
        if raw in valid:
            return raw


def label_item(item: GoldItem, read: Callable[[str], str] = input, show: Callable[[str], None] = print) -> GoldItem:
    show("\n" + "=" * 78)
    show(f"{item.title}  |  {item.company or '-'}  |  {item.source}")
    show(item.url)
    show("-" * 78)
    show(item.description[:2200] + (" [...]" if len(item.description) > 2200 else ""))
    show("-" * 78)
    rel = _ask("relevant? [y/n]: ", {"y": "y", "n": "n"}, read)
    sen = _ask("seniority [i/j/m/s/l/u]: ", SENIORITY_KEYS, read)
    dec = _ask("decision [s=skip / a=approve / p=apply]: ", DECISION_KEYS, read)
    unmet = _ask("unmet requirements (comma separated, empty if none): ", None, read)
    item.relevant = rel == "y"
    item.seniority = SENIORITY_KEYS[sen]       # type: ignore[assignment]
    item.decision = DECISION_KEYS[dec]         # type: ignore[assignment]
    item.unmet_terms = [t.strip() for t in unmet.split(",") if t.strip()]
    return item


def label_loop(sample_path: Path, out_path: Path, read: Callable[[str], str] = input,
               show: Callable[[str], None] = print) -> tuple[int, int]:
    """Label every item of the sample that is not yet in `out_path`. Returns (labelled, total)."""
    sample = load_items(sample_path)
    done = {i.id: i for i in load_items(out_path) if i.labelled}
    todo = [s for s in sample if s.id not in done]
    show(HELP)
    show(f"{len(done)} already labelled, {len(todo)} to go.")
    try:
        for n, item in enumerate(todo, 1):
            show(f"\n[{len(done) + 1}/{len(sample)}]")
            try:
                done[item.id] = label_item(item, read, show)
            except Back:
                continue
            save_items(out_path, list(done.values()))
    except (Quit, EOFError, KeyboardInterrupt):
        show("\nSaved. Run the same command to continue.")
    save_items(out_path, list(done.values()))
    return len(done), len(sample)
