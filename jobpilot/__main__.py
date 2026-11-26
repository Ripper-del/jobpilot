from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import service
from .config import ROOT, Settings, get_settings
from .db import init_db, make_engine, session_factory
from .rag.embeddings import FakeEmbedder, get_embedder

EVAL_DIR = ROOT / "data" / "eval"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jobpilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index-facts", help="chunk facts.md, embed it and store it in pgvector")
    sub.add_parser("ingest", help="fetch new vacancies from the RSS feeds in feeds.yaml")
    co = sub.add_parser("collect", help="broad collection: DOU category x experience, every Djinni keyword")
    co.add_argument("--delay", type=float, default=0.4, help="seconds between requests (be polite)")
    ex = sub.add_parser("export", help="write all vacancies to a JSONL file")
    ex.add_argument("--out", default="data/vacancies.jsonl")
    rp = sub.add_parser("report", help="market statistics and a gap analysis against your facts")
    rp.add_argument("--top", type=int, default=30)
    pr = sub.add_parser("process", help="score and draft letters for unprocessed vacancies")
    pr.add_argument("--limit", type=int, default=10)
    pr.add_argument("--no-live-check", action="store_true", help="do not check that the vacancy is still open")
    hl = sub.add_parser("health", help="feed health: stale sources, failed or collapsed queries (exit code 1 on alerts)")
    hl.add_argument("--stale-hours", type=float, default=36.0)
    sv = sub.add_parser("serve", help="run the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    # evaluation
    sm = sub.add_parser("sample", help="pick a varied sample of real vacancies to label (needs the database)")
    sm.add_argument("--n", type=int, default=80)
    sm.add_argument("--seed", type=int, default=42)
    sm.add_argument("--out", default=str(EVAL_DIR / "sample.jsonl"))
    lb = sub.add_parser("label", help="label the sample in the terminal (resumable)")
    lb.add_argument("--sample", default=str(EVAL_DIR / "sample.jsonl"))
    lb.add_argument("--out", default=str(EVAL_DIR / "golden.jsonl"))
    for name, help_text in (("eval", "measure the scorer against a labelled golden set"),
                            ("eval-factcheck", "measure the letter checker with seeded false claims")):
        e = sub.add_parser(name, help=help_text)
        e.add_argument("--llm", choices=["claude", "fake"], default="claude")
        e.add_argument("--embedder", choices=["settings", "fake"], default="settings")
        e.add_argument("--facts", default=None, help="facts file (default: facts.md, else facts.example.md)")
        if name == "eval":
            e.add_argument("--golden", default=str(EVAL_DIR / "golden.jsonl"))
            e.add_argument("--baseline", default=None, help="baseline metrics JSON to compare against")
            e.add_argument("--save-baseline", action="store_true", help="write the result as the new baseline")
            e.add_argument("--check", action="store_true", help="exit with code 1 on a regression")
            e.add_argument("--tolerance", type=float, default=0.02)
            e.add_argument("--no-save", action="store_true", help="do not write data/eval/results/*.json")
    return p


def _facts_chunks(settings: Settings, facts: str | None):
    from .rag.chunking import parse_facts

    path = Path(facts) if facts else settings.resolve_facts_path()
    return parse_facts(path.read_text(encoding="utf-8")), path


def _make_llm(kind: str, settings: Settings):
    from .llm import ClaudeLLM, FakeLLM

    return FakeLLM() if kind == "fake" else ClaudeLLM(settings)


def cmd_eval(args, settings: Settings) -> int:
    import json
    from datetime import datetime

    from .evals import metrics as M
    from .evals.golden import load_items
    from .evals.runner import run_eval
    from .rag.store import InMemoryStore

    items = load_items(Path(args.golden))
    labelled = [i for i in items if i.labelled]
    if not labelled:
        print(f"no labelled items in {args.golden}. Run: python -m jobpilot sample, then python -m jobpilot label")
        return 2
    parsed, facts_path = _facts_chunks(settings, args.facts)
    embedder = FakeEmbedder() if args.embedder == "fake" else get_embedder(settings)  # fixed 1024 dims: stable CI
    store = InMemoryStore()
    store.replace_all(parsed.chunks, embedder.embed([c.text for c in parsed.chunks]))
    metrics = run_eval(labelled, _make_llm(args.llm, settings), embedder, store, settings)
    metrics["facts_file"] = facts_path.name
    metrics["llm"] = args.llm
    print(M.format_metrics(metrics))

    if not args.no_save:
        out = EVAL_DIR / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nsaved {out}")
    if args.save_baseline:
        target = Path(args.baseline or EVAL_DIR / "baseline.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"baseline written to {target}")
    if args.baseline and not args.save_baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        problems = M.compare(metrics, baseline, args.tolerance)
        if problems:
            print("\nREGRESSION against baseline:")
            for line in problems:
                print(f"  - {line}")
            return 1 if args.check else 0
        print("\nno regression against the baseline")
    return 0


def cmd_factcheck(args, settings: Settings) -> int:
    from .evals.factcheck import evaluate_factcheck, format_factcheck, seeded_cases

    parsed, _ = _facts_chunks(settings, args.facts)
    cases = seeded_cases(parsed.chunks)
    print(format_factcheck(evaluate_factcheck(cases, _make_llm(args.llm, settings), parsed.chunks)))
    return 0


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("jobpilot.api:app", host=args.host, port=args.port)
        return
    if args.cmd == "label":
        from .evals.labeling import label_loop

        done, total = label_loop(Path(args.sample), Path(args.out))
        print(f"{done}/{total} labelled -> {args.out}")
        return
    if args.cmd == "eval":
        sys.exit(cmd_eval(args, settings))
    if args.cmd == "eval-factcheck":
        sys.exit(cmd_factcheck(args, settings))

    engine = make_engine(settings)
    init_db(engine)
    with session_factory(engine)() as session:
        embedder = get_embedder(settings)
        if args.cmd == "index-facts":
            print(f"indexed {service.index_facts(session, embedder, settings)} chunks")
        elif args.cmd == "ingest":
            print(f"{service.ingest(session)} new vacancies")
        elif args.cmd == "collect":
            new, updated, st = service.collect_all(session, delay=args.delay)
            print(f"{st.requests} requests ({st.failed} failed): {st.seen} unique vacancies seen "
                  f"({', '.join(f'{k} {v}' for k, v in st.per_source.items())}); "
                  f"{new} new in the database, {updated} updated")
            from . import health

            for alert in health.check_health(session):
                print(f"ALERT {alert}")
        elif args.cmd == "health":
            from . import health

            alerts = health.check_health(session, stale_hours=args.stale_hours)
            print("\n".join(str(a) for a in alerts) if alerts else "feeds look healthy")
            if alerts:
                sys.exit(1)
        elif args.cmd == "export":
            print(f"exported {service.export_jsonl(session, Path(args.out))} vacancies to {args.out}")
        elif args.cmd == "report":
            from .analytics import build_report, format_report

            report = build_report(service.load_all_vacancies(session), service.load_facts(settings).chunks, args.top)
            print(format_report(report))
        elif args.cmd == "sample":
            from .evals.golden import save_items
            from .evals.sampling import build_sample

            items = build_sample(service.load_all_vacancies(session), n=args.n, seed=args.seed)
            save_items(Path(args.out), items)
            print(f"{len(items)} vacancies written to {args.out}. Next: python -m jobpilot label")
        elif args.cmd == "process":
            from .llm import ClaudeLLM

            llm = ClaudeLLM(settings)
            for vid in service.unprocessed_ids(session, args.limit):
                o = service.process_vacancy(session, vid, llm, embedder, settings,
                                            live_check=not args.no_live_check)
                print(f"{vid}: {o.status} [{o.liveness}] ({o.decision.action}: {o.decision.reason})")


if __name__ == "__main__":
    main()
