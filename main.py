"""CLI runner for indexing the policy PDF, running assessment queries, and interactive Q&A."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from rag import answer, ensure_indexed
from src.config import get_settings
from src.render_screenshot import save_terminal_screenshot

console = Console()


def run_questions(questions_file: Path, output_json: Path | None = None) -> list[dict]:
    """Execute a JSON list of assessment questions and print formatted results."""
    raw = json.loads(questions_file.read_text(encoding="utf-8"))
    results: list[dict] = []

    table = Table(title="Assessment Question Evaluation", show_lines=True)
    table.add_column("ID", style="bold cyan", width=5)
    table.add_column("Question", style="white", width=44)
    table.add_column("Generated Answer", style="green", width=32)
    table.add_column("Sources", style="yellow", width=22)

    for idx, item in enumerate(raw, start=1):
        qid = item.get("id", f"Q{idx}") if isinstance(item, dict) else f"Q{idx}"
        q_text = item["question"] if isinstance(item, dict) else str(item)
        res = answer(q_text)
        record = {
            "id": qid,
            "question": q_text,
            "answer": res["answer"],
            "sources": res["sources"],
        }
        if isinstance(item, dict) and "expected" in item:
            record["expected"] = item["expected"]
        results.append(record)
        sources_str = ", ".join(str(s) for s in res["sources"]) if res["sources"] else "-"
        table.add_row(qid, escape(q_text), escape(res["answer"]), escape(sources_str))

    console.print(table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        console.print(f"[dim]Saved JSON results to {output_json}[/dim]")

    return results


def _build_plain_summary(results: list[dict], count: int, status: str, cfg) -> str:
    lines = [
        "$ python main.py --questions-file questions.json",
        f"Collection: {cfg.collection_name} ({count} chunks, {status})",
        f"Embedding: {cfg.embedding_provider} | LLM: {cfg.llm_provider}",
        "=" * 92,
    ]
    for r in results:
        q_wrapped = textwrap.wrap(r["question"], width=78) or [""]
        lines.append(f"[{r['id']}] Question: {q_wrapped[0]}")
        for cont in q_wrapped[1:]:
            lines.append(f"               {cont}")
        a_wrapped = textwrap.wrap(r["answer"], width=78) or [""]
        lines.append(f"     Answer:   {a_wrapped[0]}")
        for cont in a_wrapped[1:]:
            lines.append(f"               {cont}")
        srcs = ", ".join(str(s) for s in r["sources"]) if r["sources"] else "[]"
        lines.append(f"     Sources:  {srcs}")
        lines.append("-" * 92)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirai Policy Handbook RAG CLI")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB index from PDF.")
    parser.add_argument("--question", "-q", type=str, help="Ask a single question.")
    parser.add_argument("--questions-file", "-f", type=Path, help="Path to JSON file of questions.")
    parser.add_argument("--output-json", "-o", type=Path, help="Optional output path for JSON results.")
    parser.add_argument("--screenshot", type=Path, help="Optional PNG path to save execution output screenshot.")
    args = parser.parse_args()

    cfg = get_settings()
    count, rebuilt = ensure_indexed(force_rebuild=args.rebuild, settings=cfg)
    status = "rebuilt from PDF" if rebuilt else "loaded from persisted ChromaDB"
    console.print(
        Panel.fit(
            f"[bold]Mirai Policy Handbook RAG[/bold]\n"
            f"Collection: [cyan]{cfg.collection_name}[/cyan] ({count} chunks, {status})\n"
            f"Embedding: [magenta]{cfg.embedding_provider}[/magenta] | LLM: [magenta]{cfg.llm_provider}[/magenta]",
            border_style="blue",
        )
    )

    if args.question:
        res = answer(args.question)
        console.print_json(data=res)
        return

    qfile = args.questions_file or (cfg.project_root / "questions.json")
    if args.questions_file or qfile.exists():
        results = run_questions(qfile, args.output_json)
        if args.screenshot is not None:
            summary = _build_plain_summary(results, count, status, cfg)
            save_terminal_screenshot(summary, args.screenshot)
            console.print(f"[dim]Saved screenshot to {args.screenshot}[/dim]")
        return

    console.print("Interactive mode (type 'exit' to quit):")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = answer(q)
        console.print_json(data=res)


if __name__ == "__main__":
    main()
