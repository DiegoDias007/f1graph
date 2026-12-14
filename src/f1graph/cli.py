"""Command-line interface for querying F1Graph directly from the terminal."""

from __future__ import annotations

import argparse
import sys

from f1graph.api.app import build_container
from f1graph.models import AskResponse


def print_response(resp: AskResponse, show_cypher: bool = True) -> None:
    print("\n=== RESPOSTA ===")
    print(resp.answer)
    print(f"\n[Modelo: {resp.model} | Latência: {resp.latency_ms} ms]")

    if resp.tool_calls:
        print("\n=== FERRAMENTAS ACIONADAS ===")
        for tc in resp.tool_calls:
            status = "OK" if tc.ok else "ERRO"
            print(f"- {tc.tool}({tc.arguments}) -> [{status}] {tc.summary}")

    if show_cypher and resp.cypher_queries:
        print("\n=== CONSULTAS CYPHER EXECUTADAS ===")
        for idx, cq in enumerate(resp.cypher_queries, start=1):
            print(f"[{idx}] ({cq.tool}, {cq.row_count} linhas) params={cq.params}")
            print(cq.query)

    if resp.vector_chunks:
        print("\n=== TRECHOS VETORIAIS (RAG) ===")
        for chunk in resp.vector_chunks:
            print(
                f"- {chunk.doc_id} :: {chunk.section} (score={chunk.score}) | Fonte: {chunk.source}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI do sistema especialista F1Graph.")
    parser.add_argument("question", nargs="?", help="Pergunta única em linguagem natural.")
    parser.add_argument(
        "--no-cypher",
        action="store_true",
        help="Oculta as consultas Cypher executadas na saída.",
    )
    args = parser.parse_args()

    container = build_container()
    try:
        if args.question:
            resp = container.agent.ask(args.question)
            print_response(resp, show_cypher=not args.no_cypher)
            return

        print("F1Graph CLI iniciado. Digite sua pergunta (ou 'sair' para encerrar).")
        while True:
            try:
                question = input("\nPergunta> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question or question.lower() in {"sair", "exit", "quit"}:
                break
            resp = container.agent.ask(question)
            print_response(resp, show_cypher=not args.no_cypher)
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        container.close()


if __name__ == "__main__":
    main()
