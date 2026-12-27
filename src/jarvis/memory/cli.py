"""Owner CLI for grounded recall over an isolated vault (M4).

    python -m jarvis.memory.cli --root var/obsidian-demo ask "バックアップの暗号化方式は？"
    python -m jarvis.memory.cli --root var/obsidian-demo ask --embed --rerank "バックアップの暗号化方式は？"
    python -m jarvis.memory.cli --root var/obsidian-demo feedback <query_id> helpful --doc <doc_id>
    python -m jarvis.memory.cli --root var/obsidian-demo feedback-summary
    python -m jarvis.memory.cli --root var/obsidian-demo aliases <doc_id> 起床時間 "wake up time"

--root must be under ./var (never a personal vault). Private notes are searched only with
--scope private.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker, MemoryError_
from jarvis.memory.frontmatter import MalformedNote
from jarvis.memory.recall import RATINGS, SENSITIVITY_ORDER, Recall, RecallError
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.memory.cli")
    ap.add_argument("--root", type=Path, default=Path("var/obsidian-demo"))
    ap.add_argument("--scope", choices=SENSITIVITY_ORDER, default="internal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=1, help="notes to cite (default 1, as measured; ADR-0003)")
    ask.add_argument("--embed", action="store_true",
                     help="add the local Ruri v3 embedding; vectors are kept in <root>/state/embeddings.sqlite")
    ask.add_argument("--rerank", action="store_true", help="add the local cross-encoder check")
    fb = sub.add_parser("feedback")
    fb.add_argument("query_id")
    fb.add_argument("rating", choices=RATINGS)
    fb.add_argument("--doc", default=None, help="cited doc id (or, for 'missing', the note that should have come up)")
    fb.add_argument("--note", default="")
    sub.add_parser("feedback-summary")
    al = sub.add_parser("aliases", help="replace the aliases of an approved note (owner confirmation)")
    al.add_argument("doc_id")
    al.add_argument("alias", nargs="*", help="new aliases; none clears them")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    if Path("var").resolve() not in root.parents:
        print("refusing: --root must be under ./var", file=sys.stderr)
        return 2
    if not (root / "vault").exists():
        print(f"refusing: no JARVIS vault at {root} (create one with jarvis.demo --keep)", file=sys.stderr)
        return 2
    paths = JarvisPaths(root)
    broker = MemoryBroker(paths, PolicyBroker())
    store = None
    try:
        embedder = reranker = None
        if getattr(args, "embed", False) or getattr(args, "rerank", False):
            from jarvis.memory.embed import EmbeddingCache, EmbeddingUnavailable, RuriEmbedder
            from jarvis.memory.rerank import CrossEncoderReranker
            try:
                if args.embed:
                    store = EmbeddingCache(paths.db.parent / "embeddings.sqlite")
                    embedder = RuriEmbedder(cache=store)
                if args.rerank:
                    reranker = CrossEncoderReranker()
            except EmbeddingUnavailable as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        recall = Recall(broker, max_sensitivity=args.scope, k=getattr(args, "k", 1), embedder=embedder,
                        reranker=reranker)
        if args.cmd == "ask":
            result = recall.ask(args.question)
            print(result.render())
            for ev in result.evidence:
                print(f"  doc_id: {ev.doc_id}")
            for rel in result.related:
                print(f"  related doc_id (not evidence): {rel.doc_id}")
        elif args.cmd == "feedback":
            print("recorded:", recall.feedback(args.query_id, args.rating, doc_id=args.doc, note=args.note))
        elif args.cmd == "aliases":
            proposal = broker.aliases_proposal(args.doc_id, args.alias)
            row = broker.state.get(args.doc_id)
            print(f"note: {row.title if row else '?'}\nnew aliases: {proposal.params['aliases'] or '(none)'}")
            if not _confirm(args.doc_id):
                return 3
            done = broker.set_aliases(proposal, OwnerApprovalChannel(broker.policy).approve(proposal))
            print("aliases set:", done or "(none)")
        else:
            for doc_id, title, counts in recall.feedback_summary():
                print(f"{doc_id}  {title}  {counts}")
    except (RecallError, MemoryError_, MalformedNote) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        broker.close()
        if store is not None:
            store.close()
    return 0


def _confirm(doc_id: str) -> bool:
    """Interactive owner confirmation; refuses piped input (not authentication, see ADR-0002)."""
    if not sys.stdin.isatty():
        print("refusing: this step needs an interactive owner confirmation (stdin is not a terminal)",
              file=sys.stderr)
        return False
    answer = input(f"Type the first 8 characters of the note id ({doc_id[:8]}) to approve: ")
    return answer.strip() == doc_id[:8]


if __name__ == "__main__":
    raise SystemExit(main())
