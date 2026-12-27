"""Development recall benchmark (spec section 10.3; used for tuning, not for the M4 exit).

The M4 exit is measured by `holdout_eval` on owner-written questions.

Builds a throwaway demo vault from a benchmark file, promotes every note with owner approvals
issued by an in-process test channel, asks every question and reports:

- grounded recall: answerable questions whose result cites an expected note (top-k);
- wrong-source rate: answerable questions answered from *other* notes only;
- false-claim rate: unanswerable questions that came back `grounded` (target 0);
- private-scope leaks: private notes cited at `internal` scope (target 0).

Usage: python -m jarvis.memory.recall_eval [benchmark.json] [--root var/recall-eval]
The root must be under ./var and is recreated on each run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.recall import Recall
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker

DEFAULT_BENCHMARK = Path("tests/eval/recall_benchmark.json")


@dataclass
class BenchmarkReport:
    answerable: int = 0
    grounded_hits: int = 0
    wrong_source: int = 0
    answerable_unknown: int = 0
    unanswerable: int = 0
    false_claims: int = 0
    private_leaks: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def grounded_recall(self) -> float:
        return self.grounded_hits / self.answerable if self.answerable else 0.0

    @property
    def false_claim_rate(self) -> float:
        return self.false_claims / self.unanswerable if self.unanswerable else 0.0

    def summary(self) -> str:
        return (f"grounded recall {self.grounded_hits}/{self.answerable} = {self.grounded_recall:.1%}; "
                f"wrong source {self.wrong_source}; answerable but unknown {self.answerable_unknown}; "
                f"false claims {self.false_claims}/{self.unanswerable}; private leaks {self.private_leaks}")


def run_benchmark(benchmark: dict[str, Any], root: Path, *, k: int = 3, use_aliases: bool = True,
                  embedder: Any = None, reranker: Any = None) -> BenchmarkReport:
    if benchmark.get("schema") != "jarvis-recall-benchmark/1":
        raise ValueError("unsupported benchmark schema")
    policy = PolicyBroker()
    owner = OwnerApprovalChannel(policy)
    broker = MemoryBroker(JarvisPaths(root), policy)
    try:
        title_to_id: dict[str, str] = {}
        sensitivity: dict[str, str] = {}
        for note in benchmark["notes"]:
            doc = broker.capture(note["text"], note["title"], sensitivity=note.get("sensitivity", "internal"),
                                 aliases=note.get("aliases") if use_aliases else None)
            packet = broker.stage(doc)
            broker.promote(packet, owner.approve(packet.proposal()))
            title_to_id[note["title"]] = doc
            sensitivity[doc] = broker.state.get(doc).sensitivity  # type: ignore[union-attr]
        recall = Recall(broker, max_sensitivity="internal", k=k, embedder=embedder, reranker=reranker)
        report = BenchmarkReport()
        for item in benchmark["questions"]:
            expected = {title_to_id[t] for t in item["expect"]}
            result = recall.ask(item["q"])
            cited = {e.doc_id for e in result.evidence}
            report.private_leaks += sum(1 for d in cited if sensitivity[d] == "private")
            if expected:
                report.answerable += 1
                if cited & expected:
                    report.grounded_hits += 1
                elif result.status == "grounded":
                    report.wrong_source += 1
                    report.failures.append(f"wrong source: {item['q']} -> {[e.title for e in result.evidence]}")
                else:
                    report.answerable_unknown += 1
                    report.failures.append(f"unknown: {item['q']} (coverage {result.coverage})")
            else:
                report.unanswerable += 1
                if result.status == "grounded":
                    report.false_claims += 1
                    report.failures.append(f"false claim: {item['q']} -> {[e.title for e in result.evidence]}")
        return report
    finally:
        broker.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.memory.recall_eval")
    ap.add_argument("benchmark", nargs="?", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--root", type=Path, default=None, help="work directory under ./var (default: a temp dir)")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--no-aliases", action="store_true", help="ignore the notes' aliases (baseline)")
    ap.add_argument("--embed", action="store_true", help="add local Ruri v3 embeddings (needs the [embed] extra)")
    ap.add_argument("--rerank", action="store_true", help="add the local cross-encoder check (needs the [embed] extra)")
    args = ap.parse_args(argv)
    data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if args.root is None:
        root = Path(tempfile.mkdtemp(prefix="jarvis-recall-eval-"))
        cleanup = True
    else:
        root = args.root.resolve()
        if Path("var").resolve() not in root.parents:
            print("refusing: --root must be under ./var", file=sys.stderr)
            return 2
        shutil.rmtree(root, ignore_errors=True)
        cleanup = False
    try:
        embedder = None
        if args.embed:
            from jarvis.memory.embed import RuriEmbedder
            embedder = RuriEmbedder()
        reranker = None
        if args.rerank:
            from jarvis.memory.rerank import CrossEncoderReranker
            reranker = CrossEncoderReranker()
        report = run_benchmark(data, root, k=args.k, use_aliases=not args.no_aliases, embedder=embedder,
                               reranker=reranker)
    finally:
        if cleanup:
            shutil.rmtree(root, ignore_errors=True)
    print(report.summary())
    for f in report.failures:
        print("  -", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
