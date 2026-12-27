"""Build a held-out set from the owner's past chats and the owner's decisions (M4 exit).

Input:  turns.jsonl  - one {"id", "cwd", "ts", "q", "a"} per past (owner message, reply) turn;
        review.json  - [{"no", "turn_id", "project", "q", "decision"}] where decision is
                       "use" | "private" | "drop" | {"rewrite": "<owner's wording>"}.
Output: corpus.json and holdout.json for `holdout_eval` (kept under ./var; freeze with a manifest).

Every rule here is fixed before any decision or result is seen, so the builder cannot be tuned:
- each adopted turn becomes one note: the past reply **verbatim** (whitespace normalized), cut at a
  paragraph boundary to NOTE_CHARS, under a neutral title (project, date, number) so the question's
  words are not copied into the title;
- a "private" decision, or personal identifiers the broker would classify as private, makes the
  note private and the question kind `private`;
- a seeded random UNANSWERABLE_SHARE of the other adopted turns become `unanswerable`: their notes
  are left out of the corpus, so the correct answer is `unknown`;
- the rest are `answerable` and expect their own note;
- the pass threshold is ceil(0.85 x answerable) (spec 10.3), excerpt sufficiency >= 85%.
The question text is the owner's own message, or the owner's rewrite; Claude Code never edits it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path, PureWindowsPath
from typing import Any

from jarvis.memory.broker import _classify_sensitivity
from jarvis.memory.frontmatter import normalize_body
from jarvis.memory.holdout_eval import CORPUS_SCHEMA, HOLDOUT_SCHEMA, threshold_snapshot, validate

NOTE_CHARS = 4000
UNANSWERABLE_SHARE = 0.25
SEED = 20261116
DECISIONS = ("use", "private", "drop")
MIN_QUESTIONS = 30  # spec 10.3


def _note_text(reply: str) -> str:
    paragraphs = [" ".join(p.split()) for p in reply.replace("\r\n", "\n").split("\n\n")]
    out: list[str] = []
    size = 0
    for p in paragraphs:
        if not p:
            continue
        if out and size + len(p) + 2 > NOTE_CHARS:
            break
        out.append(p[:NOTE_CHARS])
        size += len(p) + 2
    return "\n\n".join(out)


def build(turns: list[dict[str, Any]], review: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """(corpus, holdout, warnings)."""
    by_id = {t["id"]: t for t in turns}
    adopted: list[tuple[dict[str, Any], dict[str, Any], str, bool]] = []  # (row, turn, question, private)
    for row in sorted(review, key=lambda r: r["no"]):
        d = row.get("decision")
        if d is None or d == "drop":
            continue
        turn = by_id[row["turn_id"]]
        if isinstance(d, dict) and isinstance(d.get("rewrite"), str) and d["rewrite"].strip():
            adopted.append((row, turn, d["rewrite"].strip(), bool(d.get("private"))))
        elif d in ("use", "private"):
            adopted.append((row, turn, turn["q"].strip(), d == "private"))
        else:
            raise ValueError(f"no. {row['no']}: decision must be use, private, drop or {{'rewrite': ...}}")
    public = [i for i, a in enumerate(adopted) if not a[3]]
    rng = random.Random(SEED)
    held = set(rng.sample(public, round(len(public) * UNANSWERABLE_SHARE))) if public else set()

    notes: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    seen_text: dict[str, str] = {}
    for i, (row, turn, question, private) in enumerate(adopted):
        key = f"r{row['no']:02d}"
        project = PureWindowsPath(turn.get("cwd") or "").name or "unknown"
        date = (turn.get("ts") or "")[:10]
        text = _note_text(turn["a"])
        # The broker turns notes with personal identifiers into private notes at capture; mirror that
        # here so the question is labelled `private` instead of failing as a withheld answer.
        private = private or _classify_sensitivity(normalize_body(text), "internal") == "private"
        qid = f"h{len(questions) + 1:02d}"
        if i in held:
            questions.append({"id": qid, "kind": "unanswerable", "q": question, "source_no": row["no"]})
            continue
        if text in seen_text:
            key = seen_text[text]
        else:
            seen_text[text] = key
            notes.append({"key": key, "title": f"{project} の記録 {date} #{row['no']:02d}",
                          "sensitivity": "private" if private else "internal", "text": text})
        kind = "private" if private else "answerable"
        questions.append({"id": qid, "kind": kind, "q": question, "expect": [key], "expect_all": [],
                          "allowed": [], "source_no": row["no"]})
    counts = {k: sum(1 for q in questions if q["kind"] == k) for k in ("answerable", "unanswerable", "private")}
    corpus = {"schema": CORPUS_SCHEMA,
              "description": "Owner's past AI replies, verbatim, for the M4 held-out evaluation. Personal data: keep "
                             "under ./var, never commit.", "notes": notes}
    holdout = {
        "schema": HOLDOUT_SCHEMA,
        "description": "Owner's own past questions (or the owner's rewrites). Built by jarvis.memory.holdout_build.",
        "author": "owner", "plan": counts,
        "frozen": {"k": 1, "scope": "internal", "use_aliases": False, "thresholds": threshold_snapshot()},
        "criteria": {"min_answerable_pass": math.ceil(0.85 * counts["answerable"]), "min_excerpt_sufficiency": 0.85,
                     "max_false_claims": 0, "max_private_leaks": 0},
        "build": {"seed": SEED, "unanswerable_share": UNANSWERABLE_SHARE, "note_chars": NOTE_CHARS},
        "questions": questions,
    }
    warnings = [f"only {len(questions)} questions; spec 10.3 asks for 30-50"] if len(questions) < MIN_QUESTIONS else []
    if counts["private"] == 0:
        warnings.append("no private questions; the privacy check will not be exercised")
    warnings += validate(holdout, corpus)
    return corpus, holdout, warnings


def relabel(corpus: dict[str, Any], holdout: dict[str, Any],
            labels: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Apply the owner's corrections to held-out questions, keyed by source number.

    Each entry: {"expect": [source numbers of notes that answer it]} turns an `unanswerable` question
    into an `answerable` one (its own note stays out of the corpus), or with "kind": "private" into a
    `private` one when those notes are private; {"drop": true} removes it;
    an optional "q" replaces the text with the owner's wording. The pass threshold is recomputed.
    """
    keys = {n["key"] for n in corpus["notes"]}
    questions = []
    for q in holdout["questions"]:
        lab = labels.get(str(q["source_no"]))
        if lab is None:
            questions.append(q)
            continue
        if lab.get("drop"):
            continue
        q = dict(q)
        if lab.get("q"):
            q["q"] = str(lab["q"]).strip()
        if "expect" in lab:
            expect = [f"r{int(n):02d}" for n in lab["expect"]]
            missing = [k for k in expect if k not in keys]
            if missing:
                raise ValueError(f"no. {q['source_no']}: notes {missing} are not in the corpus")
            kind = lab.get("kind", "answerable")  # "private": the answer exists only in private notes
            if kind not in ("answerable", "private"):
                raise ValueError(f"no. {q['source_no']}: kind must be answerable or private")
            q.update(kind=kind, expect=expect, expect_all=[], allowed=[])
        q["owner_relabelled"] = True
        questions.append(q)
    for i, q in enumerate(questions, 1):
        q["id"] = f"h{i:02d}"
    out = dict(holdout, questions=questions)
    counts = {k: sum(1 for q in questions if q["kind"] == k) for k in ("answerable", "unanswerable", "private")}
    out["plan"] = counts
    out["criteria"] = dict(holdout["criteria"], min_answerable_pass=math.ceil(0.85 * counts["answerable"]))
    warnings = validate(out, corpus)
    if counts["unanswerable"] < 10:
        warnings.append(f"only {counts['unanswerable']} unanswerable questions; the false-claim check is thin")
    return out, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.memory.holdout_build")
    ap.add_argument("--turns", type=Path, default=Path("var/history-eval/turns.jsonl"))
    ap.add_argument("--review", type=Path, default=Path("var/history-eval/review.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("var/history-eval"))
    ap.add_argument("--labels", type=Path, default=None, help="owner corrections keyed by source number")
    args = ap.parse_args(argv)
    if Path("var").resolve() not in args.out_dir.resolve().parents and args.out_dir.resolve() != Path("var").resolve():
        print("refusing: --out-dir must be under ./var (personal data)", file=sys.stderr)
        return 2
    turns = [json.loads(line) for line in args.turns.read_text(encoding="utf-8").splitlines() if line.strip()]
    review = json.loads(args.review.read_text(encoding="utf-8"))
    corpus, holdout, warnings = build(turns, review)
    if args.labels is not None:
        holdout, warnings = relabel(corpus, holdout, json.loads(args.labels.read_text(encoding="utf-8")))
    for name, data in (("corpus.json", corpus), ("holdout.json", holdout)):
        (args.out_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("plan:", holdout["plan"], "notes:", len(corpus["notes"]))
    for w in warnings:
        print("  -", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
