"""Versioned annotation sidecar for held-out sets (M4 evaluation handoff 2026-11-20, Slice B). Development only.

A sidecar adds semantic labels to an existing question file *without changing it*: it is keyed by the SHA-256
of the question file and of the corpus, and by item id. It never edits manifests, results, usage records or
sealed reviews, and its rescoring is marked retrospective and unofficial.

Per item (one current revision; earlier revisions kept in `history`):
- `allowed_scope`: the sensitivity scope the question is asked at (public / internal / private).
- `sources`: every note the annotator considered, with its sensitivity *as recorded in the corpus*
  (checked), so one question can involve notes of different classes. Access control stays per note.
- `domain_specificity`: descriptive only (general / domain / personal); never permission or evidence.
- `support_in_allowed_corpus`: full / partial / none / unresolved, judged only from notes inside
  `allowed_scope` (a private source neither forbids an answer from permitted notes nor provides one).
- `required_answer_elements`, `evidence` (spans in allowed notes), `missing_elements`.
- `expected_memory_behavior`: answer_from_source / unknown.
- provenance: `reviewer`, `review_method`, `reviewed_at`, `prior_label` (the question file's `kind`, copied,
  never used to infer the new label), `proposed_label`, `reason`, `adoption` (proposed / adopted / rejected).

Evidence span: `{"key", "start", "end", "quote"}`, where start/end are Python character indices into the
corpus note's `text` exactly as stored in the corpus file, and `quote == text[start:end]`. Several spans stay
separate; nothing joins them into one quote. Labels and spans belong to the evaluator only: recall never
reads this file. Sidecars quote personal notes, so keep them under ./var.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from jarvis.security.scanners import scan_secrets

SCHEMA = "jarvis-holdout-annotation/1"
SCOPES = ("public", "internal", "private")
SUPPORT = ("full", "partial", "none", "unresolved")
BEHAVIOR = ("answer_from_source", "unknown")
SPECIFICITY = ("general", "domain", "personal")
ADOPTION = ("proposed", "adopted", "rejected")
LABELS = ("answerable", "unanswerable", "private")
ITEM_FIELDS = {"item_id", "annotation_revision", "allowed_scope", "sources", "domain_specificity",
               "support_in_allowed_corpus", "required_answer_elements", "evidence", "missing_elements",
               "expected_memory_behavior", "reviewer", "review_method", "reviewed_at", "prior_label",
               "proposed_label", "reason", "adoption", "history"}
TEXT_FIELDS = ("required_answer_elements", "missing_elements", "reason", "review_method")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def template(holdout_bytes: bytes, corpus_bytes: bytes, scope: str | None = None) -> dict[str, Any]:
    """An empty sidecar: every item unresolved and proposed. Only `prior_label` is copied from the question
    file; nothing semantic is inferred from it."""
    holdout = json.loads(holdout_bytes.decode("utf-8"))
    scope = scope or holdout.get("frozen", {}).get("scope", "internal")
    items = [{"item_id": q["id"], "annotation_revision": 1, "allowed_scope": scope, "sources": [],
              "domain_specificity": None, "support_in_allowed_corpus": "unresolved",
              "required_answer_elements": [], "evidence": [], "missing_elements": [],
              "expected_memory_behavior": None, "reviewer": None, "review_method": None, "reviewed_at": None,
              "prior_label": q["kind"], "proposed_label": None, "reason": "", "adoption": "proposed", "history": []}
             for q in holdout["questions"]]
    return {"schema": SCHEMA, "dataset_sha256": sha256_bytes(holdout_bytes),
            "corpus_sha256": sha256_bytes(corpus_bytes), "development_only": True, "items": items}


def _texts(item: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for f in TEXT_FIELDS:
        v = item.get(f)
        out.extend(v if isinstance(v, list) else [v] if isinstance(v, str) else [])
    return out


def validate(sidecar: dict[str, Any], holdout_bytes: bytes, corpus_bytes: bytes) -> list[str]:
    errors: list[str] = []
    if sidecar.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA}"]
    if sidecar.get("dataset_sha256") != sha256_bytes(holdout_bytes):
        errors.append("dataset_sha256 does not match the question file")
    if sidecar.get("corpus_sha256") != sha256_bytes(corpus_bytes):
        errors.append("corpus_sha256 does not match the corpus")
    if sidecar.get("development_only") is not True:
        errors.append("development_only must be true")
    holdout = json.loads(holdout_bytes.decode("utf-8"))
    kinds = {q["id"]: q["kind"] for q in holdout["questions"]}
    notes = {n["key"]: n for n in json.loads(corpus_bytes.decode("utf-8"))["notes"]}
    seen: set[str] = set()
    for it in sidecar.get("items", []):
        iid = it.get("item_id")
        p = f"{iid}:"
        if iid not in kinds:
            errors.append(f"{p} unknown item id")
            continue
        if iid in seen:
            errors.append(f"{p} duplicate item")
        seen.add(iid)
        if set(it) != ITEM_FIELDS:
            errors.append(f"{p} fields must be exactly {sorted(ITEM_FIELDS)}")
            continue
        errors += [f"{p} {m}" for m in _check_item(it, kinds[iid], notes)]
    missing = sorted(set(kinds) - seen)
    if missing:
        errors.append(f"items missing from the sidecar: {missing}")
    return errors


def _check_item(it: dict[str, Any], kind: str, notes: dict[str, Any]) -> list[str]:
    e: list[str] = []
    scope = it["allowed_scope"]
    if scope not in SCOPES:
        return [f"allowed_scope must be one of {SCOPES} (lowercase)"]
    rank = SCOPES.index(scope)
    if it["prior_label"] != kind:
        e.append(f"prior_label must be the question file's kind ({kind})")
    if not isinstance(it["annotation_revision"], int) or it["annotation_revision"] != len(it["history"]) + 1:
        e.append("annotation_revision must be len(history) + 1")
    for s in it["sources"]:
        note = notes.get(s.get("key"))
        if note is None:
            e.append(f"unknown source {s.get('key')!r}")
        elif s.get("sensitivity") != note["sensitivity"]:
            e.append(f"source {s['key']}: sensitivity must match the corpus ({note['sensitivity']})")
    listed = {s.get("key") for s in it["sources"]}
    for sp in it["evidence"]:
        key, start, end = sp.get("key"), sp.get("start"), sp.get("end")
        note = notes.get(key)
        if note is None:
            e.append(f"evidence from unknown note {key!r}")
            continue
        if key not in listed:
            e.append(f"evidence note {key} must also be listed in sources")
        if SCOPES.index(note["sensitivity"]) > rank:
            e.append(f"evidence note {key} is outside allowed_scope {scope}")
        text = note["text"]
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            e.append(f"evidence {key}: offsets out of range")
        elif text[start:end] != sp.get("quote"):
            e.append(f"evidence {key}: quote does not equal text[start:end]")
    sup, beh = it["support_in_allowed_corpus"], it["expected_memory_behavior"]
    req, mis, ev = it["required_answer_elements"], it["missing_elements"], it["evidence"]
    if sup not in SUPPORT:
        e.append(f"support_in_allowed_corpus must be one of {SUPPORT}")
    elif sup == "full" and (not req or not ev or mis):
        e.append("full needs required elements and evidence, and no missing elements")
    elif sup == "partial" and (not req or not ev or not mis):
        e.append("partial needs required elements, evidence and the missing elements")
    elif sup == "none" and ev:
        e.append("none cannot carry evidence")
    if beh is not None and beh not in BEHAVIOR:
        e.append(f"expected_memory_behavior must be one of {BEHAVIOR}")
    if sup == "full" and beh == "unknown":
        e.append("full support in the allowed corpus expects answer_from_source")
    if sup in ("none", "partial") and beh == "answer_from_source":
        e.append(f"{sup} support cannot expect a full answer from source")
    if it["domain_specificity"] is not None and it["domain_specificity"] not in SPECIFICITY:
        e.append(f"domain_specificity must be one of {SPECIFICITY}")
    if it["proposed_label"] is not None and it["proposed_label"] not in LABELS:
        e.append(f"proposed_label must be one of {LABELS}")
    if it["adoption"] not in ADOPTION:
        e.append(f"adoption must be one of {ADOPTION}")
    elif it["adoption"] == "adopted":
        if sup == "unresolved" or beh is None:
            e.append("an unresolved item cannot be adopted")
        if not all(it[k] for k in ("reviewer", "review_method", "reviewed_at")) or not it["reason"].strip():
            e.append("adoption needs reviewer, review_method, reviewed_at and a reason")
    if any(scan_secrets(t) for t in _texts(it)):
        e.append("secret-like text in annotation fields")
    return e


def rescore(result: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Score the saved observations of a result against the adopted annotations. Retrospective and
    development-only: the formal verdict of the result is unchanged and this is never acceptance."""
    if sidecar["dataset_sha256"] != result["provenance"]["holdout_sha256"]:
        raise ValueError("the sidecar annotates a different question file than this result")
    recs = {r["id"]: r for r in result["records"]}
    rows = []
    for it in sidecar["items"]:
        if it["adoption"] != "adopted":
            continue
        r = recs[it["item_id"]]
        cited = {c["key"] for c in r["cited"]}
        if it["expected_memory_behavior"] == "answer_from_source":
            ok = r["status"] == "grounded" and bool(cited & {s["key"] for s in it["evidence"]})
        else:
            ok = r["status"] == "unknown"
        rows.append({"item_id": it["item_id"], "old_passed": r["passed"], "revised_passed": ok})
    return {"retrospective": True, "official": False, "source_result_sha256": result["result_sha256"],
            "adopted": len(rows), "old_passed": sum(x["old_passed"] for x in rows),
            "revised_passed": sum(x["revised_passed"] for x in rows),
            "changed": [x["item_id"] for x in rows if x["old_passed"] != x["revised_passed"]]}


def _require_var(p: Path) -> None:
    try:
        p.resolve().relative_to((Path.cwd() / "var").resolve())
    except ValueError:
        raise ValueError("annotation sidecars quote personal notes: keep them under ./var") from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jarvis.memory.holdout_annotations")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template", help="write an empty sidecar for a question file")
    c = sub.add_parser("check", help="validate a sidecar against its question file and corpus")
    r = sub.add_parser("rescore", help="retrospective development score of a saved result")
    for p in (t, c):
        p.add_argument("--holdout", type=Path, required=True)
        p.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    c.add_argument("sidecar", type=Path)
    r.add_argument("--result", type=Path, required=True)
    r.add_argument("sidecar", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "template":
        _require_var(args.out)
        if args.out.exists():
            print(f"{args.out} exists; refusing to overwrite annotations", file=sys.stderr)
            return 1
        side = template(args.holdout.read_bytes(), args.corpus.read_bytes())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(side, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{len(side['items'])} items -> {args.out}")
        return 0
    side = json.loads(args.sidecar.read_text(encoding="utf-8"))
    if args.cmd == "check":
        errors = validate(side, args.holdout.read_bytes(), args.corpus.read_bytes())
        for err in errors:
            print(err, file=sys.stderr)
        print("ok" if not errors else f"{len(errors)} problems")
        return 1 if errors else 0
    res = json.loads(args.result.read_text(encoding="utf-8"))
    print(json.dumps(rescore(res, side), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
