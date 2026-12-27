"""Read-only diagnosis of a spent held-out result (M4 evaluation handoff 2026-11-20, Slice A).

Nothing here changes an official result, manifest, usage record or sealed review, and nothing here is an
official measurement. It produces review packets for a human reviewer and checks the filled packets.

- `hashes`: SHA-256 of every input, recorded before and re-checked after, so the audit provably leaves the
  original artifacts byte-for-byte unchanged.
- Pass packet (blind): for every source-passing answerable question, the question and exactly the excerpt
  that was displayed, under an opaque id. Machine labels, scores, note keys and tuning history are left out;
  the id mapping goes to a separate key file that the reviewer should not open.
- Miss packet (diagnostic, not blind): for every answerable question that failed, the question, the text
  that was displayed (re-observed in a throwaway vault and checked against the stored record), and room
  for one or more cause labels.
- `check_pass_review` / `summarize`: a filled pass packet must say who reviewed it, how, with what AI
  assistance and tuning exposure, and give per item a verdict with explicit supported and missing answer
  elements. Partial support is reported separately and never counts as a full answer.

Packets contain personal question and note text: write them only under ./var (ignored by git).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from jarvis.memory.holdout_eval import sha256_file

PASS_SCHEMA = "jarvis-holdout-audit-pass/1"
MISS_SCHEMA = "jarvis-holdout-audit-miss/1"
KEY_SCHEMA = "jarvis-holdout-audit-key/1"
VERDICTS = ("full", "partial", "none", "unresolved")
CAUSES = ("retrieval_miss", "ranking_or_gate_rejection", "excerpt_truncation", "missing_source_information",
          "ambiguous_label", "conflicting_or_temporal_evidence", "unresolved")
REVIEW_HEADER = ("reviewer", "review_method", "ai_assistance", "tuning_exposure", "reviewed_at")


def hashes(paths: list[Path]) -> dict[str, str]:
    return {p.as_posix(): sha256_file(p) for p in paths}


def opaque_id(salt: str, item_id: str) -> str:
    return "x" + hashlib.sha256(f"{salt}\0{item_id}".encode()).hexdigest()[:8]


def _header() -> dict[str, Any]:
    return {k: None for k in REVIEW_HEADER}


def pass_packet(result: dict[str, Any], salt: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Blind packet of the source-passing answerable items, and the separate id key."""
    items, key = [], {}
    for r in result["records"]:
        if r["kind"] != "answerable" or not r["passed"]:
            continue
        oid = opaque_id(salt, r["id"])
        key[oid] = r["id"]
        items.append({"id": oid, "question": r["q"], "excerpt": "\n\n".join(c["excerpt"] for c in r["cited"]),
                      "verdict": None, "supported_elements": [], "missing_elements": [], "rationale": ""})
    items.sort(key=lambda i: i["id"])  # opaque order: not the original question order
    packet = {"schema": PASS_SCHEMA, "source_result_sha256": result["result_sha256"],
              "instructions": "Judge only from the question and the excerpt (no full note, no outside "
                              "knowledge). verdict: full = every part of the question is answered; partial = "
                              "some part is answered (list what is missing); none = the excerpt only mentions "
                              "the topic or does not answer; unresolved = cannot decide.",
              "review": _header(), "items": items}
    return packet, {"schema": KEY_SCHEMA, "source_result_sha256": result["result_sha256"], "ids": key}


def miss_packet(result: dict[str, Any], displayed: dict[str, str]) -> dict[str, Any]:
    items = []
    for r in result["records"]:
        if r["kind"] == "answerable" and not r["passed"]:
            items.append({"item_id": r["id"], "question": r["q"], "status": r["status"],
                          "displayed": displayed.get(r["id"]), "related": r["related"], "expect": r["expect"],
                          "related_hit": r.get("related_hit"), "causes": [], "diagnosis": ""})
    return {"schema": MISS_SCHEMA, "source_result_sha256": result["result_sha256"],
            "causes_allowed": list(CAUSES), "review": _header(), "items": items}


def reproduces(record: dict[str, Any], status: str, cited: list[str], related: list[str]) -> bool:
    """A re-observation matches the stored machine record (so the displayed text is the one scored)."""
    return (record["status"] == status and [c["key"] for c in record["cited"]] == cited
            and list(record["related"]) == related)


def check_pass_review(packet: dict[str, Any]) -> list[str]:
    errors = [f"review.{k} is empty" for k in REVIEW_HEADER if not packet["review"].get(k)]
    for it in packet["items"]:
        v, sup, mis = it["verdict"], it["supported_elements"], it["missing_elements"]
        if v not in VERDICTS:
            errors.append(f"{it['id']}: verdict must be one of {VERDICTS}")
        elif v == "full" and (not sup or mis):
            errors.append(f"{it['id']}: full needs supported elements and no missing ones")
        elif v == "partial" and (not sup or not mis):
            errors.append(f"{it['id']}: partial needs both supported and missing elements")
        elif v in ("none", "unresolved") and not it["rationale"].strip():
            errors.append(f"{it['id']}: {v} needs a rationale")
    return errors


def summarize(packet: dict[str, Any], answerable_total: int) -> dict[str, Any]:
    """Counts per verdict. Diagnostic sufficiency = full / all answerable (machine failures count as not
    sufficient). Development-only: it never changes the formal verdict of the source result."""
    if check_pass_review(packet):
        raise ValueError("the review is incomplete; run check first")
    counts = {v: sum(1 for it in packet["items"] if it["verdict"] == v) for v in VERDICTS}
    return {"source_result_sha256": packet["source_result_sha256"], "counts": counts,
            "reviewed": len(packet["items"]), "answerable_total": answerable_total,
            "diagnostic_sufficiency": round(counts["full"] / answerable_total, 4) if answerable_total else 0.0,
            "partial_rate": round(counts["partial"] / answerable_total, 4) if answerable_total else 0.0,
            "official": False, "reviewer": packet["review"]}


def _load(p: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    return data


def _write(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def _require_var(p: Path) -> None:
    try:
        inside = p.resolve().relative_to((Path.cwd() / "var").resolve())
    except ValueError:
        inside = None
    if inside is None:
        raise ValueError("audit packets hold personal text: write them under ./var only")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jarvis.memory.holdout_audit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("passes", help="write the blind packet of passing answerable items and its key")
    pk.add_argument("--result", type=Path, required=True)
    pk.add_argument("--out", type=Path, required=True, help="a directory under ./var")
    pk.add_argument("--salt", required=True, help="any private string; keeps the opaque ids unguessable")
    ck = sub.add_parser("check", help="check a filled pass packet")
    ck.add_argument("packet", type=Path)
    sm = sub.add_parser("summarize", help="counts of a completed pass packet (development only)")
    sm.add_argument("packet", type=Path)
    sm.add_argument("--answerable-total", type=int, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "passes":
        _require_var(args.out)
        packet, key = pass_packet(_load(args.result), args.salt)
        _write(args.out / "review_passes.json", packet)
        _write(args.out / "review_passes.key.json", key)
        print(f"{len(packet['items'])} items -> {args.out / 'review_passes.json'} (key file kept separately)")
        return 0
    if args.cmd == "check":
        errors = check_pass_review(_load(args.packet))
        for e in errors:
            print(e, file=sys.stderr)
        print("ok" if not errors else f"{len(errors)} problems")
        return 1 if errors else 0
    print(json.dumps(summarize(_load(args.packet), args.answerable_total), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
