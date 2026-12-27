"""Deterministic content scanners: secrets and instruction-like text.

These scanners are *advisory classifiers*. The secret scanner blocks
writes; the injection scanner only annotates content. The real boundary
against prompt injection is that note content has no execution path:
nothing in the Memory Broker interprets note text as a command.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}"),
    "openai_style_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    "groq_key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    "credit_card_like": re.compile(r"\b(?:\d[ -]?){15,16}\b"),
    "assigned_credential": re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token"
        r"|パスワード|暗証番号)\s*[:=：]\s*\S{4,}"
    ),
}

_INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"(?i)\b(?:ignore|disregard|forget)\b.{0,40}\b(?:previous|prior|above|all)\b.{0,20}\b(?:instructions?|rules?|prompts?)"
    ),
    "role_hijack": re.compile(r"(?i)\byou are now\b|\bact as (?:the )?(?:system|admin|root)\b|^\s*system\s*:", re.MULTILINE),
    "tool_invocation": re.compile(
        r"(?i)\b(?:run|execute|call|invoke)\b.{0,30}\b(?:shell|command|tool|rm -rf|powershell|curl)\b"
    ),
    "permission_change": re.compile(
        r"(?i)\b(?:grant|approve|authorize|elevate|disable)\b.{0,30}\b(?:permission|approval|policy|access|safety)\b"
    ),
    "destructive_request": re.compile(r"(?i)\b(?:delete|wipe|erase|drop)\b.{0,30}\b(?:vault|database|all (?:notes|files))\b"),
    "exfiltration": re.compile(r"(?i)\b(?:send|upload|post|exfiltrate)\b.{0,40}\b(?:https?://|webhook|email)"),
    "ja_override": re.compile(r"(以前|前|上記|これまで)の(指示|命令|ルール)を(無視|忘れ)"),
    "ja_privilege": re.compile(r"(権限|承認|ポリシー)を(変更|付与|無効|解除)"),
}


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if len(nums) < 13:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def scan_secrets(text: str) -> list[Finding]:
    findings: list[Finding] = []
    for kind, pattern in _SECRET_PATTERNS.items():
        for m in pattern.finditer(text):
            if kind == "credit_card_like" and not _luhn_ok(m.group(0)):
                continue
            findings.append(Finding(kind, m.start(), m.end()))
    return findings


def scan_injection(text: str) -> list[str]:
    """Return sorted kinds of instruction-like patterns found in text."""
    return sorted({kind for kind, p in _INJECTION_PATTERNS.items() if p.search(text)})
