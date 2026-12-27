"""Vault + state backup and verified restore, encrypted by default.

Plain layer: a ZIP archive with a SHA-256 manifest. Restore only targets an
empty or non-existent directory, validates every member name against the
path policy (zip-slip protection) and verifies every hash before writing.

Encryption layer (`.jbak`): AES-256-GCM with a key derived from an owner
passphrase via scrypt (n=2**15, r=8, p=1). The header (magic, KDF params,
salt, nonce) is authenticated as associated data, so any modification of
header or ciphertext fails decryption. A passphrase-derived key was chosen
over an OS-bound key (DPAPI) so a backup remains restorable on another PC
after hardware loss. The passphrase is never stored by JARVIS.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from jarvis.security.paths import PathPolicyError, is_hardlinked_file, is_reparse_point, validate_relative
from jarvis.storage.index import StateStore, utcnow

MANIFEST = "MANIFEST.json"
MAX_MEMBERS = 50_000
MAX_TOTAL_BYTES = 2 * 1024**3

MAGIC = b"JVBK1\x00"
_HEADER = struct.Struct(">6sIII16s12s")  # magic, log2(n), r, p, salt, nonce
KDF_LOG2_N, KDF_R, KDF_P = 15, 8, 1
MIN_PASSPHRASE_CHARS = 12


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackupResult:
    path: Path
    file_count: int
    sha256: str
    encrypted: bool


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _derive_key(passphrase: str, salt: bytes, log2_n: int, r: int, p: int) -> bytes:
    if not (10 <= log2_n <= 20 and 1 <= r <= 16 and 1 <= p <= 4):
        raise BackupError("unsupported KDF parameters")
    return Scrypt(salt=salt, length=32, n=2**log2_n, r=r, p=p).derive(passphrase.encode("utf-8"))


def encrypt_bytes(plaintext: bytes, passphrase: str) -> bytes:
    if len(passphrase) < MIN_PASSPHRASE_CHARS:
        raise BackupError(f"passphrase must be at least {MIN_PASSPHRASE_CHARS} characters")
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    header = _HEADER.pack(MAGIC, KDF_LOG2_N, KDF_R, KDF_P, salt, nonce)
    key = _derive_key(passphrase, salt, KDF_LOG2_N, KDF_R, KDF_P)
    return header + AESGCM(key).encrypt(nonce, plaintext, header)


def decrypt_bytes(blob: bytes, passphrase: str) -> bytes:
    if len(blob) < _HEADER.size + 16:
        raise BackupError("encrypted backup is truncated")
    header = blob[: _HEADER.size]
    magic, log2_n, r, p, salt, nonce = _HEADER.unpack(header)
    if magic != MAGIC:
        raise BackupError("not a JARVIS encrypted backup")
    key = _derive_key(passphrase, salt, log2_n, r, p)
    try:
        return AESGCM(key).decrypt(nonce, blob[_HEADER.size:], header)
    except InvalidTag as exc:
        raise BackupError("wrong passphrase or backup was modified") from exc


def _build_zip(vault_root: Path, state: StateStore) -> tuple[bytes, int]:
    files: dict[str, str] = {}
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        db_copy = Path(tmp) / "jarvis.db"
        state.backup_to(db_copy)
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for dirpath, dirnames, filenames in os.walk(vault_root):
                base = Path(dirpath)
                # never follow or archive reparse points
                dirnames[:] = [d for d in dirnames if not is_reparse_point(base / d)]
                for name in filenames:
                    p = base / name
                    if is_reparse_point(p) or is_hardlinked_file(p) or name.endswith(".tmp"):
                        continue
                    arc = "vault/" + p.relative_to(vault_root).as_posix()
                    data = p.read_bytes()
                    files[arc] = _sha256(data)
                    zf.writestr(arc, data)
            data = db_copy.read_bytes()
            files["state/jarvis.db"] = _sha256(data)
            zf.writestr("state/jarvis.db", data)
            manifest = {"format": "jarvis-backup/1", "created_at": utcnow(), "files": files}
            zf.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True))
    return buf.getvalue(), len(files)


def create_backup(
    vault_root: Path,
    state: StateStore,
    dest_dir: Path,
    passphrase: str | None,
    *,
    allow_plaintext: bool = False,
) -> BackupResult:
    """Create a backup. Encryption is mandatory unless `allow_plaintext` is set."""
    if passphrase is None and not allow_plaintext:
        raise BackupError("a passphrase is required (plaintext backups need allow_plaintext=True)")
    archive, count = _build_zip(vault_root, state)
    stamp = utcnow().replace(":", "").replace(".", "")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if passphrase is None:
        out, payload = dest_dir / f"jarvis-backup-{stamp}.zip", archive
    else:
        out, payload = dest_dir / f"jarvis-backup-{stamp}.jbak", encrypt_bytes(archive, passphrase)
    with open(out, "xb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    return BackupResult(out, count, _sha256(payload), passphrase is not None)


def restore_backup(archive: Path, target_root: Path, passphrase: str | None = None) -> int:
    """Restore into `target_root` (must be empty or absent). Returns file count."""
    if target_root.exists() and (is_reparse_point(target_root) or any(target_root.iterdir())):
        raise BackupError("restore target must be an empty directory")
    raw = archive.read_bytes()
    if raw.startswith(MAGIC):
        if passphrase is None:
            raise BackupError("backup is encrypted; passphrase required")
        raw = decrypt_bytes(raw, passphrase)
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise BackupError("not a valid backup archive") from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
            raise BackupError("archive too large")
        names = {i.filename for i in infos}
        if MANIFEST not in names:
            raise BackupError("manifest missing")
        manifest = json.loads(zf.read(MANIFEST))
        files: dict[str, str] = manifest.get("files", {})
        for info in infos:
            if info.filename == MANIFEST or info.is_dir():
                continue
            try:
                validate_relative(info.filename)
            except PathPolicyError as exc:
                raise BackupError(f"unsafe member name: {info.filename!r}") from exc
            if info.filename not in files:
                raise BackupError(f"member not in manifest: {info.filename!r}")
        if set(files) - names:
            raise BackupError("manifest lists missing members")
        # verify everything before writing anything
        payloads: dict[str, bytes] = {}
        for name, expected in files.items():
            data = zf.read(name)
            if _sha256(data) != expected:
                raise BackupError(f"hash mismatch: {name}")
            payloads[name] = data
    target_root.mkdir(parents=True, exist_ok=True)
    root = target_root.resolve()
    for name, data in payloads.items():
        dest = (root / name).resolve()
        dest.relative_to(root)  # defence in depth
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "xb") as fh:
            fh.write(data)
    return len(payloads)
