from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional


def sha256_bytes(parts: Iterable[bytes]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def try_git_sha(repo_root: str | Path) -> Optional[str]:
    p = Path(repo_root)
    head = p / ".git" / "HEAD"
    if not head.exists():
        return None
    txt = head.read_text(encoding="utf-8").strip()
    if txt.startswith("ref:"):
        ref = txt.split(" ", 1)[1].strip()
        ref_path = p / ".git" / ref
        if ref_path.exists():
            return ref_path.read_text(encoding="utf-8").strip()
        return None
    return txt or None


