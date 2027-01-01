"""I/O, caching, hashing and manifest utilities."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import CACHE_DIR, MANIFEST_DIR

USER_AGENT = "EvoChaperone/1.0 (academic research; contact: local)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_json(url: str, *, cache_key: str | None = None, timeout: int = 90,
             retries: int = 4, headers: dict | None = None) -> Any:
    """GET JSON with on-disk caching and exponential backoff."""
    cache_path = None
    if cache_key:
        cache_path = CACHE_DIR / "http" / f"{cache_key}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout, headers=headers)
            if r.status_code == 200:
                data = r.json()
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(data), encoding="utf-8")
                return data
            if r.status_code in (400, 404):
                raise RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:200]}")
            last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
        except Exception as exc:  # network errors, JSON errors
            last_err = exc
        time.sleep(1.5 ** attempt)
    raise RuntimeError(f"GET failed after {retries} attempts: {url} :: {last_err}")


def get_text(url: str, *, cache_path: str | Path | None = None, timeout: int = 90,
             retries: int = 4) -> str:
    if cache_path and Path(cache_path).exists():
        return Path(cache_path).read_text(encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                if cache_path:
                    p = Path(cache_path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(r.text, encoding="utf-8")
                return r.text
            last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
        except Exception as exc:
            last_err = exc
        time.sleep(1.5 ** attempt)
    raise RuntimeError(f"GET failed after {retries} attempts: {url} :: {last_err}")


def download(url: str, dest: str | Path, *, timeout: int = 300,
             retries: int = 3) -> Path:
    """Streamed download with resume-free atomic write."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with SESSION.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(2.0 ** attempt)
    raise RuntimeError(f"download failed: {url} :: {last_err}")


def write_manifest(name: str, payload: dict) -> Path:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    p = MANIFEST_DIR / f"{name}.json"
    payload = {"generated_utc": utc_now(), **payload}
    p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return p


def append_status(line: str) -> None:
    p = MANIFEST_DIR.parent.parent / "PROJECT_STATUS.md"
    stamp = utc_now()
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(f"- [{stamp}] {line}\n")
