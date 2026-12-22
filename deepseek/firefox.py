"""Read the DeepSeek login out of a Firefox profile (deepseek.com data only).

Firefox keeps cookies in <profile>/cookies.sqlite and localStorage (where the
login token lives) in <profile>/storage/default/<origin>/ls/data.sqlite.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cramjam

LS_DB = Path("storage/default/https+++chat.deepseek.com/ls/data.sqlite")


@contextmanager
def _snapshot(db: Path):
    """Open a private copy, so a running Firefox's locks don't matter."""
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in ("", "-wal"):  # recent writes may still be in the -wal
            src = Path(f"{db}{suffix}")
            if src.exists():
                shutil.copy(src, Path(tmp) / src.name)
        con = sqlite3.connect(Path(tmp) / db.name)
        try:
            yield con
        finally:
            con.close()


def _profile_dir(path) -> Path:
    p = Path(path).expanduser()
    if p.name == "cookies.sqlite":
        p = p.parent
    if not (p / "cookies.sqlite").is_file():
        raise RuntimeError(f"No cookies.sqlite in {p}. In Firefox, open "
                           "about:profiles and use the profile's Root Directory.")
    return p


def _cookies(profile: Path) -> list:
    """Cookies for deepseek.com, in Playwright's add_cookies() shape."""
    with _snapshot(profile / "cookies.sqlite") as con:
        rows = con.execute(
            "SELECT name, value, host, path, expiry, isSecure, isHttpOnly, sameSite "
            "FROM moz_cookies WHERE originAttributes = '' AND "
            "(host = 'deepseek.com' OR host LIKE '%.deepseek.com')"
        ).fetchall()
    cookies = []
    for name, value, host, path, expiry, secure, http_only, same_site in rows:
        cookie = {"name": name, "value": value, "domain": host, "path": path,
                  # newer Firefox versions store milliseconds
                  "expires": expiry // 1000 if expiry > 10**11 else expiry,
                  "secure": bool(secure), "httpOnly": bool(http_only)}
        if same_site in (1, 2):
            cookie["sameSite"] = "Lax" if same_site == 1 else "Strict"
        cookies.append(cookie)
    return cookies


def _token(profile: Path) -> str:
    """The raw localStorage.userToken string."""
    missing = RuntimeError("No DeepSeek login in this Firefox profile. Sign in "
                           "at chat.deepseek.com in Firefox first.")
    db = profile / LS_DB
    if not db.is_file():
        raise missing
    with _snapshot(db) as con:
        row = con.execute("SELECT value, compression_type, conversion_type "
                          "FROM data WHERE key = 'userToken'").fetchone()
    if not row:
        raise missing
    value, compression, conversion = row
    if isinstance(value, str):
        value = value.encode()
    if compression == 1:
        value = bytes(cramjam.snappy.decompress_raw(value))
    text = value.decode("utf-8" if conversion == 1 else "utf-16-le")
    if not json.loads(text).get("value"):
        raise missing
    return text


def read_login(path) -> tuple[list, str]:
    profile = _profile_dir(path)
    return _cookies(profile), _token(profile)
