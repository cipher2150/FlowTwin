"""Zero-retention sessions: a random ID cookie keys an in-memory TTL cache and a per-session temp folder.

Nothing is persisted: when a session expires (or is replaced by a new upload) its parsed data leaves
the cache and the background sweep deletes its temp folder.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from cachetools import TTLCache
from fastapi import Request, Response

from app.config import settings

log = logging.getLogger(__name__)
COOKIE = "flowtwin_sid"


@dataclass
class Session:
    sid: str
    folder: Path
    name: str = ""
    sample: str | None = None  # key in config.SAMPLES when a demo dataset is loaded
    raw: pd.DataFrame | None = None  # uploaded file before column mapping
    df: pd.DataFrame | None = None  # cleaned event log
    quality: dict = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)  # memoised heavy computations

    def memo(self, key: str, compute: Callable[[], Any]) -> Any:
        """Compute once per session, so switching tabs is instant."""
        if key not in self.results:
            self.results[key] = compute()
        return self.results[key]


_sessions: TTLCache = TTLCache(maxsize=settings.max_sessions, ttl=settings.session_ttl_seconds)
_lock = threading.Lock()  # TTLCache is not thread-safe; sync routes run in a thread pool


def get_session(request: Request) -> Session | None:
    sid = request.cookies.get(COOKIE)
    if not sid:
        return None
    with _lock:
        return _sessions.get(sid)


def new_session(request: Request) -> Session:
    """Start a fresh session, discarding the caller's previous one (and its files) right away."""
    old = request.cookies.get(COOKIE)
    sid = secrets.token_urlsafe(18)
    with _lock:
        if old and (previous := _sessions.pop(old, None)):
            shutil.rmtree(previous.folder, ignore_errors=True)
        folder = settings.temp_root / sid
        folder.mkdir(parents=True, exist_ok=True)
        session = _sessions[sid] = Session(sid, folder)
    return session


def set_cookie(response: Response, session: Session) -> Response:
    response.set_cookie(COOKIE, session.sid, max_age=settings.session_ttl_seconds, httponly=True,
                        secure=settings.cookie_secure, samesite="none" if settings.cookie_secure else "lax")
    return response


def sweep() -> int:
    """Expire old sessions and delete every temp folder that no live session owns."""
    removed = 0
    with _lock:  # held throughout so a folder can't be created between the check and the delete
        _sessions.expire()
        if settings.temp_root.exists():
            for folder in settings.temp_root.iterdir():
                if folder.name not in _sessions:
                    shutil.rmtree(folder, ignore_errors=True)
                    removed += 1
    return removed


async def cleanup_loop() -> None:
    """Background task started with the app."""
    while True:
        try:
            if removed := await asyncio.to_thread(sweep):
                log.info("Deleted %d expired session folder(s)", removed)
        except Exception:  # never let the cleanup task die
            log.exception("Session cleanup failed")
        await asyncio.sleep(settings.cleanup_interval_seconds)
