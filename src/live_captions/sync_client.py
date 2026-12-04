"""Lightweight stdlib HTTPS sync client pushing live transcripts to ops-mcp on b760h."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import quote, urlencode
import urllib.request

from .sessions import load_workspace

CONFIG_DIR = Path.home() / ".config" / "live-captions"
SYNC_CONFIG_PATH = CONFIG_DIR / "sync.json"
DEFAULT_TRANSCRIPTS_DIR = Path.home() / "Documents" / "Transcripts"

POLL_INTERVAL = 1.5
HEARTBEAT_INTERVAL = 15.0
RETRY_BACKOFF = 15.0
USER_AGENT = "live-captions-sync/1.0"


def _load_sync_config() -> tuple[str, str] | None:
    if not SYNC_CONFIG_PATH.is_file():
        return None
    try:
        data = json.loads(SYNC_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    url = str(data.get("url") or "").strip().rstrip("/")
    token = str(data.get("token") or "").strip()
    if not (url and token):
        return None
    return url, token


class CaptionsSyncClient:
    """Background daemon thread syncing local JSONL transcripts and live heartbeats to b760h."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._url: str = ""
        self._token: str = ""
        self._online: bool = False
        self._configured: bool = False
        self._reconciled: bool = False
        self._known_local: dict[str, tuple[float, int]] = {}
        self._active_session: str | None = None
        self._last_heartbeat: float = 0.0
        self._next_retry: float = 0.0

    def status_label(self) -> str | None:
        if not self._enabled or not self._configured:
            return None
        return "Sync · Live" if self._online else "Sync · Offline"

    def _workspace(self) -> Path:
        return load_workspace() or DEFAULT_TRANSCRIPTS_DIR

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 8.0,
    ) -> Any:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "User-Agent": USER_AGENT,
        }
        if content_type:
            headers["Content-Type"] = content_type
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(
            f"{self._url}{path}",
            data=body,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw.strip() else {}

    def _push_file(self, path: Path, *, active: bool, timeout: float = 12.0) -> None:
        raw = path.read_bytes()
        st = path.stat()
        gz = gzip.compress(raw, compresslevel=6)
        qs = urlencode({"active": "1" if active else "0", "mtime": f"{st.st_mtime:.3f}"})
        self._request(
            "PUT",
            f"/ingest/session/{quote(path.stem, safe='')}?{qs}",
            body=gz,
            content_type="application/x-ndjson",
            extra_headers={"Content-Encoding": "gzip"},
            timeout=timeout,
        )
        self._known_local[path.stem] = (st.st_mtime, st.st_size)

    def _send_heartbeat(self, live: bool, timeout: float = 6.0) -> None:
        payload = json.dumps(
            {"live": live, "active_session": self._active_session if live else None}
        ).encode("utf-8")
        self._request(
            "POST",
            "/ingest/heartbeat",
            body=payload,
            content_type="application/json",
            timeout=timeout,
        )
        self._last_heartbeat = time.monotonic()

    def _reconcile(self) -> None:
        state = self._request("GET", "/ingest/state", timeout=8.0)
        remote: dict[str, dict[str, Any]] = state.get("sessions", {})
        ws = self._workspace()
        if ws.is_dir():
            for path in sorted(ws.glob("*.jsonl")):
                if not path.is_file():
                    continue
                raw = path.read_bytes()
                st = path.stat()
                sha = hashlib.sha256(raw).hexdigest()
                rem = remote.get(path.stem)
                if not rem or rem.get("sha256") != sha:
                    self._push_file(path, active=False)
                else:
                    self._known_local[path.stem] = (st.st_mtime, st.st_size)
        self._send_heartbeat(live=True)
        self._reconciled = True
        self._online = True

    def _sync_tick(self) -> None:
        now = time.monotonic()
        if not self._reconciled:
            if now < self._next_retry:
                return
            self._reconcile()
            return

        ws = self._workspace()
        current: dict[str, tuple[Path, float, int]] = {}
        if ws.is_dir():
            for path in ws.glob("*.jsonl"):
                if not path.is_file():
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                current[path.stem] = (path, st.st_mtime, st.st_size)

        # Push newly created or modified sessions
        for stem, (path, mtime, size) in current.items():
            prev = self._known_local.get(stem)
            if prev != (mtime, size):
                self._active_session = stem
                self._push_file(path, active=True)
                self._last_heartbeat = time.monotonic()

        # Propagate explicit deletions/renames observed within this run
        if current or len(self._known_local) <= 1:
            removed = [s for s in list(self._known_local) if s not in current]
            for stem in removed:
                self._request("DELETE", f"/ingest/session/{quote(stem, safe='')}", timeout=6.0)
                self._known_local.pop(stem, None)
                if self._active_session == stem:
                    self._active_session = None

        if time.monotonic() - self._last_heartbeat >= HEARTBEAT_INTERVAL:
            self._send_heartbeat(live=True)

        self._online = True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sync_tick()
            except Exception:
                self._online = False
                self._reconciled = False
                self._next_retry = time.monotonic() + RETRY_BACKOFF
            self._stop.wait(POLL_INTERVAL)

    def __enter__(self) -> CaptionsSyncClient:
        if not self._enabled:
            return self
        cfg = _load_sync_config()
        if cfg is None:
            return self
        self._url, self._token = cfg
        self._configured = True
        self._thread = threading.Thread(target=self._run, name="captions-sync", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._configured:
            try:
                # Final flush of active session + clean offline heartbeat
                ws = self._workspace()
                if self._active_session and ws.is_dir():
                    p = ws / f"{self._active_session}.jsonl"
                    if p.is_file():
                        st = p.stat()
                        if self._known_local.get(self._active_session) != (st.st_mtime, st.st_size):
                            self._push_file(p, active=False, timeout=3.0)
                self._send_heartbeat(live=False, timeout=3.0)
            except Exception:
                pass
