"""Workspace config and thread-safe JSONL session transcript storage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import threading
import uuid

CONFIG_PATH = Path.home() / ".config" / "live-captions" / "config.json"


def _sanitize_stem(name: str) -> str:
    cleaned = name.strip().replace("/", "_").replace("\\", "_")
    if cleaned.endswith(".jsonl"):
        cleaned = cleaned[:-6].strip()
    if cleaned in ("", ".", ".."):
        return ""
    return cleaned


def load_workspace() -> Path | None:
    """Return configured workspace directory if present and valid, else None."""
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        raw = data.get("workspace")
        if isinstance(raw, str) and raw.strip():
            path = Path(raw).expanduser()
            if path.is_dir():
                return path
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None


def save_workspace(path: Path | None) -> None:
    """Persist workspace directory to user config without auto-creating folders."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"workspace": str(path) if path is not None else None}
    CONFIG_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass(slots=True)
class TranscriptEntry:
    id: str
    ts: str
    language: str
    original: str
    translation: str
    refined: bool = False

    @classmethod
    def new(
        cls,
        language: str,
        original: str,
        translation: str = "",
        refined: bool = False,
    ) -> TranscriptEntry:
        return cls(
            id=uuid.uuid4().hex[:10],
            ts=datetime.now().isoformat(timespec="seconds"),
            language=language,
            original=original,
            translation=translation,
            refined=refined,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "ts": self.ts,
            "language": self.language,
            "original": self.original,
            "translation": self.translation,
            "refined": self.refined,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TranscriptEntry:
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            ts=str(data.get("ts") or ""),
            language=str(data.get("language") or "en"),
            original=str(data.get("original") or ""),
            translation=str(data.get("translation") or ""),
            refined=bool(data.get("refined", False)),
        )


@dataclass(slots=True)
class SessionSummary:
    path: Path
    title: str
    line_count: int
    mtime: float


def list_sessions(workspace: Path) -> list[SessionSummary]:
    """Scan workspace for *.jsonl sessions ordered newest mtime first."""
    if not workspace.is_dir():
        return []
    summaries: list[SessionSummary] = []
    for path in workspace.glob("*.jsonl"):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
            with path.open("r", encoding="utf-8") as fh:
                line_count = sum(1 for line in fh if line.strip())
            summaries.append(
                SessionSummary(
                    path=path,
                    title=path.stem,
                    line_count=line_count,
                    mtime=stat.st_mtime,
                )
            )
        except OSError:
            continue
    summaries.sort(key=lambda s: s.mtime, reverse=True)
    return summaries


class SessionStore:
    """Thread-safe JSONL store for a single recorded transcript session."""

    def __init__(self, path: Path, entries: list[TranscriptEntry] | None = None) -> None:
        self.path = path
        self.entries: list[TranscriptEntry] = entries if entries is not None else []
        self._lock = threading.Lock()

    @property
    def title(self) -> str:
        return self.path.stem

    @classmethod
    def create(cls, workspace: Path, name: str | None = None) -> SessionStore:
        stem = _sanitize_stem(name) if name else datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if not stem:
            stem = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        candidate = workspace / f"{stem}.jsonl"
        suffix = 2
        while candidate.exists():
            candidate = workspace / f"{stem}_{suffix}.jsonl"
            suffix += 1
        candidate.touch()
        return cls(candidate, [])

    @classmethod
    def load(cls, path: Path) -> SessionStore:
        entries: list[TranscriptEntry] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("original"):
                    entries.append(TranscriptEntry.from_dict(data))
        return cls(path, entries)

    def _rewrite_locked(self) -> None:
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                for entry in self.entries:
                    tmp.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def append(self, entry: TranscriptEntry) -> None:
        with self._lock:
            self.entries.append(entry)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
                fh.flush()

    def update(
        self,
        entry_id: str,
        language: str,
        original: str,
        translation: str,
        refined: bool = True,
    ) -> bool:
        with self._lock:
            for entry in self.entries:
                if entry.id == entry_id:
                    entry.language = language
                    entry.original = original
                    entry.translation = translation
                    entry.refined = refined
                    self._rewrite_locked()
                    return True
            return False

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            for idx, entry in enumerate(self.entries):
                if entry.id == entry_id:
                    del self.entries[idx]
                    self._rewrite_locked()
                    return True
            return False

    def rename(self, new_stem: str) -> Path:
        stem = _sanitize_stem(new_stem)
        if not stem:
            raise ValueError("Session name cannot be empty.")
        with self._lock:
            target = self.path.with_name(f"{stem}.jsonl")
            if target == self.path:
                return self.path
            if target.exists():
                raise FileExistsError(f"Session '{stem}' already exists.")
            self.path.rename(target)
            self.path = target
            return target

    def delete_file(self) -> None:
        with self._lock:
            self.path.unlink(missing_ok=True)
