"""PipeWire monitor audio capture and lightweight energy/hangover VAD."""

from __future__ import annotations

from collections import deque
import queue
import subprocess
import threading
import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # s16le mono

PRE_ROLL_FRAMES = 8  # 240ms pre-roll
SILENCE_HANGOVER_FRAMES = 28  # 840ms trailing silence for normal clauses
LONG_UTTERANCE_FRAMES = 135  # ~4.0s threshold before tightening hangover
LONG_HANGOVER_FRAMES = 12  # 360ms breath split once utterance > 4.0s
PARTIAL_INTERVAL_FRAMES = 12  # ~360ms partial preview cadence for live dictation
MAX_SEGMENT_FRAMES = 220  # ~6.6s hard cap per utterance


def resolve_monitor_source(source: str) -> str:
    """Resolve 'auto' to the current default PipeWire sink's monitor source."""
    if source and source != "auto":
        return source
    try:
        sink = subprocess.check_output(
            ["pactl", "get-default-sink"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if sink:
            return f"{sink}.monitor"
    except Exception:
        pass
    return "@DEFAULT_MONITOR@"


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class AudioCapture:
    """Streams 16 kHz mono float32 speech segments from PipeWire via `parec`."""

    def __init__(
        self,
        source: str = "auto",
        rms_threshold: float = 0.008,
        on_segment=None,
    ) -> None:
        self.source = source
        self.rms_threshold = rms_threshold
        self.on_segment = on_segment
        self.paused = threading.Event()
        self._stop = threading.Event()
        self._restart_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._current_source: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._sub_proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._sub_thread: threading.Thread | None = None
        self.queue: queue.Queue[tuple[np.ndarray, bool]] = queue.Queue(maxsize=8)

    def _spawn_parec(self, device: str) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                "parec",
                "--format=s16le",
                f"--rate={SAMPLE_RATE}",
                "--channels=1",
                f"--device={device}",
                "--latency-msec=60",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def start(self) -> str:
        resolved = resolve_monitor_source(self.source)
        self._stop.clear()
        self._restart_event.clear()
        with self._proc_lock:
            self._current_source = resolved
            self._proc = self._spawn_parec(resolved)
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        if self.source == "auto":
            self._sub_thread = threading.Thread(target=self._watch_default_sink, daemon=True)
            self._sub_thread.start()
        return resolved

    def stop(self) -> None:
        self._stop.set()
        self._restart_event.clear()
        with self._proc_lock:
            sub_proc = self._sub_proc
            proc = self._proc
            self._sub_proc = None
            self._proc = None
        _terminate_proc(sub_proc)
        _terminate_proc(proc)
        for thread in (self._sub_thread, self._thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._sub_thread = None
        self._thread = None

    def _watch_default_sink(self) -> None:
        try:
            proc = subprocess.Popen(
                ["pactl", "subscribe"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception:
            return
        with self._proc_lock:
            if self._stop.is_set():
                _terminate_proc(proc)
                return
            self._sub_proc = proc

        assert proc.stdout is not None
        for line in proc.stdout:
            if self._stop.is_set():
                break
            if "on server" not in line:
                continue
            new_source = resolve_monitor_source("auto")
            old_proc: subprocess.Popen[bytes] | None = None
            with self._proc_lock:
                if self._stop.is_set() or new_source == self._current_source:
                    continue
                self._current_source = new_source
                self._restart_event.set()
                old_proc = self._proc
                self._proc = self._spawn_parec(new_source)
            _terminate_proc(old_proc)

    def _emit(self, frames: list[np.ndarray], is_final: bool) -> None:
        if not frames:
            return
        audio = np.concatenate(frames)
        # Drop segments shorter than 0.35s to avoid Whisper noise hallucinations.
        if len(audio) < int(SAMPLE_RATE * 0.35):
            return
        item = (audio, is_final)
        if self.on_segment is not None:
            self.on_segment(audio, is_final)
            return
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            if not is_final:
                return
            # Make room for a finalized utterance by dropping the oldest queued item.
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                pass

    def _read_loop(self) -> None:
        with self._proc_lock:
            stdout = self._proc.stdout if self._proc is not None else None

        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        active: list[np.ndarray] = []
        in_speech = False
        silence_count = 0
        since_partial = 0

        while not self._stop.is_set():
            if stdout is None:
                break
            raw = stdout.read(FRAME_BYTES)
            if not raw or len(raw) < FRAME_BYTES:
                if self._stop.is_set():
                    break
                if self._restart_event.is_set():
                    self._restart_event.clear()
                    if in_speech:
                        self._emit(active, is_final=True)
                    active.clear()
                    pre_roll.clear()
                    in_speech = False
                    silence_count = 0
                    since_partial = 0
                    with self._proc_lock:
                        stdout = self._proc.stdout if self._proc is not None else None
                    continue
                break

            if self.paused.is_set():
                pre_roll.clear()
                active.clear()
                in_speech = False
                silence_count = 0
                since_partial = 0
                continue

            frame = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(frame * frame)))

            if rms >= self.rms_threshold:
                if not in_speech:
                    in_speech = True
                    active = list(pre_roll)
                    since_partial = 0
                active.append(frame)
                silence_count = 0
                since_partial += 1
            elif in_speech:
                active.append(frame)
                silence_count += 1
                since_partial += 1
                hangover = (
                    LONG_HANGOVER_FRAMES
                    if len(active) >= LONG_UTTERANCE_FRAMES
                    else SILENCE_HANGOVER_FRAMES
                )
                if silence_count >= hangover:
                    self._emit(active, is_final=True)
                    active.clear()
                    pre_roll.clear()
                    in_speech = False
                    silence_count = 0
                    since_partial = 0
                    continue
            else:
                pre_roll.append(frame)

            if in_speech and len(active) >= MAX_SEGMENT_FRAMES:
                self._emit(active, is_final=True)
                active.clear()
                pre_roll.clear()
                in_speech = False
                silence_count = 0
                since_partial = 0
            elif in_speech and (
                (silence_count == 0 and since_partial >= PARTIAL_INTERVAL_FRAMES)
                or silence_count == 6
            ):
                self._emit(active, is_final=False)
                since_partial = 0
