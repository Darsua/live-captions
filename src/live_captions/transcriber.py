"""Local GPU Whisper transcription and English translation via faster-whisper."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import glob
import os
from pathlib import Path
import sys
import numpy as np


def _preload_venv_cuda_libs() -> None:
    """Preload pip-installed CUDA/cuDNN shared libraries before importing CTranslate2."""
    site_pkgs = Path(sys.prefix) / "lib"
    patterns = [
        str(site_pkgs / "python*" / "site-packages" / "nvidia" / "cublas" / "lib" / "libcublas*.so*"),
        str(site_pkgs / "python*" / "site-packages" / "nvidia" / "cudnn" / "lib" / "libcudnn*.so*"),
    ]
    lib_dirs: list[str] = []
    for pattern in patterns:
        for match in sorted(glob.glob(pattern)):
            parent = os.path.dirname(match)
            if parent not in lib_dirs:
                lib_dirs.append(parent)
            if match.endswith(".so.12") or match.endswith(".so.9"):
                try:
                    ctypes.CDLL(match, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    if lib_dirs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))


@dataclass(slots=True)
class CaptionResult:
    language: str
    original: str
    translation: str
    is_final: bool


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class VramMonitor:
    """Lightweight in-process NVML GPU VRAM monitor with graceful fallback."""

    def __init__(self, device_index: int = 0) -> None:
        self._nvml = None
        self._handle = ctypes.c_void_p()
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() != 0:
                return
            if nvml.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(self._handle)) != 0:
                nvml.nvmlShutdown()
                return
            nvml.nvmlDeviceGetMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_NvmlMemory),
            ]
            self._nvml = nvml
        except Exception:
            self._nvml = None

    def used_gb(self) -> float | None:
        if self._nvml is None:
            return None
        mem = _NvmlMemory()
        try:
            if self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) != 0:
                return None
        except Exception:
            return None
        return mem.used / (1024 ** 3)

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None


class BilingualTranscriber:
    """Loads one Whisper model on GPU and emits original + English captions."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        use_vad: bool = True,
        translate_every_n_partials: int = 1,
    ) -> None:
        if device in ("cuda", "auto"):
            _preload_venv_cuda_libs()
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.use_vad = use_vad
        self.translate_every_n_partials = max(1, translate_every_n_partials)
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=2,
        )
        self._last_partial: tuple[str, str] | None = None
        self._partial_count = 0
        self._last_translation = ""

    def reset_partial(self) -> None:
        self._last_partial = None
        self._partial_count = 0
        self._last_translation = ""

    def process(
        self,
        audio: np.ndarray,
        source_language: str | None = None,
        is_final: bool = True,
    ) -> CaptionResult | None:
        lang_arg = None if not source_language or source_language == "auto" else source_language

        beam = 1 if not is_final else 2
        segments, info = self.model.transcribe(
            audio,
            task="transcribe",
            language=lang_arg,
            beam_size=beam,
            without_timestamps=True,
            vad_filter=(is_final and self.use_vad),
            vad_parameters={"min_silence_duration_ms": 250},
            condition_on_previous_text=False,
        )
        orig_parts: list[str] = []
        for seg in segments:
            if seg.no_speech_prob > 0.7:
                continue
            text = seg.text.strip()
            if text:
                orig_parts.append(text)

        original = " ".join(orig_parts).strip()
        if not original:
            return None

        detected = info.language or (lang_arg or "en")
        prob = getattr(info, "language_probability", 1.0) or 0.0
        if lang_arg is None:
            if prob < 0.50:
                return None
            if len(audio) < 16000 * 1.5 and prob < 0.80:
                return None
            if detected not in {"en", "ja", "id"} and prob < 0.85:
                return None
        if is_final:
            self._last_partial = None
            self._partial_count = 0
        else:
            key = (detected, original)
            if key == self._last_partial:
                return None
            self._last_partial = key

        if detected == "en":
            if is_final:
                self._last_translation = ""
            return CaptionResult(
                language="en",
                original=original,
                translation="",
                is_final=is_final,
            )

        if is_final:
            should_translate = True
        else:
            self._partial_count += 1
            should_translate = (
                self._partial_count == 1
                or (self._partial_count - 1) % self.translate_every_n_partials == 0
                or not self._last_translation
            )

        if should_translate:
            t_segments, _ = self.model.transcribe(
                audio,
                task="translate",
                language=detected,
                beam_size=beam,
                without_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            translation = " ".join(s.text.strip() for s in t_segments if s.text.strip()).strip()
            if is_final:
                self._last_translation = ""
            else:
                self._last_translation = translation
        else:
            translation = self._last_translation

        return CaptionResult(
            language=detected,
            original=original,
            translation=translation,
            is_final=is_final,
        )
