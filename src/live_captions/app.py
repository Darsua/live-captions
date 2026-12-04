"""CLI entrypoint for live-captions (GTK4 overlay or headless/JSON mode)."""

from __future__ import annotations

import argparse
import json
import signal
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="live-captions",
        description="Local GPU bilingual live translation and captioning overlay.",
    )
    parser.add_argument(
        "--model",
        default="dual",
        help="Whisper model mode (dual, tiny, base, small, medium, large-v3). Default: dual",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Source language code (auto, ja, id, en, ...). Default: auto",
    )
    parser.add_argument(
        "--source",
        default="auto",
        help="Pulse/PipeWire source name or 'auto' for default sink monitor.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=("cuda", "cpu", "auto"),
        help="Inference device. Default: cuda",
    )
    parser.add_argument(
        "--compute-type",
        default="int8_float16",
        help="CTranslate2 compute type. Default: int8_float16",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.008,
        help="RMS speech energy threshold (0.0-1.0). Default: 0.008",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GTK4 GUI, printing captions to stdout.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSONL records in --headless mode.",
    )
    parser.add_argument(
        "--no-sync",
        "--no-mcp",
        dest="no_sync",
        action="store_true",
        help="Disable background transcript syncing to ops-mcp while the GUI is running.",
    )
    return parser.parse_args(argv)


def run_headless(args: argparse.Namespace) -> int:
    from live_captions.audio import AudioCapture
    from live_captions.transcriber import BilingualTranscriber

    model_size = "small" if args.model == "dual" else args.model
    transcriber = BilingualTranscriber(
        model_size=model_size,
        device=args.device,
        compute_type=args.compute_type,
    )
    capture = AudioCapture(source=args.source, rms_threshold=args.threshold)
    resolved = capture.start()
    print(f"Listening on {resolved} ({args.model} · {args.device})", file=sys.stderr, flush=True)

    stop = False

    def _sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while not stop:
            try:
                audio, is_final = capture.queue.get(timeout=0.25)
            except Exception:
                continue
            res = transcriber.process(audio, source_language=args.lang, is_final=is_final)
            if res is None:
                continue
            if args.json:
                print(
                    json.dumps(
                        {
                            "language": res.language,
                            "original": res.original,
                            "translation": res.translation,
                            "is_final": res.is_final,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            else:
                tag = "[final]" if res.is_final else "[...]"
                if res.language == "en":
                    print(f"{tag} [en] {res.original}", flush=True)
                else:
                    print(f"{tag} [{res.language}] {res.original}\n        -> {res.translation}", flush=True)
    finally:
        capture.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.headless or args.json:
        return run_headless(args)
    from live_captions.sync_client import CaptionsSyncClient
    from live_captions.ui import launch_gui

    with CaptionsSyncClient(enabled=not args.no_sync) as sync_client:
        return launch_gui(
            source=args.source,
            language=args.lang,
            device=args.device,
            compute_type=args.compute_type,
            rms_threshold=args.threshold,
            mcp_status_fn=sync_client.status_label,
        )


if __name__ == "__main__":
    raise SystemExit(main())
