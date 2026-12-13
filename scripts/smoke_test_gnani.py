"""Standalone smoke test for Gnani Vachana REST TTS.

Reads GNANI_API_KEY from the environment (or skips cleanly if absent),
synthesizes a short Bengali sentence into `test_bn.wav`, and reports
its measured audio duration.
"""

import argparse
import os
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test Gnani Vachana TTS in Bengali.")
    parser.add_argument(
        "--output",
        default="test_bn.wav",
        help="Destination WAV path (default: test_bn.wav)",
    )
    parser.add_argument(
        "--voice",
        default="Shivani",
        help="Gnani voice name (default: Shivani for timbre-v3.0)",
    )
    parser.add_argument(
        "--model",
        default="timbre-v3.0",
        choices=("timbre-v3.0", "timbre-v2.5"),
        help="Gnani TTS model (default: timbre-v3.0)",
    )
    parser.add_argument(
        "--language",
        default="bn-IN",
        help="Gnani language code (default: bn-IN)",
    )
    args = parser.parse_args(argv)

    api_key = str(os.environ.get("GNANI_API_KEY", "") or "").strip()
    if not api_key:
        print("SKIP: GNANI_API_KEY is not set in the environment.")
        print("Set GNANI_API_KEY and re-run: python scripts/smoke_test_gnani.py")
        return 0

    from app.providers.tts import gnani
    from app.services import voice as voice_service

    sample_text = "নমস্কার, এটি সিনফ্লোভা বাংলা ভয়েস পরীক্ষার একটি ছোট নমুনা।"
    output_path = str(Path(args.output).resolve())

    print(f"Calling Gnani TTS (model={args.model}, voice={args.voice}, language={args.language})...")
    sub_maker = gnani.gnani_tts(
        text=sample_text,
        voice_name=args.voice,
        voice_rate=1.0,
        voice_file=output_path,
        model=args.model,
        language=args.language,
        api_key=api_key,
    )
    if not sub_maker or not os.path.isfile(output_path):
        print("FAIL: Gnani TTS did not produce an audio file.", file=sys.stderr)
        return 1

    duration = voice_service.get_audio_duration(output_path)
    print(f"PASS: Saved {output_path} (duration={duration:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
