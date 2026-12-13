"""Standalone smoke test for Cloudflare Workers AI (and Pollinations fallback) image generation.

Reads CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN from the environment
(skips cleanly with exit code 0 if missing, unless --pollinations is passed).
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-test Cloudflare Workers AI / Pollinations image generation."
    )
    parser.add_argument(
        "--output",
        default="smoke_test_image.png",
        help="Destination PNG file path (default: smoke_test_image.png)",
    )
    parser.add_argument(
        "--prompt",
        default="Bengali village during Durga Puja evening, glowing pandal lights, dhak drummers",
        help="Scene description in English",
    )
    parser.add_argument(
        "--aspect",
        default="9:16",
        choices=("9:16", "16:9", "1:1"),
        help="Target video aspect ratio (default: 9:16)",
    )
    parser.add_argument(
        "--pollinations",
        action="store_true",
        help="Test zero-key Pollinations fallback instead of Cloudflare Workers AI",
    )
    args = parser.parse_args(argv)

    from app.models.schema import VideoAspect
    from app.providers.material import free_image

    aspect = VideoAspect(args.aspect)
    out_file = Path(args.output).resolve()

    if args.pollinations:
        print(f"Calling Pollinations (no key) with aspect={aspect.value}...")
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                items = free_image.generate_images_pollinations(
                    search_term=args.prompt,
                    minimum_duration=3,
                    video_aspect=aspect,
                    save_dir=tmpdir,
                )
                if not items:
                    print("FAIL: Pollinations returned no image.", file=sys.stderr)
                    return 1
                out_file.write_bytes(Path(items[0].url).read_bytes())
                dims = items[0].source_info.get("rendition", {})
                print(f"PASS: Saved {out_file} ({dims.get('width')}x{dims.get('height')})")
                return 0
        except free_image.FreeImageError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1

    account_id = str(os.environ.get("CLOUDFLARE_ACCOUNT_ID", "") or "").strip()
    api_token = str(os.environ.get("CLOUDFLARE_API_TOKEN", "") or "").strip()
    if not account_id or not api_token:
        print("SKIP: CLOUDFLARE_ACCOUNT_ID and/or CLOUDFLARE_API_TOKEN are not set.")
        print("Set both env vars and re-run: python scripts/smoke_test_image.py")
        print("Or pass --pollinations to test the zero-key Pollinations fallback.")
        return 0

    print(f"Calling Cloudflare Workers AI ({free_image.CLOUDFLARE_DEFAULT_IMAGE_MODEL})...")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            items = free_image.generate_images_cloudflare(
                search_term=args.prompt,
                minimum_duration=3,
                video_aspect=aspect,
                save_dir=tmpdir,
            )
            if not items:
                print("FAIL: Cloudflare returned no image.", file=sys.stderr)
                return 1
            out_file.write_bytes(Path(items[0].url).read_bytes())
            dims = items[0].source_info.get("rendition", {})
            print(f"PASS: Saved {out_file} ({dims.get('width')}x{dims.get('height')})")
            return 0
    except free_image.FreeImageError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
