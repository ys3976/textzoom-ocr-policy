"""Restore TextZoom shards and both OCR readers' assets; verify SHA-256."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(root, entry, verify_only):
    path = root / entry["path"]
    size = entry["bytes"]
    expected = entry["sha256"]
    if path.is_file():
        if path.stat().st_size != size or sha256(path) != expected:
            raise ValueError(f"Existing file differs from the published manifest: {path}")
        print(f"Verified {entry['path']}")
        return
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(entry["url"], headers={"User-Agent": "TextZoom experiment setup"})
    with NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if partial.stat().st_size != size or sha256(partial) != expected:
            raise ValueError(f"Unexpected download for {path}; use the author's link in assets.json.")
        os.replace(partial, path)
        print(f"Restored {entry['path']}")
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--group", choices=("all", "train", "test", "ocr", "parseq", "medium", "demo"),
                        default="all", help="demo fetches only the PARSeq weights and medium test shard.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    assets = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf-8"))
    for entry in assets:
        medium = entry["path"] == "data/textzoom/test/medium/data.mdb"
        if (args.group in ("all", entry["group"]) or (args.group == "medium" and medium)
                or (args.group == "demo" and (entry["group"] == "parseq" or medium))):
            restore(args.root, entry, args.verify_only)


if __name__ == "__main__":
    main()
