#!/usr/bin/env python3
"""Download and unpack the pinned Stanford CoreNLP distribution."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


DEFAULT_VERSION = "4.5.10"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--tools-dir", default=".tools")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "StanLyric/0.1"})
    with urllib.request.urlopen(request) as response, temporary.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                percent = downloaded / total * 100
                print(
                    f"\rDownloaded {downloaded / 1024**2:,.1f} / "
                    f"{total / 1024**2:,.1f} MiB ({percent:5.1f}%)",
                    end="",
                    flush=True,
                )
    if total:
        print()
    temporary.replace(destination)


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        bundle.extractall(destination)


def main() -> None:
    args = parse_args()
    tools_dir = Path(args.tools_dir).resolve()
    distribution_name = f"stanford-corenlp-{args.version}"
    destination = tools_dir / distribution_name
    archive = tools_dir / f"{distribution_name}.zip"
    url = f"https://nlp.stanford.edu/software/{distribution_name}.zip"

    if args.force and destination.exists():
        shutil.rmtree(destination)
    if destination.exists() and list(destination.glob("stanford-corenlp-*.jar")):
        print(f"CoreNLP is ready: {destination}")
        return

    if not archive.exists():
        print(f"Downloading Stanford CoreNLP {args.version} from {url}")
        download(url, archive)
    else:
        print(f"Using existing archive: {archive}")

    print(f"Extracting to {tools_dir}")
    safe_extract(archive, tools_dir)
    if not destination.exists() or not list(destination.glob("stanford-corenlp-*.jar")):
        sys.exit(f"CoreNLP archive did not produce the expected directory: {destination}")
    print(f"CoreNLP is ready: {destination}")


if __name__ == "__main__":
    main()
