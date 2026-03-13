#!/usr/bin/env python3
"""Simple crawler that downloads HTML pages from a prepared list."""

import os
import sys
import time
from typing import List

import requests


DEFAULT_LIMIT = 100
OUTPUT_DIR = "data"
INDEX_FILE = "index.txt"
URLS_FILE = "urls.txt"


def load_urls(path: str) -> List[str]:
    urls: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            urls.append(stripped)
    return urls


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def fetch(url: str, timeout: int = 20) -> str:
    headers = {
        "User-Agent": "ru-wiki-crawler/1.0 (edu project)"
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.text


def main() -> int:
    if not os.path.exists(URLS_FILE):
        print(f"Missing {URLS_FILE}.", file=sys.stderr)
        return 1

    limit = DEFAULT_LIMIT
    if len(sys.argv) > 1:
        try:
            limit = int(sys.argv[1])
        except ValueError:
            print("Limit must be an integer.", file=sys.stderr)
            return 1

    urls = load_urls(URLS_FILE)
    if not urls:
        print("URL list is empty.", file=sys.stderr)
        return 1

    urls = urls[:limit]
    ensure_output_dir(OUTPUT_DIR)

    index_lines: List[str] = []
    failures: List[str] = []

    for idx, url in enumerate(urls, start=1):
        filename = f"{idx:04d}.html"
        target_path = os.path.join(OUTPUT_DIR, filename)
        try:
            html = fetch(url)
            with open(target_path, "w", encoding="utf-8") as handle:
                handle.write(html)
            index_lines.append(f"{filename}\t{url}")
            print(f"Downloaded {url} -> {target_path}")
        except Exception as exc:  # noqa: BLE001 - simple educational script
            failures.append(f"{url}\t{exc}")
            print(f"Failed {url}: {exc}", file=sys.stderr)
        # Small delay to reduce load on the source site.
        time.sleep(0.5)

    with open(INDEX_FILE, "w", encoding="utf-8") as handle:
        handle.write("\n".join(index_lines))
        handle.write("\n")

    if failures:
        with open("failures.txt", "w", encoding="utf-8") as handle:
            handle.write("\n".join(failures))
            handle.write("\n")
        print("Some downloads failed. See failures.txt", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
