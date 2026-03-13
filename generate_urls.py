#!/usr/bin/env python3
"""Generate a list of Russian Wikipedia article URLs using the API."""

import sys
from typing import List

import requests


API_URL = "https://ru.wikipedia.org/w/api.php"
OUT_FILE = "urls.txt"


def fetch_random_titles(limit: int) -> List[str]:
    params = {
        "action": "query",
        "format": "json",
        "list": "random",
        "rnnamespace": 0,
        "rnlimit": limit,
    }
    headers = {
        "User-Agent": "ru-wiki-crawler/1.0 (edu project; +https://example.org)"
    }
    response = requests.get(API_URL, params=params, headers=headers, timeout=20)
    response.raise_for_status()
    data = response.json()
    return [item["title"] for item in data["query"]["random"]]


def main() -> int:
    limit = 150
    if len(sys.argv) > 1:
        try:
            limit = int(sys.argv[1])
        except ValueError:
            print("Limit must be an integer.", file=sys.stderr)
            return 1

    titles = fetch_random_titles(limit)
    urls = [
        "https://ru.wikipedia.org/wiki/" + title.replace(" ", "_")
        for title in titles
    ]

    with open(OUT_FILE, "w", encoding="utf-8") as handle:
        handle.write("# Pre-generated list of Russian Wikipedia article URLs\n")
        handle.write("\n".join(urls))
        handle.write("\n")

    print(f"Saved {len(urls)} URLs to {OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
