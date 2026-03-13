#!/usr/bin/env python3
"""Tokenize saved HTML documents and group tokens by lemmas."""

import glob
import os
import re
import inspect
from collections import namedtuple
from collections import defaultdict
from typing import Dict, Iterable, List, Set

from bs4 import BeautifulSoup

# pymorphy2 relies on deprecated inspect.getargspec; patch for Python 3.13+
if not hasattr(inspect, "getargspec"):  # pragma: no cover - runtime compatibility
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def _getargspec(func):  # type: ignore[override]
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]

import pymorphy2


DATA_DIR = "data"
TOKENS_FILE = "tokens.txt"
LEMMAS_FILE = "lemmas.txt"

# Basic Russian prepositions/conjunctions/particles to exclude
STOPWORDS = {
    # prepositions
    "в", "во", "на", "за", "к", "ко", "у", "о", "об", "обо", "от", "до", "из", "изо",
    "под", "подо", "над", "надо", "при", "про", "для", "меж", "между", "перед", "передо",
    "через", "без", "безо", "с", "со", "по", "около", "вокруг", "после", "перед", "при",
    "ради", "через", "во", "над", "под", "между", "внутри", "вдоль", "кроме", "среди",
    "насчет", "вместо", "ввиду", "вслед", "вследствие", "сверх", "благодаря", "согласно",
    "вопреки", "наперекор", "наподобие", "относительно", "посредством",
    # conjunctions/particles
    "и", "а", "но", "или", "либо", "да", "же", "чтобы", "чтоб", "как", "когда", "если",
    "то", "ли", "ни", "не", "так", "будто", "словно", "хотя", "однако", "потому",
    "поскольку", "также", "тоже", "зато", "лишь", "только", "пусть", "пускай", "ибо",
    "чем", "что", "кто", "где", "куда", "откуда", "почему", "зачем",
}

TOKEN_RE = re.compile(r"[а-яё]+", re.IGNORECASE)


morph = pymorphy2.MorphAnalyzer()


def iter_html_files() -> Iterable[str]:
    pattern = os.path.join(DATA_DIR, "*.html")
    return glob.glob(pattern)


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(" ")


def is_valid_token(token: str) -> bool:
    if not TOKEN_RE.fullmatch(token):
        return False
    if token in STOPWORDS:
        return False

    parse = morph.parse(token)[0]
    tag = parse.tag
    if any(pos in tag for pos in ("PREP", "CONJ", "PRCL", "INTJ")):
        return False
    if "NUMR" in tag:
        return False

    return True


def tokenize(text: str) -> List[str]:
    raw_tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    return [t for t in raw_tokens if is_valid_token(t)]


def main() -> int:
    files = list(iter_html_files())
    if not files:
        print("No HTML files found in data/.")
        return 1

    tokens_set: Set[str] = set()
    lemma_map: Dict[str, Set[str]] = defaultdict(set)

    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            html = handle.read()
        text = extract_text(html)
        tokens = tokenize(text)
        for token in tokens:
            tokens_set.add(token)
            lemma = morph.parse(token)[0].normal_form
            lemma_map[lemma].add(token)

    sorted_tokens = sorted(tokens_set)
    with open(TOKENS_FILE, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sorted_tokens))
        handle.write("\n")

    with open(LEMMAS_FILE, "w", encoding="utf-8") as handle:
        for lemma in sorted(lemma_map):
            tokens = " ".join(sorted(lemma_map[lemma]))
            handle.write(f"{lemma} {tokens}\n")

    print(f"Tokens: {len(sorted_tokens)} -> {TOKENS_FILE}")
    print(f"Lemmas: {len(lemma_map)} -> {LEMMAS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
