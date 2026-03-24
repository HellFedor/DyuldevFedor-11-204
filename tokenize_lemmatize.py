#!/usr/bin/env python3
"""Tokenize saved HTML documents and group tokens by lemmas."""

import glob
import os
import re
import inspect
from collections import defaultdict, namedtuple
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
TOKENS_DIR = "tokens_by_doc"
LEMMAS_DIR = "lemmas_by_doc"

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
    return sorted(glob.glob(pattern))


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


def write_tokens(path: str, tokens: Set[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sorted(tokens)))
        handle.write("\n")


def write_lemmas(path: str, lemma_map: Dict[str, Set[str]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for lemma in sorted(lemma_map):
            tokens = " ".join(sorted(lemma_map[lemma]))
            handle.write(f"{lemma} {tokens}\n")


def main() -> int:
    files = list(iter_html_files())
    if not files:
        print("No HTML files found in data/.")
        return 1

    os.makedirs(TOKENS_DIR, exist_ok=True)
    os.makedirs(LEMMAS_DIR, exist_ok=True)

    tokens_set: Set[str] = set()
    lemma_map: Dict[str, Set[str]] = defaultdict(set)

    for path in files:
        doc_id = os.path.basename(path)
        base = os.path.splitext(doc_id)[0]
        with open(path, "r", encoding="utf-8") as handle:
            html = handle.read()
        text = extract_text(html)
        tokens = tokenize(text)

        per_doc_tokens: Set[str] = set(tokens)
        per_doc_lemmas: Dict[str, Set[str]] = defaultdict(set)

        for token in per_doc_tokens:
            tokens_set.add(token)
            lemma = morph.parse(token)[0].normal_form
            lemma_map[lemma].add(token)
            per_doc_lemmas[lemma].add(token)

        write_tokens(os.path.join(TOKENS_DIR, f"{base}.txt"), per_doc_tokens)
        write_lemmas(os.path.join(LEMMAS_DIR, f"{base}.txt"), per_doc_lemmas)

    write_tokens(TOKENS_FILE, tokens_set)
    write_lemmas(LEMMAS_FILE, lemma_map)

    print(f"Tokens (global): {len(tokens_set)} -> {TOKENS_FILE}")
    print(f"Lemmas (global): {len(lemma_map)} -> {LEMMAS_FILE}")
    print(f"Tokens by doc -> {TOKENS_DIR}/")
    print(f"Lemmas by doc -> {LEMMAS_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
