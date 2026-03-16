#!/usr/bin/env python3
"""Compute TF-IDF for terms and lemmas for each downloaded document."""

import glob
import math
import os
import re
import inspect
from collections import Counter, defaultdict, namedtuple
from typing import Dict, Iterable, List, Set, Tuple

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
TERMS_OUT_DIR = "tfidf_terms"
LEMMAS_OUT_DIR = "tfidf_lemmas"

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


def load_token_set(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def load_lemma_set(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    lemmas: Set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if parts:
                lemmas.add(parts[0])
    return lemmas


def process_document(path: str, allowed_terms: Set[str]) -> Tuple[int, Counter, Counter, Set[str], Set[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        html = handle.read()
    text = extract_text(html)
    tokens = tokenize(text)
    if allowed_terms:
        tokens = [t for t in tokens if t in allowed_terms]

    total_terms = len(tokens)
    term_counts: Counter = Counter(tokens)
    lemma_counts: Counter = Counter()
    for token in tokens:
        lemma = morph.parse(token)[0].normal_form
        lemma_counts[lemma] += 1

    return total_terms, term_counts, lemma_counts, set(term_counts), set(lemma_counts)


def main() -> int:
    files = list(iter_html_files())
    if not files:
        print("No HTML files found in data/.")
        return 1

    allowed_terms = load_token_set(TOKENS_FILE)
    allowed_lemmas = load_lemma_set(LEMMAS_FILE)

    doc_stats: Dict[str, Tuple[int, Counter, Counter]] = {}
    df_terms: Dict[str, int] = defaultdict(int)
    df_lemmas: Dict[str, int] = defaultdict(int)

    for path in files:
        total_terms, term_counts, lemma_counts, term_set, lemma_set = process_document(
            path, allowed_terms
        )
        doc_id = os.path.basename(path)
        doc_stats[doc_id] = (total_terms, term_counts, lemma_counts)

        for term in term_set:
            df_terms[term] += 1
        for lemma in lemma_set:
            if allowed_lemmas and lemma not in allowed_lemmas:
                continue
            df_lemmas[lemma] += 1

    total_docs = len(files)

    idf_terms = {term: math.log(total_docs / df) for term, df in df_terms.items() if df > 0}
    idf_lemmas = {lemma: math.log(total_docs / df) for lemma, df in df_lemmas.items() if df > 0}

    os.makedirs(TERMS_OUT_DIR, exist_ok=True)
    os.makedirs(LEMMAS_OUT_DIR, exist_ok=True)

    for doc_id, (total_terms, term_counts, lemma_counts) in doc_stats.items():
        if total_terms == 0:
            continue

        base = os.path.splitext(doc_id)[0]
        terms_path = os.path.join(TERMS_OUT_DIR, f"{base}.txt")
        lemmas_path = os.path.join(LEMMAS_OUT_DIR, f"{base}.txt")

        with open(terms_path, "w", encoding="utf-8") as handle:
            for term in sorted(term_counts):
                tf = term_counts[term] / total_terms
                idf = idf_terms.get(term, 0.0)
                tfidf = tf * idf
                handle.write(f"{term} {idf:.6f} {tfidf:.6f}\n")

        with open(lemmas_path, "w", encoding="utf-8") as handle:
            for lemma in sorted(lemma_counts):
                if allowed_lemmas and lemma not in allowed_lemmas:
                    continue
                tf = lemma_counts[lemma] / total_terms
                idf = idf_lemmas.get(lemma, 0.0)
                tfidf = tf * idf
                handle.write(f"{lemma} {idf:.6f} {tfidf:.6f}\n")

    print(
        "TF-IDF computed for terms and lemmas. "
        f"Output: {TERMS_OUT_DIR}/ and {LEMMAS_OUT_DIR}/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
