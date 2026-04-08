#!/usr/bin/env python3
"""Vector search (TF-IDF cosine similarity) over precomputed lemma TF-IDF files."""

import glob
import math
import os
import re
import sys
import inspect
from collections import Counter, namedtuple
from typing import Dict, Iterable, List, Set, Tuple, Optional

# pymorphy2 relies on deprecated inspect.getargspec; patch for Python 3.13+
if not hasattr(inspect, "getargspec"):  # pragma: no cover - runtime compatibility
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def _getargspec(func):  # type: ignore[override]
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]

import pymorphy2


LEMMAS_TFIDF_DIR = "tfidf_lemmas"
DATA_DIR = "data"
INDEX_FILE = "index.txt"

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


def iter_tfidf_files() -> Iterable[str]:
    pattern = os.path.join(LEMMAS_TFIDF_DIR, "*.txt")
    return sorted(glob.glob(pattern))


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


def tokenize_query(text: str) -> List[str]:
    raw_tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    tokens = [t for t in raw_tokens if is_valid_token(t)]
    return [morph.parse(t)[0].normal_form for t in tokens]


def load_doc_vectors() -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, float]]:
    """Return doc_vectors, doc_norms, idf dict."""
    doc_vectors: Dict[str, Dict[str, float]] = {}
    doc_norms: Dict[str, float] = {}
    idf: Dict[str, float] = {}

    for path in iter_tfidf_files():
        doc_id = os.path.splitext(os.path.basename(path))[0] + ".html"
        vector: Dict[str, float] = {}
        norm_sq = 0.0
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) != 3:
                    continue
                term, idf_val, tfidf_val = parts
                idf_val_f = float(idf_val)
                tfidf_val_f = float(tfidf_val)
                vector[term] = tfidf_val_f
                norm_sq += tfidf_val_f * tfidf_val_f
                if term not in idf:
                    idf[term] = idf_val_f
        doc_vectors[doc_id] = vector
        doc_norms[doc_id] = math.sqrt(norm_sq)

    return doc_vectors, doc_norms, idf


def load_index_mapping(path: str = INDEX_FILE) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not os.path.exists(path):
        return mapping
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            doc_id = parts[0]
            url = parts[1]
            mapping[doc_id] = url
    return mapping


def build_query_vector(query: str, idf: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    tokens = tokenize_query(query)
    if not tokens:
        return {}, 0.0

    counts = Counter(tokens)
    total = sum(counts.values())
    vector: Dict[str, float] = {}
    norm_sq = 0.0

    for term, count in counts.items():
        if term not in idf:
            continue
        tf = count / total
        tfidf = tf * idf[term]
        vector[term] = tfidf
        norm_sq += tfidf * tfidf

    return vector, math.sqrt(norm_sq)


def cosine_similarity(
    query_vec: Dict[str, float],
    query_norm: float,
    doc_vec: Dict[str, float],
    doc_norm: float,
) -> float:
    if query_norm == 0.0 or doc_norm == 0.0:
        return 0.0

    dot = 0.0
    for term, weight in query_vec.items():
        if term in doc_vec:
            dot += weight * doc_vec[term]

    return dot / (query_norm * doc_norm)


def search(
    query: str,
    top_k: int = 10,
    resources: Optional[Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, float]]] = None,
    fill_to_top_k: bool = False,
) -> List[Tuple[str, float]]:
    if resources is None:
        doc_vectors, doc_norms, idf = load_doc_vectors()
    else:
        doc_vectors, doc_norms, idf = resources
    query_vec, query_norm = build_query_vector(query, idf)

    scores: List[Tuple[str, float]] = []
    for doc_id, doc_vec in doc_vectors.items():
        score = cosine_similarity(query_vec, query_norm, doc_vec, doc_norms[doc_id])
        if score > 0.0:
            scores.append((doc_id, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    results = scores[:top_k]

    if fill_to_top_k and len(results) < top_k:
        used = {doc_id for doc_id, _ in results}
        for doc_id in sorted(doc_vectors.keys()):
            if doc_id in used:
                continue
            results.append((doc_id, 0.0))
            if len(results) >= top_k:
                break

    return results


def main() -> int:
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        query = input("Введите запрос: ").strip()

    if not query:
        print("Пустой запрос.")
        return 1

    results = search(query)
    print(f"Запрос: {query}")
    print(f"Найдено: {len(results)}")
    for doc_id, score in results:
        print(f"{doc_id}\t{score:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
