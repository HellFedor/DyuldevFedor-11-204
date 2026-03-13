#!/usr/bin/env python3
"""Boolean search over an inverted index with AND/OR/NOT and parentheses."""

import os
import re
import sys
import inspect
from collections import namedtuple
from typing import Dict, List, Set

# pymorphy2 relies on deprecated inspect.getargspec; patch for Python 3.13+
if not hasattr(inspect, "getargspec"):  # pragma: no cover - runtime compatibility
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def _getargspec(func):  # type: ignore[override]
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]

import pymorphy2


INDEX_FILE = "inverted_index.txt"
DATA_DIR = "data"

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+|\(|\)|AND|OR|NOT", re.IGNORECASE)

morph = pymorphy2.MorphAnalyzer()


def load_index(path: str) -> Dict[str, Set[str]]:
    index: Dict[str, Set[str]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if not parts:
                continue
            lemma = parts[0]
            docs = set(parts[1:])
            index[lemma] = docs
    return index


def all_documents() -> Set[str]:
    if not os.path.isdir(DATA_DIR):
        return set()
    return {name for name in os.listdir(DATA_DIR) if name.endswith(".html")}


def normalize_term(term: str) -> str:
    term = term.lower()
    return morph.parse(term)[0].normal_form


def tokenize_query(query: str) -> List[str]:
    raw = TOKEN_RE.findall(query)
    tokens: List[str] = []
    for item in raw:
        upper = item.upper()
        if upper in {"AND", "OR", "NOT"}:
            tokens.append(upper)
        elif item in {"(", ")"}:
            tokens.append(item)
        else:
            tokens.append(item.lower())
    return insert_implicit_and(tokens)


def insert_implicit_and(tokens: List[str]) -> List[str]:
    if not tokens:
        return tokens
    result: List[str] = []
    for i, token in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            if is_term(prev) or prev == ")":
                if is_term(token) or token == "(" or token == "NOT":
                    result.append("AND")
        result.append(token)
    return result


def is_term(token: str) -> bool:
    return token not in {"AND", "OR", "NOT", "(", ")"}


def to_rpn(tokens: List[str]) -> List[str]:
    output: List[str] = []
    stack: List[str] = []
    precedence = {"NOT": 3, "AND": 2, "OR": 1}

    for token in tokens:
        if is_term(token):
            output.append(token)
        elif token == "(":
            stack.append(token)
        elif token == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if stack and stack[-1] == "(":
                stack.pop()
        else:  # operator
            while stack and stack[-1] in precedence:
                if precedence[stack[-1]] >= precedence[token]:
                    output.append(stack.pop())
                else:
                    break
            stack.append(token)

    while stack:
        output.append(stack.pop())

    return output


def eval_rpn(rpn: List[str], index: Dict[str, Set[str]], universe: Set[str]) -> Set[str]:
    stack: List[Set[str]] = []
    for token in rpn:
        if is_term(token):
            lemma = normalize_term(token)
            stack.append(set(index.get(lemma, set())))
        elif token == "NOT":
            if not stack:
                stack.append(set())
            else:
                operand = stack.pop()
                stack.append(universe - operand)
        else:
            right = stack.pop() if stack else set()
            left = stack.pop() if stack else set()
            if token == "AND":
                stack.append(left & right)
            elif token == "OR":
                stack.append(left | right)
    return stack[-1] if stack else set()


def main() -> int:
    if not os.path.exists(INDEX_FILE):
        print(f"Missing {INDEX_FILE}. Run build_index.py first.")
        return 1

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Введите запрос: ").strip()

    if not query:
        print("Пустой запрос.")
        return 1

    index = load_index(INDEX_FILE)
    universe = all_documents()
    tokens = tokenize_query(query)
    rpn = to_rpn(tokens)
    result = sorted(eval_rpn(rpn, index, universe))

    print(f"Найдено документов: {len(result)}")
    for doc_id in result:
        print(doc_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
