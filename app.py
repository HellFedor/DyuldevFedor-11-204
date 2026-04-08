#!/usr/bin/env python3
"""Web UI for vector search demo (top-10 results)."""

from typing import Dict, List, Tuple

from flask import Flask, request, render_template_string

from vector_search import load_doc_vectors, load_index_mapping, search

app = Flask(__name__)

DOC_VECTORS, DOC_NORMS, IDF = load_doc_vectors()
URL_MAP = load_index_mapping()

TEMPLATE = """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Векторный поиск</title>
  <style>
    body { font-family: "Georgia", serif; background: #f4f1ec; color: #1f1a14; margin: 0; }
    .wrap { max-width: 900px; margin: 0 auto; padding: 40px 24px; }
    .card { background: #fffaf2; border: 1px solid #e0d5c4; border-radius: 12px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); }
    h1 { margin-top: 0; font-size: 28px; letter-spacing: 0.5px; }
    form { display: flex; gap: 12px; margin-top: 16px; }
    input[type=text] { flex: 1; padding: 12px 14px; border: 1px solid #cdbba7; border-radius: 8px; font-size: 16px; }
    button { padding: 12px 18px; border: none; border-radius: 8px; background: #7d3f1d; color: #fff; font-size: 16px; cursor: pointer; }
    button:hover { background: #6a3417; }
    .meta { margin: 12px 0 0; color: #6b5a4a; font-size: 14px; }
    .results { margin-top: 24px; }
    .item { padding: 12px 0; border-bottom: 1px dashed #d9c9b8; }
    .rank { font-weight: bold; margin-right: 8px; }
    .score { color: #6b5a4a; font-size: 14px; margin-left: 8px; }
    .url { display: block; color: #7d3f1d; text-decoration: none; margin-top: 4px; }
    .url:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Векторный поиск по коллекции</h1>
      <div class="meta">Топ‑10 результатов по TF‑IDF + косинусной близости.</div>
      <form method="get" action="/">
        <input type="text" name="q" value="{{ query }}" placeholder="Введите запрос, например: история рима" />
        <button type="submit">Искать</button>
      </form>
      {% if query %}
      <div class="results">
        {% if results %}
          {% for item in results %}
            <div class="item">
              <span class="rank">#{{ loop.index }}</span>{{ item.doc_id }}
              <span class="score">score={{ "%.6f"|format(item.score) }}</span>
              {% if item.url %}
                <a class="url" href="{{ item.url }}" target="_blank" rel="noopener">{{ item.url }}</a>
              {% endif %}
            </div>
          {% endfor %}
        {% else %}
          <div class="item">Ничего не найдено.</div>
        {% endif %}
      </div>
      {% endif %}
    </div>
  </div>
</body>
</html>
"""


@app.get("/")
def index():
    query = request.args.get("q", "").strip()
    results: List[Dict[str, str | float]] = []
    if query:
        hits = search(
            query,
            top_k=10,
            resources=(DOC_VECTORS, DOC_NORMS, IDF),
            fill_to_top_k=True,
        )
        for doc_id, score in hits:
            results.append(
                {
                    "doc_id": doc_id,
                    "score": score,
                    "url": URL_MAP.get(doc_id, ""),
                }
            )

    return render_template_string(TEMPLATE, query=query, results=results)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8001, debug=False)
