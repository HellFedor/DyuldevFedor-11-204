# Deployment Manual

**ФИО и группа:** Дюльдев Фёдор Дмитриевич, 11-204

## Требования
- Python 3.9+
- Доступ в интернет для скачивания страниц

## Установка
1. Создать виртуальное окружение (опционально): `python -m venv .venv`
2. Активировать окружение:
   - macOS/Linux: `source .venv/bin/activate`
   - Windows: `.venv\\Scripts\\activate`
3. Установить зависимости: `pip install -r requirements.txt`

## Запуск
- Скачать 100 страниц по умолчанию: `python crawler.py`
- Скачать другое количество: `python crawler.py 120`
 - Токенизация и лемматизация: `python tokenize_lemmatize.py`
 - Построение инвертированного индекса: `python build_index.py`
 - Булев поиск: `python boolean_search.py \"(Клеопатра AND Цезарь) OR (Антоний AND Цицерон) OR Помпей\"`
 - Расчёт TF‑IDF: `python compute_tfidf.py`
 - Векторный поиск (CLI): `python vector_search.py "история рима"`
 - WEB‑демо: `python app.py` (после запуска открыть `http://127.0.0.1:8000`)

## Выходные файлы
- `data/` — HTML‑страницы.
- `index.txt` — индекс с соответствием файла и URL.
 - `failures.txt` — создаётся, если какие‑то страницы не скачались.
 - `tokens.txt` — список уникальных токенов.
 - `lemmas.txt` — леммы и соответствующие токены.
 - `tokens_by_doc/` — токены по документам (один файл на страницу).
 - `lemmas_by_doc/` — леммы по документам (один файл на страницу).
 - `inverted_index.txt` — инвертированный индекс.
 - `tfidf_terms/` — TF‑IDF по терминам.
 - `tfidf_lemmas/` — TF‑IDF по леммам.
 - `vector_search.py` — CLI‑поиск по векторной модели.
 - `app.py` — WEB‑интерфейс демо.
