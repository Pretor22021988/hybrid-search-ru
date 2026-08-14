"""
Три способа поиска и их смешивание.

BM25 — лексический: считает совпадения слов с поправкой на частотность и
длину документа. Синонимов не знает.

Плотный поиск — семантический. По умолчанию строится разложением матрицы
«термин-документ» (усечённое SVD, оно же латентно-семантический анализ).
Модель не скачивается: репозиторий должен запускаться сразу после
клонирования. Синонимия здесь выводится из совместной встречаемости — слова,
появляющиеся в похожем окружении, оказываются рядом в пространстве.

Гибрид — взвешенная сумма нормированных оценок. Нормировка обязательна:
BM25 выдаёт неограниченные сверху значения, косинусная близость лежит в
отрезке от минус единицы до единицы. Без приведения к одной шкале вес
подбирался бы не под качество поиска, а под разницу масштабов.

Опционально доступна ветка с трансформерной моделью — включается ключом
--dense st и требует sentence-transformers. В измерениях этого репозитория
она не участвует.
"""

import json
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

WORD_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)

# Усечение окончаний по длине: сначала длинные, иначе «ования» съест «ия».
ENDINGS = sorted(
    ["ованиями", "ованиях", "ованием", "ования", "ованию", "ование",
     "ениями", "ениях", "ением", "ения", "ению", "ение",
     "ostей", "ыми", "ими", "ого", "ему", "ому", "ых", "их", "ая", "яя",
     "ое", "ее", "ой", "ей", "ом", "ем", "ам", "ям", "ах", "ях", "ов", "ев",
     "ми", "ы", "и", "а", "я", "о", "е", "у", "ю", "ь"],
    key=len, reverse=True)


@lru_cache(maxsize=200_000)
def stem(word):
    """
    Грубое усечение окончаний. Полноценная лемматизация (pymorphy) дала бы
    лучше, но потянула бы зависимость и словари. Ограничение осознанное и
    описано в README.
    """
    if len(word) <= 4:
        return word
    for end in ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 4:
            return word[: -len(end)]
    return word


def tokenize(text):
    return [stem(w) for w in WORD_RE.findall(text.lower())]


def load(corpus_path="data/corpus.json", queries_path="data/queries.json"):
    with open(corpus_path, encoding="utf-8") as f:
        corpus = json.load(f)
    with open(queries_path, encoding="utf-8") as f:
        queries = json.load(f)
    corpus.sort(key=lambda d: d["doc_id"])
    return corpus, queries


class Lexical:
    """BM25 поверх усечённых токенов."""

    name = "bm25"

    def __init__(self, texts):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)))


class DenseLSA:
    """Плотный поиск через усечённое SVD матрицы tf-idf."""

    name = "lsa"

    def __init__(self, texts, dim=100, seed=42):
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=True,
                                   token_pattern=None, min_df=2,
                                   sublinear_tf=True)
        tfidf = self.vec.fit_transform(texts)
        dim = min(dim, tfidf.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.docs = normalize(self.svd.fit_transform(tfidf))

    def scores(self, query):
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return (self.docs @ q.T).ravel()


class DenseST:
    """Трансформерная модель. Требует загрузки, в измерениях не участвует."""

    name = "st"

    def __init__(self, texts, model="intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.docs = self.model.encode(["passage: " + t for t in texts],
                                      normalize_embeddings=True,
                                      show_progress_bar=False)

    def scores(self, query):
        q = self.model.encode(["query: " + query],
                              normalize_embeddings=True,
                              show_progress_bar=False)
        return (self.docs @ q.T).ravel()


def minmax(x):
    """Приведение к отрезку [0, 1] в пределах одного запроса."""
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def hybrid_scores(lex, dense, alpha):
    """alpha = 0 — чистый BM25, alpha = 1 — чистый плотный поиск."""
    return (1 - alpha) * minmax(lex) + alpha * minmax(dense)


def rrf(lex, dense, k=60):
    """
    Альтернатива взвешенной сумме: сложение обратных рангов. Не требует
    нормировки и подбора веса — полезно как точка отсчёта для сравнения.
    """
    out = np.zeros_like(lex, dtype=float)
    for s in (lex, dense):
        order = np.argsort(-s)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(s))
        out += 1.0 / (k + ranks + 1)
    return out


def build(texts, dense_kind="lsa", dim=300):
    lex = Lexical(texts)
    if dense_kind == "st":
        dense = DenseST(texts)
    else:
        dense = DenseLSA(texts, dim=dim)
    return lex, dense
