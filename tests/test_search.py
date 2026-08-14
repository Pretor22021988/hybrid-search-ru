import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import Lexical, DenseLSA, hybrid_scores, minmax, rrf, stem, tokenize
from src.evaluate import mrr, ndcg_at_k, recall_at_k

DOCS = [
    "взыскание неустойки за просрочку оплаты по договору подряда",
    "пеня за задержку платежа по договору строительного подряда",
    "расторжение договора аренды помещения по требованию арендодателя",
    "поставка товара с недостачей по накладной",
]


def test_stem_strips_endings():
    assert stem("неустойки") == stem("неустойку")
    assert stem("дом") == "дом"


def test_tokenize_drops_punctuation():
    assert "," not in tokenize("а, б. в!")


def test_minmax_range():
    m = minmax(np.array([3.0, 1.0, 2.0]))
    assert m.min() == 0.0 and m.max() == 1.0


def test_minmax_constant_vector():
    assert np.all(minmax(np.array([5.0, 5.0])) == 0.0)


def test_bm25_finds_lexical_match():
    lex = Lexical(DOCS)
    assert int(np.argmax(lex.scores("неустойка просрочка оплаты"))) == 0


def test_dense_builds_and_scores():
    d = DenseLSA(DOCS, dim=2)
    assert d.scores("аренда помещения").shape == (len(DOCS),)


def test_hybrid_endpoints_equal_single_systems():
    lex, dense = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.allclose(hybrid_scores(lex, dense, 0.0), minmax(lex))
    assert np.allclose(hybrid_scores(lex, dense, 1.0), minmax(dense))


def test_rrf_prefers_agreement():
    lex, dense = np.array([9.0, 1.0, 0.0]), np.array([8.0, 0.5, 0.0])
    assert int(np.argmax(rrf(lex, dense))) == 0


def test_recall_counts_only_top_k():
    assert recall_at_k([1, 2, 3], {1, 9}, 3) == 0.5
    assert recall_at_k([1, 2, 3], {9}, 3) == 0.0


def test_mrr_uses_first_hit():
    assert mrr([5, 7, 2], {2}) == pytest.approx(1 / 3)
    assert mrr([5, 7], {2}) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k([1, 2, 3], {1, 2, 3}, 3) == pytest.approx(1.0)


def test_ndcg_worse_ranking_is_lower():
    assert ndcg_at_k([1, 9, 9], {1}, 3) > ndcg_at_k([9, 9, 1], {1}, 3)
