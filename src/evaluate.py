"""
Замер качества поиска и подбор веса смешивания.

Метрики считаются против размеченного эталона из генератора. Крайние точки
прогона по alpha — это чистый BM25 (alpha = 0) и чистый плотный поиск
(alpha = 1), то есть базовые линии стоят в той же таблице, что и гибрид.

    python src/evaluate.py            # одна точка
    python src/evaluate.py --sweep    # прогон по alpha
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import build, hybrid_scores, load, rrf  # noqa: E402


def recall_at_k(ranked, relevant, k):
    hit = len(set(ranked[:k]) & relevant)
    return hit / len(relevant) if relevant else 0.0


def mrr(ranked, relevant):
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(1.0 / np.log2(i + 1)
              for i, doc in enumerate(ranked[:k], start=1) if doc in relevant)
    ideal = sum(1.0 / np.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(lex, dense, queries, alpha, k=10, mode="linear"):
    rec, rr, nd = [], [], []
    for q in queries:
        ls = lex.scores(q["text"])
        ds = dense.scores(q["text"])
        s = rrf(ls, ds) if mode == "rrf" else hybrid_scores(ls, ds, alpha)
        ranked = list(np.argsort(-s)[:k])
        rel = set(q["relevant"])
        rec.append(recall_at_k(ranked, rel, k))
        rr.append(mrr(ranked, rel))
        nd.append(ndcg_at_k(ranked, rel, k))
    return float(np.mean(rec)), float(np.mean(rr)), float(np.mean(nd))


def per_query_best(lex, dense, queries, alpha, k=10):
    """
    Доля запросов, где гибрид хуже лучшей из одиночных систем. Средние
    значения скрывают, что смешивание может портить часть запросов.
    """
    worse = 0
    for q in queries:
        ls, ds = lex.scores(q["text"]), dense.scores(q["text"])
        rel = set(q["relevant"])
        r_lex = ndcg_at_k(list(np.argsort(-ls)[:k]), rel, k)
        r_dns = ndcg_at_k(list(np.argsort(-ds)[:k]), rel, k)
        r_hyb = ndcg_at_k(
            list(np.argsort(-hybrid_scores(ls, ds, alpha))[:k]), rel, k)
        if r_hyb < max(r_lex, r_dns) - 1e-9:
            worse += 1
    return worse / len(queries)


def by_variant(lex, dense, queries, corpus, alpha, k=10):
    """
    Отдельно по документам варианта A (слова запроса) и B (синонимы).
    Именно на варианте B видно, что даёт плотный поиск.
    """
    variant = {d["doc_id"]: d["variant"] for d in corpus}
    out = {}
    for name, a in (("bm25", 0.0), ("гибрид", alpha), ("плотный", 1.0)):
        acc = {"a": [], "b": []}
        for q in queries:
            s = hybrid_scores(lex.scores(q["text"]), dense.scores(q["text"]), a)
            ranked = list(np.argsort(-s)[:k])
            for v in ("a", "b"):
                rel = {d for d in q["relevant"] if variant[d] == v}
                if rel:
                    acc[v].append(recall_at_k(ranked, rel, k))
        out[name] = (float(np.mean(acc["a"])), float(np.mean(acc["b"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--dense", choices=["lsa", "st"], default="lsa")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    corpus, queries = load()
    texts = [d["text"] for d in corpus]
    print(f"документов {len(texts)}, запросов {len(queries)}, "
          f"плотный поиск: {args.dense}")
    lex, dense = build(texts, args.dense, args.dim)

    if args.sweep:
        print(f"\n{'alpha':>6} {'recall@10':>10} {'MRR':>7} {'nDCG@10':>8}"
              f"  {'':<10}")
        best = (-1, None)
        for a in np.round(np.arange(0, 1.0001, 0.05), 2):
            r, m, n = evaluate(lex, dense, queries, a, args.k)
            tag = ""
            if a == 0:
                tag = "чистый BM25"
            elif a == 1:
                tag = "чистый плотный"
            print(f"{a:>6} {r:>10.3f} {m:>7.3f} {n:>8.3f}  {tag:<10}")
            if n > best[0]:
                best = (n, float(a))
        print(f"\nлучшая точка по nDCG@10: alpha = {best[1]} ({best[0]:.3f})")

        r, m, n = evaluate(lex, dense, queries, 0, args.k, mode="rrf")
        print(f"обратные ранги (без веса): recall {r:.3f}  MRR {m:.3f}  "
              f"nDCG {n:.3f}")

        w = per_query_best(lex, dense, queries, best[1], args.k)
        print(f"запросов, где гибрид хуже лучшей одиночной системы: "
              f"{100 * w:.1f}%")

        print("\nRecall@10 отдельно по вариантам выражения:")
        print(f"{'система':>10} {'вариант A':>11} {'вариант B':>11}")
        for name, (va, vb) in by_variant(lex, dense, queries, corpus,
                                         best[1], args.k).items():
            print(f"{name:>10} {va:>11.3f} {vb:>11.3f}")
    else:
        r, m, n = evaluate(lex, dense, queries, args.alpha, args.k)
        print(f"\nalpha = {args.alpha}")
        print(f"recall@{args.k}: {r:.3f}")
        print(f"MRR:       {m:.3f}")
        print(f"nDCG@{args.k}:   {n:.3f}")


if __name__ == "__main__":
    main()
