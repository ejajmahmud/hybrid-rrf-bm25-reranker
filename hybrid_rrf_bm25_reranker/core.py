"""Pure-Python BM25Okapi retriever and Reciprocal Rank Fusion (RRF) reranker."""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DEFAULT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
})


class HybridRRFError(ValueError):
    """Raised on invalid documents, fusion parameters, or normalization mode."""


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in _DEFAULT_STOPWORDS]
    return tokens


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise HybridRRFError("doc_id must be non-empty")


@dataclass(frozen=True)
class FusedResult:
    doc_id: str
    rrf_score: float
    normalized_score: float
    ranks: Dict[str, Optional[int]]
    text: Optional[str] = None


class BM25Index:
    """Pure-Python BM25Okapi lexical scoring index."""

    def __init__(
        self,
        documents: Optional[Sequence[Document]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
    ) -> None:
        if k1 < 0.0:
            raise HybridRRFError("k1 must be >= 0")
        if not (0.0 <= b <= 1.0):
            raise HybridRRFError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.docs: Dict[str, Document] = {}
        self.doc_tf: Dict[str, Counter] = {}
        self.doc_len: Dict[str, int] = {}
        self.df: Counter = Counter()
        self.avgdl: float = 0.0
        if documents:
            self.add_documents(documents)

    def add_documents(self, documents: Iterable[Document]) -> None:
        for doc in documents:
            self.docs[doc.doc_id] = doc
            toks = tokenize(doc.text, remove_stopwords=self.remove_stopwords)
            tf = Counter(toks)
            self.doc_tf[doc.doc_id] = tf
            self.doc_len[doc.doc_id] = len(toks)
        # Recompute df and avgdl cleanly (handles updates/dedup safely)
        self.df.clear()
        for tf in self.doc_tf.values():
            for term in tf:
                self.df[term] += 1
        n = len(self.docs)
        self.avgdl = (sum(self.doc_len.values()) / n) if n > 0 else 0.0

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        df = self.df.get(term, 0)
        return math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)

    def score(self, query: str) -> List[Tuple[str, float]]:
        if not self.docs:
            return []
        q_terms = tokenize(query, remove_stopwords=self.remove_stopwords)
        if not q_terms:
            return [(doc_id, 0.0) for doc_id in self.docs]

        avgdl = self.avgdl if self.avgdl > 0.0 else 1.0
        scores: List[Tuple[str, float]] = []
        for doc_id, tf in self.doc_tf.items():
            dl = self.doc_len[doc_id]
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                s += idf * ((f * (self.k1 + 1.0)) / denom)
            scores.append((doc_id, s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores


class HybridRRFSearcher:
    """Fuses multiple ranked lists using Reciprocal Rank Fusion and score normalization."""

    def __init__(self, bm25_index: Optional[BM25Index] = None) -> None:
        self.bm25_index = bm25_index or BM25Index()

    @staticmethod
    def _dedup_ranked(items: Sequence[Tuple[str, float]]) -> List[Tuple[str, float]]:
        best: Dict[str, float] = {}
        for doc_id, sc in items:
            if doc_id not in best or sc > best[doc_id]:
                best[doc_id] = sc
        return sorted(best.items(), key=lambda x: (-x[1], x[0]))

    @staticmethod
    def _normalize_scores(values: List[float], mode: str) -> List[float]:
        if not values or mode == "none":
            return list(values)
        if mode == "minmax":
            lo, hi = min(values), max(values)
            if hi == lo:
                return [1.0 if v > 0.0 else 0.0 for v in values]
            return [(v - lo) / (hi - lo) for v in values]
        if mode == "zscore":
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / len(values)
            std = math.sqrt(var)
            if std == 0.0:
                return [0.0 for _ in values]
            return [(v - mean) / std for v in values]
        raise HybridRRFError(f"Unsupported normalization mode '{mode}'")

    def fuse(
        self,
        ranked_lists: Dict[str, Sequence[Tuple[str, float]]],
        rrf_k: int = 60,
        weights: Optional[Dict[str, float]] = None,
        normalize: str = "minmax",
        top_k: Optional[int] = None,
    ) -> List[FusedResult]:
        if rrf_k < 1:
            raise HybridRRFError("rrf_k must be >= 1")
        if not ranked_lists:
            return []

        weights = weights or {}
        fused_scores: Dict[str, float] = defaultdict(float)
        doc_ranks: Dict[str, Dict[str, Optional[int]]] = defaultdict(dict)
        list_names = list(ranked_lists.keys())

        for lname, raw_items in ranked_lists.items():
            w = weights.get(lname, 1.0)
            if w < 0.0:
                raise HybridRRFError(f"Weight for '{lname}' must be >= 0")
            deduped = self._dedup_ranked(raw_items)
            for rank_idx, (doc_id, _) in enumerate(deduped, start=1):
                fused_scores[doc_id] += w * (1.0 / (rrf_k + rank_idx))
                doc_ranks[doc_id][lname] = rank_idx

        ordered_ids = sorted(fused_scores.keys(), key=lambda d: (-fused_scores[d], d))
        if top_k is not None:
            if top_k < 0:
                raise HybridRRFError("top_k must be >= 0")
            ordered_ids = ordered_ids[:top_k]

        raw_vals = [fused_scores[d] for d in ordered_ids]
        norm_vals = self._normalize_scores(raw_vals, normalize)

        results: List[FusedResult] = []
        for doc_id, norm_v in zip(ordered_ids, norm_vals):
            ranks_full = {lname: doc_ranks[doc_id].get(lname) for lname in list_names}
            doc_obj = self.bm25_index.docs.get(doc_id)
            results.append(
                FusedResult(
                    doc_id=doc_id,
                    rrf_score=round(fused_scores[doc_id], 8),
                    normalized_score=round(norm_v, 6),
                    ranks=ranks_full,
                    text=doc_obj.text if doc_obj else None,
                )
            )
        return results

    def search(
        self,
        query: str,
        dense_scores: Sequence[Tuple[str, float]],
        top_k: int = 5,
        rrf_k: int = 60,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0,
        normalize: str = "minmax",
    ) -> List[FusedResult]:
        bm25_scores = self.bm25_index.score(query)
        return self.fuse(
            {"bm25": bm25_scores, "dense": dense_scores},
            rrf_k=rrf_k,
            weights={"bm25": lexical_weight, "dense": dense_weight},
            normalize=normalize,
            top_k=top_k,
        )
