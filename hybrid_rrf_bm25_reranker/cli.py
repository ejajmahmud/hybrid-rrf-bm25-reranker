"""CLI entrypoint for Hybrid RRF BM25 Reranker."""
import argparse
import json
from typing import List, Optional
from .core import BM25Index, Document, HybridRRFError, HybridRRFSearcher


_SAMPLE_DOCS = [
    Document("doc_1", "ERR_KV_OOM happens when PagedAttention runs out of physical blocks"),
    Document("doc_2", "Speculative decoding uses a small draft model to accelerate generation"),
    Document("doc_3", "FP8 E4M3 quantization reduces activation memory footprint by half"),
    Document("doc_4", "GraphRAG spreading activation prunes entity neighborhoods to token budget"),
]
_SAMPLE_DENSE = [("doc_1", 0.89), ("doc_4", 0.72), ("doc_2", 0.65), ("doc_3", 0.51)]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid BM25 + dense Reciprocal Rank Fusion reranker.")
    parser.add_argument("--query", type=str, default="ERR_KV_OOM PagedAttention")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args(argv)

    try:
        searcher = HybridRRFSearcher(BM25Index(_SAMPLE_DOCS))
        hits = searcher.search(args.query, dense_scores=_SAMPLE_DENSE, top_k=args.top_k, rrf_k=args.rrf_k)
        print(json.dumps({
            "ok": True,
            "query": args.query,
            "results": [
                {
                    "doc_id": h.doc_id,
                    "rrf_score": h.rrf_score,
                    "normalized_score": h.normalized_score,
                    "ranks": h.ranks,
                }
                for h in hits
            ],
        }, indent=2))
        return 0
    except HybridRRFError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
