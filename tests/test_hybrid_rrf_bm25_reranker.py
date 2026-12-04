import contextlib
import io
import json
import unittest
from hybrid_rrf_bm25_reranker import BM25Index, Document, HybridRRFError, HybridRRFSearcher
from hybrid_rrf_bm25_reranker.cli import main


class TestHybridRrfBm25Reranker(unittest.TestCase):
    def test_bm25_exact_identifier_and_rrf_fusion(self):
        docs = [
            Document("d1", "Error code X99_TIMEOUT during upstream handshake"),
            Document("d2", "Upstream connection stalled while waiting for response"),
            Document("d3", "Unrelated cache invalidation log message"),
        ]
        searcher = HybridRRFSearcher(BM25Index(docs))
        dense = [("d2", 0.92), ("d1", 0.88), ("d3", 0.20)]
        hits = searcher.search("X99_TIMEOUT upstream", dense_scores=dense, top_k=3)
        self.assertEqual(hits[0].doc_id, "d1")
        self.assertEqual(hits[0].normalized_score, 1.0)
        self.assertEqual(hits[-1].normalized_score, 0.0)

    def test_deduplication_keeps_highest_score_per_list(self):
        searcher = HybridRRFSearcher()
        fused = searcher.fuse(
            {
                "list_a": [("d1", 0.4), ("d2", 0.9), ("d1", 0.95)],
                "list_b": [("d2", 0.8), ("d1", 0.7)],
            },
            rrf_k=60,
            normalize="zscore",
        )
        # After dedup, d1 has 0.95 in list_a (rank 1) and rank 2 in list_b -> beats or ties d2
        self.assertEqual(fused[0].ranks["list_a"], 1)
        self.assertEqual(len(fused), 2)

    def test_empty_corpus_and_edge_cases(self):
        idx = BM25Index([])
        self.assertEqual(idx.score("anything"), [])
        searcher = HybridRRFSearcher(idx)
        self.assertEqual(searcher.fuse({}), [])

    def test_invalid_params_raise(self):
        with self.assertRaises(HybridRRFError):
            BM25Index(b=1.5)
        with self.assertRaises(HybridRRFError):
            HybridRRFSearcher().fuse({"a": [("d1", 1.0)]}, rrf_k=0)
        with self.assertRaises(HybridRRFError):
            HybridRRFSearcher().fuse({"a": [("d1", 1.0)]}, normalize="bad_mode")

    def test_cli_main(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--query", "ERR_KV_OOM", "--top-k", "2"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertEqual(data["results"][0]["doc_id"], "doc_1")


if __name__ == "__main__":
    unittest.main()
