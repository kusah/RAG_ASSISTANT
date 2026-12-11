import unittest

from unittest.mock import MagicMock, patch

import numpy as np

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)

from app.services.reranking_service import (
    rerank_chunks,
)


class TestContextAwareReranking(unittest.TestCase):

    def setUp(self):

        self.candidates = [
            HybridRetrievalResult(
                chunk_id=f"chunk_{i}",
                text=f"Original evidence {i}",
                metadata={
                    "user_id": 1,
                    "document_id": 1,
                    "page_number": 1,
                    "chunk_index": i,
                    "has_page_metadata": True,
                    "sha256_hash": "a" * 64,
                    "ingestion_id": "b" * 32,
                },
                score=0.03,
                rank=i + 1,
                source_ranks={"vector": i + 1},
                vector_distance=0.4,
                bm25_score=2.0,
            )
            for i in range(3)
        ]

        self.contexts = {
            candidate.chunk_id: "AI Developer Intern"
            for candidate in self.candidates
        }

        self.model = MagicMock()

        self.model.predict.return_value = np.array(
            [0.2, 0.9, 0.1]
        )

        patcher = patch(
            "app.services.reranking_service.get_reranker_model",
            return_value=self.model,
        )

        self.model_loader = patcher.start()
        self.addCleanup(patcher.stop)

    def run_reranking(self, contexts=None):

        return rerank_chunks(
            query="Required technical skills",
            candidates=self.candidates,
            top_k=3,
            document_contexts=contexts,
        )

    # Context enrichment

    def test_baseline_mode(self):

        self.run_reranking()

        expected = [
            ("Required technical skills", c.text)
            for c in self.candidates
        ]

        self.model.predict.assert_called_once_with(
            expected,
            batch_size=1,
            show_progress_bar=False,
        )

    def test_uniform_context_enrichment(self):

        self.run_reranking(self.contexts)

        expected = [
            (
                "Required technical skills",
                f"Document: AI Developer Intern\n\n{c.text}",
            )
            for c in self.candidates
        ]

        self.model.predict.assert_called_once_with(
            expected,
            batch_size=1,
            show_progress_bar=False,
        )

    def test_different_document_contexts(self):

        contexts = {
            "chunk_0": "Python",
            "chunk_1": "Machine Learning",
            "chunk_2": "Computer Vision",
        }

        self.run_reranking(contexts)

        pairs = self.model.predict.call_args.args[0]

        for i, candidate in enumerate(self.candidates):

            self.assertEqual(
                pairs[i][1],
                f"Document: {contexts[candidate.chunk_id]}"
                f"\n\n{candidate.text}",
            )

    def test_empty_context_fallback(self):

        contexts = {
            c.chunk_id: ""
            for c in self.candidates
        }

        self.run_reranking(contexts)

        pairs = self.model.predict.call_args.args[0]

        self.assertEqual(
            [pair[1] for pair in pairs],
            [c.text for c in self.candidates],
        )

    def test_whitespace_context_fallback(self):

        contexts = {
            c.chunk_id: "   "
            for c in self.candidates
        }

        self.run_reranking(contexts)

        pairs = self.model.predict.call_args.args[0]

        self.assertEqual(
            [pair[1] for pair in pairs],
            [c.text for c in self.candidates],
        )

    def test_context_whitespace_trimmed(self):

        contexts = {
            c.chunk_id: "  Python  "
            for c in self.candidates
        }

        self.run_reranking(contexts)

        pairs = self.model.predict.call_args.args[0]

        self.assertTrue(
            pairs[0][1].startswith("Document: Python\n\n")
        )

    # Evidence preservation

    def test_original_text_preserved(self):

        results = self.run_reranking(self.contexts)

        original = {
            c.chunk_id: c.text
            for c in self.candidates
        }

        for result in results:

            self.assertEqual(
                result.text,
                original[result.chunk_id],
            )

    def test_metadata_preserved(self):

        results = self.run_reranking(self.contexts)

        original = {
            c.chunk_id: c.metadata
            for c in self.candidates
        }

        for result in results:

            self.assertEqual(
                result.metadata,
                original[result.chunk_id],
            )

    def test_hybrid_provenance_preserved(self):

        results = self.run_reranking(self.contexts)

        original = {
            c.chunk_id: c
            for c in self.candidates
        }

        for result in results:

            candidate = original[result.chunk_id]

            self.assertEqual(
                result.hybrid_rank,
                candidate.rank,
            )

            self.assertEqual(
                result.hybrid_score,
                candidate.score,
            )

            self.assertEqual(
                result.source_ranks,
                candidate.source_ranks,
            )

    def test_ranking_uses_model_scores(self):

        results = self.run_reranking(self.contexts)

        self.assertEqual(
            [r.chunk_id for r in results],
            ["chunk_1", "chunk_0", "chunk_2"],
        )

    def test_sequential_ranks(self):

        results = self.run_reranking(self.contexts)

        self.assertEqual(
            [r.rank for r in results],
            [1, 2, 3],
        )

    # Input validation

    def test_missing_context_rejected(self):

        contexts = dict(self.contexts)
        del contexts["chunk_1"]

        with self.assertRaises(ValueError):
            self.run_reranking(contexts)

        self.model_loader.assert_not_called()

    def test_extra_context_rejected(self):

        contexts = dict(self.contexts)
        contexts["unknown_chunk"] = "Unknown"

        with self.assertRaises(ValueError):
            self.run_reranking(contexts)

    def test_empty_mapping_rejected(self):

        with self.assertRaises(ValueError):
            self.run_reranking({})

    def test_invalid_context_container(self):

        with self.assertRaises(TypeError):
            self.run_reranking(["Python"])

    def test_invalid_context_value(self):

        contexts = dict(self.contexts)
        contexts["chunk_0"] = 123

        with self.assertRaises(TypeError):
            self.run_reranking(contexts)

    def test_excessive_context_length(self):

        contexts = dict(self.contexts)
        contexts["chunk_0"] = "a" * 201

        with self.assertRaises(ValueError):
            self.run_reranking(contexts)

    def test_maximum_context_length(self):

        contexts = dict(self.contexts)
        contexts["chunk_0"] = "a" * 200

        results = self.run_reranking(contexts)

        self.assertEqual(len(results), 3)

    def test_control_characters_rejected(self):

        for value in [
            "Python\nTutorial",
            "Python\rTutorial",
            "Python\tTutorial",
            "Python\x00Tutorial",
            "Python\x7fTutorial",
        ]:

            with self.subTest(value=value):

                contexts = dict(self.contexts)
                contexts["chunk_0"] = value

                with self.assertRaises(ValueError):
                    self.run_reranking(contexts)

        self.model_loader.assert_not_called()

    def test_context_without_candidates_rejected(self):

        with self.assertRaises(ValueError):

            rerank_chunks(
                query="Python",
                candidates=[],
                document_contexts=self.contexts,
            )

    def test_empty_candidates_and_contexts(self):

        results = rerank_chunks(
            query="Python",
            candidates=[],
            document_contexts={},
        )

        self.assertEqual(results, [])
        self.model_loader.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)