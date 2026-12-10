import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from app.services.embedding_service import (
    generate_embeddings,
    get_embedding_model,
    EMBEDDING_DIMENSION,
)

class TestEmbeddingService(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            "VeritasRAG provides document intelligence.",
            "SHA-256 verifies document integrity.",
        ]

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings([])

    def test_invalid_input_type_rejected(self):
        with self.assertRaises(TypeError):
            generate_embeddings("Invalid input")

    def test_non_string_chunk_rejected(self):
        with self.assertRaises(TypeError):
            generate_embeddings(["Valid text", 123])

    def test_empty_string_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings([""])

    def test_whitespace_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings(["   "])

    def test_zero_batch_size_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings(self.chunks, batch_size=0)

    def test_negative_batch_size_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings(self.chunks, batch_size=-1)

    def test_boolean_batch_size_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings(self.chunks, batch_size=True)

    def test_float_batch_size_rejected(self):
        with self.assertRaises(ValueError):
            generate_embeddings(self.chunks, batch_size=2.5)

    def test_embedding_shape(self):
        embeddings = generate_embeddings(self.chunks)

        self.assertEqual(
            embeddings.shape,
            (2, EMBEDDING_DIMENSION),
        )

    def test_embedding_dtype(self):
        embeddings = generate_embeddings(self.chunks)

        self.assertEqual(embeddings.dtype, np.float32)

    def test_finite_embeddings(self):
        embeddings = generate_embeddings(self.chunks)

        self.assertTrue(np.isfinite(embeddings).all())

    def test_normalized_embeddings(self):
        embeddings = generate_embeddings(self.chunks)

        norms = np.linalg.norm(embeddings, axis=1)

        np.testing.assert_allclose(
            norms,
            np.ones(len(self.chunks)),
            atol=1e-5,
        )

    def test_single_chunk_embedding(self):
        embeddings = generate_embeddings(
            ["Document integrity verification"]
        )

        self.assertEqual(
            embeddings.shape,
            (1, EMBEDDING_DIMENSION),
        )

    def test_model_cache_reuse(self):
        first = get_embedding_model()
        second = get_embedding_model()

        self.assertIs(first, second)

    def test_repeatable_embeddings(self):
        first = generate_embeddings(self.chunks)
        second = generate_embeddings(self.chunks)

        np.testing.assert_allclose(
            first,
            second,
            atol=1e-5,
        )

    def test_invalid_embedding_shape_rejected(self):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.zeros(
            (2, 100),
            dtype=np.float32,
        )

        with patch(
            "app.services.embedding_service.get_embedding_model",
            return_value=mock_model,
        ):
            with self.assertRaises(RuntimeError):
                generate_embeddings(self.chunks)

    def test_nan_embeddings_rejected(self):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.full(
            (2, EMBEDDING_DIMENSION),
            np.nan,
            dtype=np.float32,
        )

        with patch(
            "app.services.embedding_service.get_embedding_model",
            return_value=mock_model,
        ):
            with self.assertRaises(RuntimeError):
                generate_embeddings(self.chunks)

    def test_infinite_embeddings_rejected(self):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.full(
            (2, EMBEDDING_DIMENSION),
            np.inf,
            dtype=np.float32,
        )

        with patch(
            "app.services.embedding_service.get_embedding_model",
            return_value=mock_model,
        ):
            with self.assertRaises(RuntimeError):
                generate_embeddings(self.chunks)

    def test_batch_size_forwarded(self):
        mock_model = MagicMock()

        mock_model.encode.return_value = np.full(
            (2, EMBEDDING_DIMENSION),
            1 / np.sqrt(EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

        with patch(
            "app.services.embedding_service.get_embedding_model",
            return_value=mock_model,
        ):
            generate_embeddings(
                self.chunks,
                batch_size=2,
            )

        self.assertEqual(
            mock_model.encode.call_args.kwargs["batch_size"],
            2,
        )

        self.assertTrue(
            mock_model.encode.call_args.kwargs[
                "normalize_embeddings"
            ]
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)