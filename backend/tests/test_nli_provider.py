
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from app.schemas.verification import NLIPrediction

from app.services.nli_provider import (
    LocalNLIProvider,
    NLIProviderError,
    NLIInputError,
    get_nli_provider,
    MODEL_NAME,
    MODEL_REVISION,
)


MODULE = "app.services.nli_provider"


class TestNLIProvider(unittest.TestCase):

    def setUp(self):

        get_nli_provider.cache_clear()

        self.addCleanup(
            get_nli_provider.cache_clear
        )

        tokenizer_patcher = patch(
            f"{MODULE}.AutoTokenizer.from_pretrained"
        )

        model_patcher = patch(
            f"{MODULE}.AutoModelForSequenceClassification"
            ".from_pretrained"
        )

        self.load_tokenizer = tokenizer_patcher.start()
        self.load_model = model_patcher.start()

        self.addCleanup(tokenizer_patcher.stop)
        self.addCleanup(model_patcher.stop)

        self.tokenizer = Mock()

        self.tokenizer.model_max_length = 512

        self.tokenizer.return_value = {
            "input_ids": torch.ones(
                (1, 20),
                dtype=torch.long,
            ),
            "attention_mask": torch.ones(
                (1, 20),
                dtype=torch.long,
            ),
        }

        self.model = Mock()

        self.model.to.return_value = self.model

        self.model.config = SimpleNamespace(
            num_labels=3,
            id2label={
                0: "contradiction",
                1: "entailment",
                2: "neutral",
            },
        )

        self.model.return_value = SimpleNamespace(
            logits=torch.tensor(
                [[0.1, 5.0, 0.2]]
            )
        )

        self.load_tokenizer.return_value = (
            self.tokenizer
        )

        self.load_model.return_value = self.model

        self.provider = LocalNLIProvider()

    def predict(self):

        return self.provider.predict(
            premise="The maximum upload size is 25 MB.",
            hypothesis="The upload limit is 25 MB.",
        )

    # 1. Provider cache

    def test_provider_cache(self):

        self.assertIs(
            get_nli_provider(),
            get_nli_provider(),
        )

    # 2. Lazy loading

    def test_lazy_loading(self):

        self.assertIsNone(self.provider._model)

        self.load_tokenizer.assert_not_called()
        self.load_model.assert_not_called()

    # 3. Model loaded only once

    def test_model_loaded_once(self):

        self.predict()
        self.predict()

        self.load_tokenizer.assert_called_once()
        self.load_model.assert_called_once()

        self.assertEqual(self.model.call_count, 2)

    # 4. Tokenizer revision pinning

    def test_tokenizer_loading_arguments(self):

        self.predict()

        self.load_tokenizer.assert_called_once_with(
            MODEL_NAME,
            revision=MODEL_REVISION,
            trust_remote_code=False,
        )

    # 5. Model loading security arguments

    def test_model_loading_arguments(self):

        self.predict()

        self.load_model.assert_called_once_with(
            MODEL_NAME,
            revision=MODEL_REVISION,
            trust_remote_code=False,
            use_safetensors=True,
        )

    # 6. CPU inference

    def test_cpu_device(self):

        self.predict()

        self.model.to.assert_called_once_with(
            "cpu"
        )

    # 7. Evaluation mode

    def test_evaluation_mode(self):

        self.predict()

        self.model.eval.assert_called_once()

    # 8. Inference mode

    def test_inference_mode(self):

        def forward(**kwargs):

            self.assertTrue(
                torch.is_inference_mode_enabled()
            )

            self.assertFalse(
                torch.is_grad_enabled()
            )

            return SimpleNamespace(
                logits=torch.tensor(
                    [[0.1, 5.0, 0.2]]
                )
            )

        self.model.side_effect = forward

        self.predict()

        self.model.assert_called_once()

    # 9. Correct return schema

    def test_prediction_schema(self):

        result = self.predict()

        self.assertIsInstance(
            result,
            NLIPrediction,
        )

    # 10. Probability normalization

    def test_probability_sum(self):

        result = self.predict()

        total = (
            result.entailment
            + result.contradiction
            + result.neutral
        )

        self.assertAlmostEqual(
            total,
            1.0,
            places=6,
        )

    # 11. Correct softmax computation

    def test_softmax_probabilities(self):

        result = self.predict()

        expected = torch.softmax(
            torch.tensor([0.1, 5.0, 0.2]),
            dim=0,
        )

        self.assertAlmostEqual(
            result.contradiction,
            expected[0].item(),
            places=6,
        )

        self.assertAlmostEqual(
            result.entailment,
            expected[1].item(),
            places=6,
        )

        self.assertAlmostEqual(
            result.neutral,
            expected[2].item(),
            places=6,
        )

    # 12. Entailment prediction

    def test_entailment_prediction(self):

        result = self.predict()

        self.assertEqual(
            result.predicted_label,
            "entailment",
        )

    # 13. Contradiction prediction

    def test_contradiction_prediction(self):

        self.model.return_value = SimpleNamespace(
            logits=torch.tensor(
                [[5.0, 0.1, 0.2]]
            )
        )

        result = self.predict()

        self.assertEqual(
            result.predicted_label,
            "contradiction",
        )

    # 14. Neutral prediction

    def test_neutral_prediction(self):

        self.model.return_value = SimpleNamespace(
            logits=torch.tensor(
                [[0.1, 0.2, 5.0]]
            )
        )

        result = self.predict()

        self.assertEqual(
            result.predicted_label,
            "neutral",
        )

    # 15. Dynamic label mapping

    def test_dynamic_label_mapping(self):

        self.model.config.id2label = {
            0: "neutral",
            1: "contradiction",
            2: "entailment",
        }

        self.model.return_value = SimpleNamespace(
            logits=torch.tensor(
                [[0.1, 0.2, 5.0]]
            )
        )

        result = self.predict()

        self.assertEqual(
            result.predicted_label,
            "entailment",
        )

    # 16. Invalid label mapping

    def test_invalid_label_mapping(self):

        self.model.config.id2label = {
            0: "LABEL_0",
            1: "LABEL_1",
            2: "LABEL_2",
        }

        with self.assertRaises(NLIProviderError):

            self.predict()

        self.model.assert_not_called()

        self.assertIsNone(self.provider._model)

    # 17. Invalid number of labels

    def test_invalid_label_count(self):

        self.model.config.num_labels = 2

        with self.assertRaises(NLIProviderError):

            self.predict()

        self.model.assert_not_called()

    # 18. Empty premise

    def test_empty_premise(self):

        with self.assertRaises(NLIInputError):

            self.provider.predict(
                "",
                "Valid claim",
            )

        self.load_model.assert_not_called()

    # 19. Empty hypothesis

    def test_empty_hypothesis(self):

        with self.assertRaises(NLIInputError):

            self.provider.predict(
                "Valid evidence",
                "",
            )

        self.load_model.assert_not_called()

    # 20. Whitespace input

    def test_whitespace_input(self):

        for premise, hypothesis in [
            ("   ", "Valid claim"),
            ("Valid evidence", "\n\t"),
        ]:

            with self.subTest(
                premise=premise,
                hypothesis=hypothesis,
            ):

                with self.assertRaises(NLIInputError):

                    self.provider.predict(
                        premise,
                        hypothesis,
                    )

        self.load_model.assert_not_called()

    # 21. Invalid input types

    def test_invalid_input_types(self):

        cases = [
            (None, "Claim"),
            (123, "Claim"),
            ([], "Claim"),
            ("Evidence", None),
            ("Evidence", 123),
            ("Evidence", {}),
        ]

        for premise, hypothesis in cases:

            with self.subTest(
                premise=premise,
                hypothesis=hypothesis,
            ):

                with self.assertRaises(NLIInputError):

                    self.provider.predict(
                        premise,
                        hypothesis,
                    )

        self.load_model.assert_not_called()

    # 22. Premise and hypothesis ordering

    def test_tokenizer_arguments(self):

        self.predict()

        self.tokenizer.assert_called_once_with(
            "The maximum upload size is 25 MB.",
            "The upload limit is 25 MB.",
            return_tensors="pt",
            truncation=False,
        )

    # 23. Exactly 512 tokens

    def test_exact_token_limit(self):

        self.tokenizer.return_value = {
            "input_ids": torch.ones(
                (1, 512),
                dtype=torch.long,
            )
        }

        result = self.predict()

        self.assertIsInstance(
            result,
            NLIPrediction,
        )

        self.model.assert_called_once()

    # 24. Above 512 tokens

    def test_exceeded_token_limit(self):

        self.tokenizer.return_value = {
            "input_ids": torch.ones(
                (1, 513),
                dtype=torch.long,
            )
        }

        with self.assertRaises(NLIInputError):

            self.predict()

        self.model.assert_not_called()

    # 25. Respect smaller tokenizer limit

    def test_smaller_tokenizer_limit(self):

        self.tokenizer.model_max_length = 128

        self.tokenizer.return_value = {
            "input_ids": torch.ones(
                (1, 129),
                dtype=torch.long,
            )
        }

        with self.assertRaises(NLIInputError):

            self.predict()

        self.model.assert_not_called()

    # 26. Invalid logits shape

    def test_invalid_logits_shape(self):

        for shape in [
            (1, 2),
            (1, 4),
            (2, 3),
            (3,),
        ]:

            with self.subTest(shape=shape):

                self.model.return_value = (
                    SimpleNamespace(
                        logits=torch.zeros(shape)
                    )
                )

                with self.assertRaises(NLIProviderError):

                    self.predict()

    # 27. NaN logits

    def test_nan_logits(self):

        self.model.return_value = SimpleNamespace(
            logits=torch.tensor(
                [[float("nan"), 1.0, 2.0]]
            )
        )

        with self.assertRaises(NLIProviderError):

            self.predict()

    # 28. Infinite logits

    def test_infinite_logits(self):

        for value in [
            float("inf"),
            float("-inf"),
        ]:

            with self.subTest(value=value):

                self.model.return_value = (
                    SimpleNamespace(
                        logits=torch.tensor(
                            [[value, 1.0, 2.0]]
                        )
                    )
                )

                with self.assertRaises(NLIProviderError):

                    self.predict()

    # 29. Model loading failure

    def test_model_loading_failure(self):

        self.load_model.side_effect = RuntimeError(
            "Internal model loading failure"
        )

        with self.assertRaisesRegex(
            NLIProviderError,
            "Unable to load NLI model",
        ):

            self.predict()

        self.assertIsNone(self.provider._model)

    # 30. Inference failure

    def test_inference_failure(self):

        self.model.side_effect = RuntimeError(
            "Internal inference failure"
        )

        with self.assertRaisesRegex(
            NLIProviderError,
            "NLI inference failed",
        ):

            self.predict()


if __name__ == "__main__":
    unittest.main()
