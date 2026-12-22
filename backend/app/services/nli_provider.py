
from functools import lru_cache
from threading import Lock

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from app.schemas.verification import NLIPrediction


MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

MODEL_REVISION = (
    "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
)

MAX_SEQUENCE_LENGTH = 512

REQUIRED_LABELS = {
    "entailment",
    "contradiction",
    "neutral",
}


class NLIProviderError(RuntimeError):
    pass


class NLIInputError(ValueError):
    pass


class LocalNLIProvider:

    def __init__(self):

        self._tokenizer = None
        self._model = None
        self._label_to_id = None

        self._load_lock = Lock()
        self._inference_lock = Lock()

    def _load_model(self):

        if self._model is not None:
            return

        with self._load_lock:

            if self._model is not None:
                return

            try:

                tokenizer = AutoTokenizer.from_pretrained(
                    MODEL_NAME,
                    revision=MODEL_REVISION,
                    trust_remote_code=False,
                )

                model = (
                    AutoModelForSequenceClassification
                    .from_pretrained(
                        MODEL_NAME,
                        revision=MODEL_REVISION,
                        trust_remote_code=False,
                        use_safetensors=True,
                    )
                )

                model = model.to("cpu")
                model.eval()

                id_to_label = {
                    int(index): str(label).strip().lower()
                    for index, label
                    in model.config.id2label.items()
                }

                if (
                    model.config.num_labels != 3
                    or set(id_to_label) != {0, 1, 2}
                    or set(id_to_label.values())
                    != REQUIRED_LABELS
                ):

                    raise NLIProviderError(
                        "Invalid NLI model label mapping."
                    )

                label_to_id = {
                    label: index
                    for index, label
                    in id_to_label.items()
                }

                self._tokenizer = tokenizer
                self._label_to_id = label_to_id
                self._model = model

            except NLIProviderError:
                raise

            except Exception:

                raise NLIProviderError(
                    "Unable to load NLI model."
                ) from None

    @staticmethod
    def _validate_text(
        value: str,
        name: str,
    ) -> str:

        if not isinstance(value, str):

            raise NLIInputError(
                f"Invalid {name} type."
            )

        value = value.strip()

        if not value:

            raise NLIInputError(
                f"{name} cannot be empty."
            )

        return value

    def predict(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIPrediction:

        premise = self._validate_text(
            premise,
            "Premise",
        )

        hypothesis = self._validate_text(
            hypothesis,
            "Hypothesis",
        )

        self._load_model()

        try:

            with self._inference_lock:

                inputs = self._tokenizer(
                    premise,
                    hypothesis,
                    return_tensors="pt",
                    truncation=False,
                )

                token_count = (
                    inputs["input_ids"].shape[1]
                )

                token_limit = min(
                    MAX_SEQUENCE_LENGTH,
                    self._tokenizer.model_max_length,
                )

                if token_count > token_limit:

                    raise NLIInputError(
                        "NLI input exceeds token limit."
                    )

                with torch.inference_mode():

                    outputs = self._model(**inputs)

                    logits = outputs.logits

                    if tuple(logits.shape) != (1, 3):

                        raise NLIProviderError(
                            "Invalid NLI output shape."
                        )

                    if not torch.isfinite(logits).all().item():

                        raise NLIProviderError(
                            "Invalid NLI logits."
                        )

                    probabilities = torch.softmax(
                        logits.float(),
                        dim=-1,
                    )[0]

                    return NLIPrediction(
                        entailment=float(
                            probabilities[
                                self._label_to_id[
                                    "entailment"
                                ]
                            ].item()
                        ),
                        contradiction=float(
                            probabilities[
                                self._label_to_id[
                                    "contradiction"
                                ]
                            ].item()
                        ),
                        neutral=float(
                            probabilities[
                                self._label_to_id[
                                    "neutral"
                                ]
                            ].item()
                        ),
                    )

        except (NLIInputError, NLIProviderError):
            raise

        except Exception:

            raise NLIProviderError(
                "NLI inference failed."
            ) from None


@lru_cache(maxsize=1)
def get_nli_provider() -> LocalNLIProvider:

    return LocalNLIProvider()
