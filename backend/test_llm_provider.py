import unittest

from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from pydantic import SecretStr

from app.services.llm_provider import (
    OpenAICompatibleProvider,
    get_llm_provider,
    LLMConfigurationError,
    LLMResponseError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
)

from openai import (
    AuthenticationError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
)

SERVICE = "app.services.llm_provider"


class TestLLMProvider(unittest.TestCase):

    def setUp(self):

        get_llm_provider.cache_clear()

        self.addCleanup(
            get_llm_provider.cache_clear
        )

        client_patch = patch(f"{SERVICE}.OpenAI")

        self.client_class = client_patch.start()

        self.addCleanup(client_patch.stop)

        self.client = self.client_class.return_value

        self.create = (
            self.client.chat.completions.create
        )

    def make_provider(self, **overrides):

        arguments = {
            "api_key": "test-api-key",
            "model": "test-model",
        }

        arguments.update(overrides)

        return OpenAICompatibleProvider(**arguments)

    def make_response(
        self,
        content="Test answer",
        finish_reason="stop",
    ):

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    message=SimpleNamespace(
                        content=content
                    ),
                )
            ]
        )

    def test_missing_api_key(self):

        for key in ["", " ", None]:

            with self.subTest(key=key):

                with self.assertRaises(
                    LLMConfigurationError
                ):
                    self.make_provider(api_key=key)

        self.client_class.assert_not_called()

    def test_missing_model(self):

        for model in ["", " ", None]:

            with self.subTest(model=model):

                with self.assertRaises(
                    LLMConfigurationError
                ):
                    self.make_provider(model=model)

        self.client_class.assert_not_called()

    def test_successful_generation(self):

        self.create.return_value = (
            self.make_response("  Valid answer  ")
        )

        provider = self.make_provider()

        result = provider.generate(
            "System instruction",
            "User question",
        )

        self.assertEqual(result, "Valid answer")

    def test_request_parameters(self):

        self.create.return_value = (
            self.make_response()
        )

        provider = self.make_provider()

        provider.generate(
            "System instruction",
            "User question",
        )

        arguments = self.create.call_args.kwargs

        self.assertEqual(
            arguments["model"],
            "test-model",
        )

        self.assertEqual(
            arguments["messages"],
            [
                {
                    "role": "system",
                    "content": "System instruction",
                },
                {
                    "role": "user",
                    "content": "User question",
                },
            ],
        )

        self.assertIn(
            "max_completion_tokens",
            arguments,
        )

    def test_invalid_system_prompt(self):

        provider = self.make_provider()

        for prompt in ["", " ", None, 123]:

            with self.subTest(prompt=prompt):

                with self.assertRaises(ValueError):

                    provider.generate(
                        prompt,
                        "Question",
                    )

        self.create.assert_not_called()

    def test_invalid_user_prompt(self):

        provider = self.make_provider()

        for prompt in ["", " ", None, 123]:

            with self.subTest(prompt=prompt):

                with self.assertRaises(ValueError):

                    provider.generate(
                        "Instruction",
                        prompt,
                    )

        self.create.assert_not_called()

    def test_empty_choices(self):

        self.create.return_value = (
            SimpleNamespace(choices=[])
        )

        with self.assertRaises(LLMResponseError):

            self.make_provider().generate(
                "Instruction",
                "Question",
            )

    def test_empty_content(self):

        provider = self.make_provider()

        for content in ["", " ", None]:

            with self.subTest(content=content):

                self.create.return_value = (
                    self.make_response(content)
                )

                with self.assertRaises(
                    LLMResponseError
                ):
                    provider.generate(
                        "Instruction",
                        "Question",
                    )

    def test_incomplete_response(self):

        provider = self.make_provider()

        for reason in [
            "length",
            "content_filter",
            "tool_calls",
            None,
        ]:

            with self.subTest(reason=reason):

                self.create.return_value = (
                    self.make_response(
                        finish_reason=reason
                    )
                )

                with self.assertRaises(
                    LLMResponseError
                ):
                    provider.generate(
                        "Instruction",
                        "Question",
                    )

    def test_gemini_provider_configuration(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_PROVIDER = "gemini"

            config.LLM_MODEL = "gemini-test-model"

            config.GEMINI_API_KEY = SecretStr(
                "gemini-test-key"
            )

            config.LLM_TIMEOUT_SECONDS = 60.0

            config.LLM_MAX_RETRIES = 2

            provider = get_llm_provider()

            self.assertEqual(
                provider.model,
                "gemini-test-model",
            )

            self.client_class.assert_called_once_with(
                api_key="gemini-test-key",
                timeout=60.0,
                max_retries=2,
                base_url=(
                    "https://generativelanguage.googleapis.com/"
                    "v1beta/openai/"
                ),
            )

    def test_openai_provider_configuration(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_PROVIDER = "openai"

            config.LLM_MODEL = "openai-test-model"

            config.OPENAI_API_KEY = SecretStr(
                "openai-test-key"
            )

            config.LLM_TIMEOUT_SECONDS = 60.0

            config.LLM_MAX_RETRIES = 2

            provider = get_llm_provider()

            self.assertEqual(
                provider.model,
                "openai-test-model",
            )

            self.client_class.assert_called_once_with(
                api_key="openai-test-key",
                timeout=60.0,
                max_retries=2,
            )

    def test_provider_cache(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_PROVIDER = "gemini"

            config.LLM_MODEL = "test-model"

            config.GEMINI_API_KEY = SecretStr(
                "test-key"
            )

            first = get_llm_provider()

            second = get_llm_provider()

            self.assertIs(first, second)

            self.client_class.assert_called_once()

    def test_missing_provider_model(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_MODEL = None

            with self.assertRaises(
                LLMConfigurationError
            ):
                get_llm_provider()

            self.client_class.assert_not_called()

    def test_missing_provider_api_key(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_PROVIDER = "gemini"

            config.LLM_MODEL = "test-model"

            config.GEMINI_API_KEY = None

            with self.assertRaises(
                LLMConfigurationError
            ):
                get_llm_provider()

            self.client_class.assert_not_called()

    def test_unsupported_provider(self):

        with patch(f"{SERVICE}.settings") as config:

            config.LLM_PROVIDER = "unsupported"

            config.LLM_MODEL = "test-model"

            with self.assertRaises(
                LLMConfigurationError
            ):
                get_llm_provider()

    def test_authentication_error(self):

        self.create.side_effect = (
            AuthenticationError(
                "Sensitive provider error",
                response=MagicMock(),
                body=None,
            )
        )

        with self.assertRaises(
            LLMAuthenticationError
        ) as context:

            self.make_provider().generate(
                "Instruction",
                "Question",
            )

        self.assertNotIn(
            "Sensitive",
            str(context.exception),
        )

    def test_rate_limit_error(self):

        self.create.side_effect = RateLimitError(
            "Quota exceeded",
            response=MagicMock(),
            body=None,
        )

        with self.assertRaises(LLMRateLimitError):

            self.make_provider().generate(
                "Instruction",
                "Question",
            )

    def test_timeout_error(self):

        self.create.side_effect = APITimeoutError(
            request=MagicMock()
        )

        with self.assertRaises(LLMTimeoutError):

            self.make_provider().generate(
                "Instruction",
                "Question",
            )

    def test_connection_error(self):

        self.create.side_effect = (
            APIConnectionError(
                request=MagicMock()
            )
        )

        with self.assertRaises(LLMConnectionError):

            self.make_provider().generate(
                "Instruction",
                "Question",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)