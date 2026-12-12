from functools import lru_cache
from typing import Protocol

from openai import (
    OpenAI,
    APIError,
    APITimeoutError,
    APIConnectionError,
    AuthenticationError,
    RateLimitError,
)

from app.config import settings


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMAuthenticationError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMConnectionError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


class LLMProvider(Protocol):

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        ...


class OpenAICompatibleProvider:

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ):

        if not isinstance(api_key, str) or not api_key.strip():
            raise LLMConfigurationError(
                "LLM API key is not configured."
            )

        if not isinstance(model, str) or not model.strip():
            raise LLMConfigurationError(
                "LLM model is not configured."
            )

        self.model = model.strip()

        options = {
            "api_key": api_key.strip(),
            "timeout": settings.LLM_TIMEOUT_SECONDS,
            "max_retries": settings.LLM_MAX_RETRIES,
        }

        if base_url is not None:
            options["base_url"] = base_url

        self.client = OpenAI(**options)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        if (
            not isinstance(system_prompt, str)
            or not system_prompt.strip()
        ):
            raise ValueError(
                "System prompt cannot be empty."
            )

        if (
            not isinstance(user_prompt, str)
            or not user_prompt.strip()
        ):
            raise ValueError(
                "User prompt cannot be empty."
            )

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                max_completion_tokens=(
                    settings.LLM_MAX_OUTPUT_TOKENS
                ),
            )

        except AuthenticationError:
            raise LLMAuthenticationError(
                "LLM authentication failed."
            ) from None

        except RateLimitError:
            raise LLMRateLimitError(
                "LLM rate limit or quota exceeded."
            ) from None

        except APITimeoutError:
            raise LLMTimeoutError(
                "LLM request timed out."
            ) from None

        except APIConnectionError:
            raise LLMConnectionError(
                "Unable to connect to the LLM provider."
            ) from None

        except APIError:
            raise LLMResponseError(
                "LLM provider request failed."
            ) from None

        if not response.choices:
            raise LLMResponseError(
                "LLM returned no response choices."
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMResponseError(
                "LLM response did not complete normally."
            )

        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "LLM returned an empty response."
            )

        return content.strip()


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:

    provider = settings.LLM_PROVIDER

    model = settings.LLM_MODEL

    if not model or not model.strip():
        raise LLMConfigurationError(
            "LLM_MODEL must be configured."
        )

    if provider == "gemini":

        key = settings.GEMINI_API_KEY

        return OpenAICompatibleProvider(
            api_key=key.get_secret_value() if key else "",
            model=model,
            base_url=(
                "https://generativelanguage.googleapis.com/"
                "v1beta/openai/"
            ),
        )

    if provider == "openai":

        key = settings.OPENAI_API_KEY

        return OpenAICompatibleProvider(
            api_key=key.get_secret_value() if key else "",
            model=model,
        )

    raise LLMConfigurationError(
        "Unsupported LLM provider."
    )