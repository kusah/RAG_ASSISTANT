from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    DATABASE_URL: str = "sqlite:///./rag.db"

    SECRET_KEY: str

    ALGORITHM: str = "HS256"

    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Document upload configuration

    MAX_UPLOAD_SIZE_MB: int = Field(default=25, gt=0)

    MAX_PDF_PAGES: int = Field(default=500, gt=0)

    UPLOAD_DIR: str = "app/uploads/pdfs"

    # LLM configuration

    LLM_PROVIDER: Literal[
        "gemini",
        "openai",
    ] = "gemini"

    LLM_MODEL: str | None = None

    GEMINI_API_KEY: SecretStr | None = None

    OPENAI_API_KEY: SecretStr | None = None

    LLM_TIMEOUT_SECONDS: float = Field(
        default=60.0,
        gt=0,
        le=300,
    )

    LLM_MAX_RETRIES: int = Field(
        default=2,
        ge=0,
        le=5,
    )

    LLM_MAX_OUTPUT_TOKENS: int = Field(
        default=2048,
        ge=128,
        le=8192,
    )

    # Evidence generation limits

    MAX_EVIDENCE_CHUNKS: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    MAX_EVIDENCE_CHARACTERS: int = Field(
        default=12000,
        ge=1000,
        le=50000,
    )

    @property
    def MAX_UPLOAD_SIZE_BYTES(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


settings = Settings()