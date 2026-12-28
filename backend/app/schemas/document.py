from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):

    id: int
    filename: str

    sha256_hash: str
    file_size: int
    mime_type: str

    page_count: int
    chunk_count: int

    processing_status: Literal[
        "pending",
        "processing",
        "completed",
        "failed",
    ]

    uploaded_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )

class DocumentListResponse(BaseModel):

    items: list[DocumentResponse] = Field(
        max_length=100,
    )

    limit: int = Field(ge=1, le=100)

    offset: int = Field(ge=0, le=100000)

    has_more: bool
