"""
Request and response schemas for the Parrotly API.

Defines validated inputs and outputs for RAG question answering.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Represent a user or assistant message."""

    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be empty.")
        return value


class AskRequest(BaseModel):
    """Represent a RAG question with optional conversation history."""

    query: str
    history: list[ChatMessage] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty.")
        return value


class AskResponse(BaseModel):
    """Represent a generated RAG answer."""

    answer: str
