"""Pydantic request and response schemas for the multi-tenant RAG API."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service liveness and security posture payload."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    backend: Literal["postgres", "memory"]
    rls_enforced: bool = True
    embedding_provider: str
    embedding_dimensions: int


class DocumentCreateRequest(BaseModel):
    """Tenant-scoped document ingestion payload."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Canonical stored document record."""

    model_config = ConfigDict(frozen=True)

    doc_id: UUID
    tenant_id: UUID
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated or full tenant document listing."""

    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    count: int
    items: list[DocumentRecord]


class SearchRequest(BaseModel):
    """Tenant-scoped semantic vector search request."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=-1.0, ge=-1.0, le=1.0)


class SearchMatch(BaseModel):
    """Single semantic search hit constrained to the active tenant."""

    model_config = ConfigDict(frozen=True)

    doc_id: UUID
    tenant_id: UUID
    title: str
    snippet: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Semantic search output returned to the authenticated tenant."""

    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    query: str
    sanitized_query: str
    results: list[SearchMatch]
