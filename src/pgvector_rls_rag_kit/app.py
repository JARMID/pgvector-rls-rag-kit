"""FastAPI service exposing tenant-isolated RAG ingestion and vector search."""

import os
from collections.abc import Mapping
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .embeddings import EmbeddingProvider, build_embedder_from_env
from .models import (
    DocumentCreateRequest,
    DocumentListResponse,
    DocumentRecord,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from .repository import (
    InMemoryRlsRepository,
    PostgresPgvectorRepository,
    RagRepository,
    RlsViolationError,
)
from .security import (
    AuthenticatedTenant,
    AuthenticationError,
    AuthorizationError,
    SecurityPolicyError,
    TenantAuthRegistry,
    inspect_and_sanitize_input,
    sanitize_metadata,
)


def _build_repository_from_env(env: Mapping[str, str] | None = None) -> RagRepository:
    source = os.environ if env is None else env
    backend = source.get("RAG_BACKEND", "memory").strip().lower()
    if backend == "postgres":
        return PostgresPgvectorRepository(dsn=source.get("DATABASE_URL", ""))
    if backend == "memory":
        return InMemoryRlsRepository()
    raise ValueError("Unsupported RAG_BACKEND value; expected 'memory' or 'postgres'")


def create_app(
    *,
    repository: RagRepository | None = None,
    embedder: EmbeddingProvider | None = None,
    auth_registry: TenantAuthRegistry | None = None,
    env: Mapping[str, str] | None = None,
) -> FastAPI:
    """Construct a FastAPI application with fail-closed tenant authentication and RLS."""

    repo = repository if repository is not None else _build_repository_from_env(env)
    emb = embedder if embedder is not None else build_embedder_from_env(env)
    registry = auth_registry if auth_registry is not None else TenantAuthRegistry.from_env(env)

    application = FastAPI(
        title="pgvector-rls-rag-kit",
        version="0.1.0",
        description="Multi-tenant RAG API enforcing fail-closed PostgreSQL FORCE RLS.",
    )

    @application.exception_handler(AuthenticationError)
    async def handle_authentication_error(
        _request: Request,
        exc: AuthenticationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": str(exc), "error_code": "AUTHENTICATION_FAILED"},
        )

    @application.exception_handler(AuthorizationError)
    async def handle_authorization_error(
        _request: Request,
        exc: AuthorizationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": str(exc), "error_code": "TENANT_ACCESS_DENIED"},
        )

    @application.exception_handler(SecurityPolicyError)
    async def handle_security_policy_error(
        _request: Request,
        exc: SecurityPolicyError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "detail": str(exc),
                "error_code": exc.error_code,
                "matched_rules": list(exc.matched_rules),
            },
        )

    @application.exception_handler(RlsViolationError)
    async def handle_rls_violation(
        _request: Request,
        exc: RlsViolationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": str(exc), "error_code": "RLS_POLICY_VIOLATION"},
        )

    def require_tenant(
        authorization: Annotated[str | None, Header(alias="Authorization")] = None,
        x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
    ) -> AuthenticatedTenant:
        return registry.authenticate(authorization, x_tenant_id)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            backend=repo.backend_name,
            rls_enforced=True,
            embedding_provider=emb.provider_name,
            embedding_dimensions=emb.dimensions,
        )

    @application.post(
        "/v1/documents",
        response_model=DocumentRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def ingest_document(
        payload: DocumentCreateRequest,
        tenant: Annotated[AuthenticatedTenant, Depends(require_tenant)],
    ) -> DocumentRecord:
        clean_title = inspect_and_sanitize_input(payload.title, field_name="title").sanitized
        clean_content = inspect_and_sanitize_input(
            payload.content,
            field_name="content",
        ).sanitized
        clean_metadata = sanitize_metadata(payload.metadata)
        vector = emb.embed(f"{clean_title}\n{clean_content}")
        return repo.ingest_document(
            tenant.tenant_id,
            title=clean_title,
            content=clean_content,
            metadata=clean_metadata,
            embedding=vector,
        )

    @application.get("/v1/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        tenant: Annotated[AuthenticatedTenant, Depends(require_tenant)],
    ) -> DocumentListResponse:
        items = repo.list_documents(tenant.tenant_id)
        return DocumentListResponse(
            tenant_id=tenant.tenant_id,
            count=len(items),
            items=items,
        )

    @application.get("/v1/documents/{doc_id}", response_model=DocumentRecord, tags=["documents"])
    def get_document(
        doc_id: UUID,
        tenant: Annotated[AuthenticatedTenant, Depends(require_tenant)],
    ) -> DocumentRecord:
        record = repo.get_document(tenant.tenant_id, doc_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )
        return record

    @application.post("/v1/search", response_model=SearchResponse, tags=["search"])
    def search_documents(
        payload: SearchRequest,
        tenant: Annotated[AuthenticatedTenant, Depends(require_tenant)],
    ) -> SearchResponse:
        sanitized = inspect_and_sanitize_input(payload.query, field_name="query").sanitized
        query_vector = emb.embed(sanitized)
        matches = repo.search_documents(
            tenant.tenant_id,
            query_vector,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
        return SearchResponse(
            tenant_id=tenant.tenant_id,
            query=payload.query,
            sanitized_query=sanitized,
            results=matches,
        )

    return application


app = create_app()
