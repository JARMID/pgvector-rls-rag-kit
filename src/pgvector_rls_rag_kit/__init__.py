"""Multi-tenant RAG toolkit backed by PostgreSQL pgvector and FORCE RLS."""

from .app import create_app
from .embeddings import AzureOpenAIEmbedder, DeterministicHashEmbedder, EmbeddingProvider
from .repository import InMemoryRlsRepository, PostgresPgvectorRepository, RlsViolationError
from .security import (
    AuthenticatedTenant,
    AuthenticationError,
    AuthorizationError,
    SecurityPolicyError,
    TenantAuthRegistry,
    assert_parameterized_sql,
    inspect_and_sanitize_input,
    parse_tenant_uuid,
)

__all__ = [
    "AuthenticatedTenant",
    "AuthenticationError",
    "AuthorizationError",
    "AzureOpenAIEmbedder",
    "DeterministicHashEmbedder",
    "EmbeddingProvider",
    "InMemoryRlsRepository",
    "PostgresPgvectorRepository",
    "RlsViolationError",
    "SecurityPolicyError",
    "TenantAuthRegistry",
    "assert_parameterized_sql",
    "create_app",
    "inspect_and_sanitize_input",
    "parse_tenant_uuid",
]
