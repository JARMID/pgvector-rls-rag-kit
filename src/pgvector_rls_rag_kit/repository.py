"""PostgreSQL pgvector repository and fail-closed in-memory RLS mirror."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from .embeddings import cosine_similarity
from .models import DocumentRecord, SearchMatch
from .security import assert_parameterized_sql, format_pgvector_literal, parse_tenant_uuid

SQL_SET_TENANT = "SELECT set_config('app.tenant_id', %s, true)"

SQL_INSERT_DOCUMENT = (
    "INSERT INTO documents (tenant_id, title, content, metadata) "
    "VALUES (%s::uuid, %s, %s, %s::jsonb) "
    "RETURNING doc_id, tenant_id, title, content, metadata, created_at"
)

SQL_INSERT_EMBEDDING = (
    "INSERT INTO embeddings (tenant_id, doc_id, chunk_index, chunk_text, embedding) "
    "VALUES (%s::uuid, %s::uuid, %s, %s, %s::vector)"
)

SQL_LIST_DOCUMENTS = (
    "SELECT doc_id, tenant_id, title, content, metadata, created_at "
    "FROM documents "
    "WHERE tenant_id = %s::uuid "
    "ORDER BY created_at DESC, doc_id ASC"
)

SQL_GET_DOCUMENT = (
    "SELECT doc_id, tenant_id, title, content, metadata, created_at "
    "FROM documents "
    "WHERE doc_id = %s::uuid AND tenant_id = %s::uuid"
)

SQL_SEARCH_EMBEDDINGS = (
    "SELECT d.doc_id, d.tenant_id, d.title, e.chunk_text, "
    "1 - (e.embedding <=> %s::vector) AS similarity_score, d.metadata "
    "FROM embeddings AS e "
    "INNER JOIN documents AS d "
    "ON d.doc_id = e.doc_id AND d.tenant_id = e.tenant_id "
    "WHERE e.tenant_id = %s::uuid "
    "AND (1 - (e.embedding <=> %s::vector)) >= %s "
    "ORDER BY e.embedding <=> %s::vector ASC "
    "LIMIT %s"
)


class RlsViolationError(Exception):
    """Raised when an operation violates fail-closed tenant RLS invariants."""


class RagRepository(Protocol):
    """Shared contract implemented by PostgreSQL and in-memory RLS repositories."""

    @property
    def backend_name(self) -> Literal["postgres", "memory"]: ...

    def ingest_document(
        self,
        tenant_id: UUID,
        *,
        title: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float],
    ) -> DocumentRecord: ...

    def list_documents(self, tenant_id: UUID) -> list[DocumentRecord]: ...

    def get_document(self, tenant_id: UUID, doc_id: UUID) -> DocumentRecord | None: ...

    def search_documents(
        self,
        tenant_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = -1.0,
    ) -> list[SearchMatch]: ...


def _decode_metadata(raw_metadata: Any) -> dict[str, Any]:
    if isinstance(raw_metadata, dict):
        return dict(raw_metadata)
    if isinstance(raw_metadata, str):
        parsed = json.loads(raw_metadata)
        if isinstance(parsed, dict):
            return parsed
    return {}


def _row_to_document(row: tuple[Any, ...]) -> DocumentRecord:
    doc_id, tenant_id, title, content, metadata, created_at = row
    parsed_doc_id = doc_id if isinstance(doc_id, UUID) else UUID(str(doc_id))
    parsed_tenant_id = tenant_id if isinstance(tenant_id, UUID) else UUID(str(tenant_id))
    parsed_created = (
        created_at if isinstance(created_at, datetime) else datetime.fromisoformat(str(created_at))
    )
    return DocumentRecord(
        doc_id=parsed_doc_id,
        tenant_id=parsed_tenant_id,
        title=str(title),
        content=str(content),
        metadata=_decode_metadata(metadata),
        created_at=parsed_created,
    )


class PostgresPgvectorRepository:
    """Production PostgreSQL + pgvector repository with per-transaction RLS binding."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        if connection_factory is None and (dsn is None or not dsn.strip()):
            raise ValueError("Provide either dsn or connection_factory")
        self._dsn = dsn.strip() if dsn is not None else None
        self._connection_factory = connection_factory

    @property
    def backend_name(self) -> Literal["postgres", "memory"]:
        return "postgres"

    def _open_connection(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory()
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PostgreSQL mode; install with pip install -e .[postgres]"
            ) from exc
        return psycopg.connect(self._dsn)

    @contextmanager
    def _tenant_cursor(self, tenant_id: UUID) -> Iterator[tuple[Any, UUID]]:
        valid_tenant = parse_tenant_uuid(tenant_id)
        conn = self._open_connection()
        cursor = conn.cursor()
        try:
            set_params = (str(valid_tenant),)
            assert_parameterized_sql(SQL_SET_TENANT, set_params)
            cursor.execute(SQL_SET_TENANT, set_params)
            yield cursor, valid_tenant
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
            conn.close()

    def ingest_document(
        self,
        tenant_id: UUID,
        *,
        title: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float],
    ) -> DocumentRecord:
        vector_param = format_pgvector_literal(embedding)
        metadata_json = json.dumps(metadata, sort_keys=True)
        with self._tenant_cursor(tenant_id) as (cursor, valid_tenant):
            doc_params = (str(valid_tenant), title, content, metadata_json)
            assert_parameterized_sql(SQL_INSERT_DOCUMENT, doc_params)
            cursor.execute(SQL_INSERT_DOCUMENT, doc_params)
            row = cursor.fetchone()
            if row is None:
                raise RlsViolationError("Document insert returned no row under active RLS policy")
            record = _row_to_document(row)

            emb_params = (str(valid_tenant), str(record.doc_id), 0, content, vector_param)
            assert_parameterized_sql(SQL_INSERT_EMBEDDING, emb_params)
            cursor.execute(SQL_INSERT_EMBEDDING, emb_params)
            return record

    def list_documents(self, tenant_id: UUID) -> list[DocumentRecord]:
        with self._tenant_cursor(tenant_id) as (cursor, valid_tenant):
            params = (str(valid_tenant),)
            assert_parameterized_sql(SQL_LIST_DOCUMENTS, params)
            cursor.execute(SQL_LIST_DOCUMENTS, params)
            return [_row_to_document(row) for row in cursor.fetchall()]

    def get_document(self, tenant_id: UUID, doc_id: UUID) -> DocumentRecord | None:
        with self._tenant_cursor(tenant_id) as (cursor, valid_tenant):
            params = (str(doc_id), str(valid_tenant))
            assert_parameterized_sql(SQL_GET_DOCUMENT, params)
            cursor.execute(SQL_GET_DOCUMENT, params)
            row = cursor.fetchone()
            return None if row is None else _row_to_document(row)

    def search_documents(
        self,
        tenant_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = -1.0,
    ) -> list[SearchMatch]:
        vector_param = format_pgvector_literal(query_embedding)
        with self._tenant_cursor(tenant_id) as (cursor, valid_tenant):
            params = (
                vector_param,
                str(valid_tenant),
                vector_param,
                float(min_score),
                vector_param,
                int(top_k),
            )
            assert_parameterized_sql(SQL_SEARCH_EMBEDDINGS, params)
            cursor.execute(SQL_SEARCH_EMBEDDINGS, params)
            matches: list[SearchMatch] = []
            for row in cursor.fetchall():
                doc_id, row_tenant_id, title, chunk_text, score, metadata = row
                matches.append(
                    SearchMatch(
                        doc_id=doc_id if isinstance(doc_id, UUID) else UUID(str(doc_id)),
                        tenant_id=(
                            row_tenant_id
                            if isinstance(row_tenant_id, UUID)
                            else UUID(str(row_tenant_id))
                        ),
                        title=str(title),
                        snippet=str(chunk_text)[:240],
                        score=round(float(score), 6),
                        metadata=_decode_metadata(metadata),
                    )
                )
            return matches


@dataclass(frozen=True)
class _StoredEmbedding:
    """In-memory mirror of a row inside the embeddings table."""

    tenant_id: UUID
    doc_id: UUID
    chunk_text: str
    embedding: tuple[float, ...]


class InMemoryRlsRepository:
    """In-memory mirror enforcing PostgreSQL FORCE RLS session semantics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._documents: list[DocumentRecord] = []
        self._embeddings: list[_StoredEmbedding] = []
        self._session_tenant_id: ContextVar[str | None] = ContextVar(
            "app_tenant_id",
            default=None,
        )

    @property
    def backend_name(self) -> Literal["postgres", "memory"]:
        return "memory"

    @contextmanager
    def tenant_session(self, raw_tenant_id: str | UUID | None) -> Iterator[None]:
        """Mirror SELECT set_config('app.tenant_id', value, true) with local reset."""

        value = None if raw_tenant_id is None else str(raw_tenant_id)
        token = self._session_tenant_id.set(value)
        try:
            yield
        finally:
            self._session_tenant_id.reset(token)

    def _active_rls_tenant(self) -> UUID | None:
        """Mirror NULLIF(current_setting('app.tenant_id', true), '')::uuid."""

        raw_setting = self._session_tenant_id.get()
        if raw_setting is None or raw_setting == "":
            return None
        try:
            return parse_tenant_uuid(raw_setting)
        except ValueError as exc:
            raise RlsViolationError("Invalid app.tenant_id session setting") from exc

    def _enforce_write_check(self, row_tenant_id: UUID) -> None:
        """Mirror PostgreSQL RLS WITH CHECK predicate on INSERT."""

        active_tenant = self._active_rls_tenant()
        if active_tenant is None:
            raise RlsViolationError("Write rejected: app.tenant_id is unset")
        if row_tenant_id != active_tenant:
            raise RlsViolationError("Write rejected: row tenant_id violates RLS WITH CHECK")

    def select_visible_documents(self) -> list[DocumentRecord]:
        """Read documents using only the current app.tenant_id session context."""

        active_tenant = self._active_rls_tenant()
        if active_tenant is None:
            return []
        with self._lock:
            visible = [doc for doc in self._documents if doc.tenant_id == active_tenant]
        return sorted(visible, key=lambda item: (item.created_at, str(item.doc_id)), reverse=True)

    def insert_document_in_current_session(
        self,
        *,
        tenant_id: UUID,
        title: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float],
    ) -> DocumentRecord:
        """Insert a document relying on the currently bound app.tenant_id session."""

        valid_tenant = parse_tenant_uuid(tenant_id)
        format_pgvector_literal(embedding)
        self._enforce_write_check(valid_tenant)
        record = DocumentRecord(
            doc_id=uuid4(),
            tenant_id=valid_tenant,
            title=title,
            content=content,
            metadata=dict(metadata),
            created_at=datetime.now(UTC),
        )
        stored_embedding = _StoredEmbedding(
            tenant_id=valid_tenant,
            doc_id=record.doc_id,
            chunk_text=content,
            embedding=tuple(float(val) for val in embedding),
        )
        with self._lock:
            self._documents.append(record)
            self._embeddings.append(stored_embedding)
        return record

    def ingest_document(
        self,
        tenant_id: UUID,
        *,
        title: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float],
    ) -> DocumentRecord:
        valid_tenant = parse_tenant_uuid(tenant_id)
        with self.tenant_session(valid_tenant):
            return self.insert_document_in_current_session(
                tenant_id=valid_tenant,
                title=title,
                content=content,
                metadata=metadata,
                embedding=embedding,
            )

    def list_documents(self, tenant_id: UUID) -> list[DocumentRecord]:
        valid_tenant = parse_tenant_uuid(tenant_id)
        with self.tenant_session(valid_tenant):
            return self.select_visible_documents()

    def get_document(self, tenant_id: UUID, doc_id: UUID) -> DocumentRecord | None:
        valid_tenant = parse_tenant_uuid(tenant_id)
        with self.tenant_session(valid_tenant):
            for doc in self.select_visible_documents():
                if doc.doc_id == doc_id:
                    return doc
            return None

    def search_documents(
        self,
        tenant_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = -1.0,
    ) -> list[SearchMatch]:
        valid_tenant = parse_tenant_uuid(tenant_id)
        format_pgvector_literal(query_embedding)
        with self.tenant_session(valid_tenant):
            active_tenant = self._active_rls_tenant()
            if active_tenant is None:
                return []
            with self._lock:
                docs_by_id = {
                    doc.doc_id: doc for doc in self._documents if doc.tenant_id == active_tenant
                }
                visible_embeddings = [
                    emb for emb in self._embeddings if emb.tenant_id == active_tenant
                ]

            scored: list[SearchMatch] = []
            for emb in visible_embeddings:
                doc = docs_by_id.get(emb.doc_id)
                if doc is None:
                    continue
                score = round(cosine_similarity(query_embedding, emb.embedding), 6)
                if score >= min_score:
                    scored.append(
                        SearchMatch(
                            doc_id=doc.doc_id,
                            tenant_id=doc.tenant_id,
                            title=doc.title,
                            snippet=emb.chunk_text[:240],
                            score=score,
                            metadata=dict(doc.metadata),
                        )
                    )
            scored.sort(key=lambda item: (-item.score, str(item.doc_id)))
            return scored[:top_k]
