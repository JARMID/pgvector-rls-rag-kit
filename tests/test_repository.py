"""AST SQL safety checks plus PostgreSQL and in-memory RLS repository tests."""

import ast
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from pgvector_rls_rag_kit.embeddings import DeterministicHashEmbedder
from pgvector_rls_rag_kit.repository import (
    SQL_GET_DOCUMENT,
    SQL_INSERT_DOCUMENT,
    SQL_INSERT_EMBEDDING,
    SQL_LIST_DOCUMENTS,
    SQL_SEARCH_EMBEDDINGS,
    SQL_SET_TENANT,
    InMemoryRlsRepository,
    PostgresPgvectorRepository,
    RlsViolationError,
)
from pgvector_rls_rag_kit.security import DEFAULT_TENANT_A_ID, DEFAULT_TENANT_B_ID

REPO_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_PATH = REPO_ROOT / "src" / "pgvector_rls_rag_kit" / "repository.py"
TENANT_A = UUID(DEFAULT_TENANT_A_ID)
TENANT_B = UUID(DEFAULT_TENANT_B_ID)


def test_repository_ast_has_zero_dynamic_sql_strings() -> None:
    source = REPOSITORY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), (
            "f-strings are forbidden in repository.py to prevent SQL interpolation"
        )
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("SQL_"):
                    assert isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ), f"{target.id} must be a static string literal"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "execute":
                assert node.args, "cursor.execute must receive a SQL argument"
                sql_arg = node.args[0]
                assert isinstance(sql_arg, (ast.Name, ast.Constant)), (
                    "cursor.execute first argument must be a static SQL constant"
                )


def test_in_memory_rls_fails_closed_when_tenant_unset_or_mismatched() -> None:
    repo = InMemoryRlsRepository()
    embedder = DeterministicHashEmbedder(dimensions=8)
    vec = embedder.embed("PostgreSQL FORCE RLS policy notes")

    doc_a = repo.ingest_document(
        TENANT_A,
        title="Alpha Runbook",
        content="PostgreSQL FORCE RLS policy notes",
        metadata={"env": "staging"},
        embedding=vec,
    )
    assert doc_a.tenant_id == TENANT_A

    # Unset app.tenant_id returns zero rows on reads and rejects writes.
    assert repo.select_visible_documents() == []
    with pytest.raises(RlsViolationError):
        repo.insert_document_in_current_session(
            tenant_id=TENANT_A,
            title="Unscoped Write",
            content="Should fail closed",
            metadata={},
            embedding=vec,
        )

    # Empty string setting mirrors NULLIF('', '')::uuid -> NULL (fail closed).
    with repo.tenant_session(""):
        assert repo.select_visible_documents() == []

    # Malformed app.tenant_id raises RlsViolationError.
    with repo.tenant_session("not-a-uuid"):
        with pytest.raises(RlsViolationError):
            repo.select_visible_documents()

    # Cross-tenant INSERT violates RLS WITH CHECK.
    with repo.tenant_session(TENANT_A):
        with pytest.raises(RlsViolationError):
            repo.insert_document_in_current_session(
                tenant_id=TENANT_B,
                title="Cross Tenant Write",
                content="Should be blocked by WITH CHECK",
                metadata={},
                embedding=vec,
            )

    # Tenant B cannot list, get, or search Tenant A documents.
    assert repo.list_documents(TENANT_B) == []
    assert repo.get_document(TENANT_B, doc_a.doc_id) is None
    assert repo.search_documents(TENANT_B, vec, top_k=5, min_score=-1.0) == []


class _FakeCursor:
    def __init__(self, responses: list[Any], *, fail_on_call: int | None = None) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self._responses = list(responses)
        self._fail_on_call = fail_on_call
        self.closed = False
        self._current: Any = None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.executed.append((sql, params))
        if self._fail_on_call is not None and len(self.executed) == self._fail_on_call:
            raise RuntimeError("simulated database error")
        if self._responses:
            self._current = self._responses.pop(0)
        else:
            self._current = None

    def fetchone(self) -> Any:
        return self._current

    def fetchall(self) -> list[Any]:
        return list(self._current or [])

    def close(self) -> None:
        self.closed = True


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def test_postgres_repository_sets_local_tenant_and_uses_parameterized_sql() -> None:
    doc_id = uuid4()
    now = datetime.now(UTC)
    vec = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]

    # Ingest flow
    ingest_cursor = _FakeCursor(
        [
            None,
            (doc_id, TENANT_A, "Title A", "Body A", '{"team":"alpha"}', now),
            None,
        ]
    )
    ingest_conn = _FakeConnection(ingest_cursor)
    repo = PostgresPgvectorRepository(connection_factory=lambda: ingest_conn)
    assert repo.backend_name == "postgres"

    record = repo.ingest_document(
        TENANT_A,
        title="Title A",
        content="Body A",
        metadata={"team": "alpha"},
        embedding=vec,
    )
    assert record.doc_id == doc_id
    assert record.metadata == {"team": "alpha"}
    assert ingest_conn.committed is True
    assert ingest_conn.closed is True
    assert ingest_cursor.closed is True
    assert ingest_cursor.executed[0] == (SQL_SET_TENANT, (str(TENANT_A),))
    assert ingest_cursor.executed[1][0] == SQL_INSERT_DOCUMENT
    assert ingest_cursor.executed[2][0] == SQL_INSERT_EMBEDDING

    # List flow
    list_cursor = _FakeCursor([None, [(doc_id, TENANT_A, "Title A", "Body A", {}, now)]])
    list_conn = _FakeConnection(list_cursor)
    list_repo = PostgresPgvectorRepository(connection_factory=lambda: list_conn)
    listed = list_repo.list_documents(TENANT_A)
    assert len(listed) == 1
    assert list_cursor.executed[0] == (SQL_SET_TENANT, (str(TENANT_A),))
    assert list_cursor.executed[1] == (SQL_LIST_DOCUMENTS, (str(TENANT_A),))

    # Get flow (not found returns None)
    get_cursor = _FakeCursor([None, None])
    get_conn = _FakeConnection(get_cursor)
    get_repo = PostgresPgvectorRepository(connection_factory=lambda: get_conn)
    assert get_repo.get_document(TENANT_A, doc_id) is None
    assert get_cursor.executed[1] == (SQL_GET_DOCUMENT, (str(doc_id), str(TENANT_A)))

    # Search flow
    search_cursor = _FakeCursor(
        [None, [(doc_id, TENANT_A, "Title A", "Body A", 0.9123456, {"team": "alpha"})]]
    )
    search_conn = _FakeConnection(search_cursor)
    search_repo = PostgresPgvectorRepository(connection_factory=lambda: search_conn)
    hits = search_repo.search_documents(TENANT_A, vec, top_k=3, min_score=0.2)
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.912346)
    assert search_cursor.executed[0] == (SQL_SET_TENANT, (str(TENANT_A),))
    assert search_cursor.executed[1][0] == SQL_SEARCH_EMBEDDINGS


def test_postgres_repository_rolls_back_on_error_and_validates_init() -> None:
    with pytest.raises(ValueError):
        PostgresPgvectorRepository()

    failing_cursor = _FakeCursor([], fail_on_call=2)
    failing_conn = _FakeConnection(failing_cursor)
    repo = PostgresPgvectorRepository(connection_factory=lambda: failing_conn)
    with pytest.raises(RuntimeError):
        repo.list_documents(TENANT_A)
    assert failing_conn.rolled_back is True
    assert failing_conn.committed is False
    assert failing_conn.closed is True

    empty_insert_cursor = _FakeCursor([None, None])
    empty_insert_conn = _FakeConnection(empty_insert_cursor)
    empty_repo = PostgresPgvectorRepository(connection_factory=lambda: empty_insert_conn)
    with pytest.raises(RlsViolationError):
        empty_repo.ingest_document(
            TENANT_A,
            title="No Row",
            content="Blocked",
            metadata={},
            embedding=[0.5, 0.5],
        )
    assert empty_insert_conn.rolled_back is True
