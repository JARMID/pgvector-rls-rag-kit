# pgvector-rls-rag-kit

![pgvector FORCE RLS Demo](docs/demo_pgvector_rls.gif)

Multi-tenant Retrieval-Augmented Generation (RAG) reference API built with FastAPI, PostgreSQL `pgvector`, fail-closed `FORCE ROW LEVEL SECURITY`, and an automated Postman v12 / Newman security suite.

Every tenant request binds a verified bearer credential to a single tenant UUID, scans untrusted text for SQL and prompt injection payloads, opens a transaction scoped via `set_config('app.tenant_id', %s, true)`, and queries an HNSW cosine index guarded by database-enforced `FORCE RLS`.

## Architecture

```mermaid
sequenceDiagram
    participant Client as API Client / Newman
    participant API as FastAPI App
    participant Guard as Auth & Injection Guard
    participant Repo as Pgvector / RLS Repo
    participant PG as PostgreSQL + pgvector

    Client->>API: POST /v1/search (Bearer token, X-Tenant-ID, query)
    API->>Guard: Verify token digest and X-Tenant-ID match
    Guard-->>API: AuthenticatedTenant (or 401/403 fail closed)
    API->>Guard: Scan query for SQLi and prompt injection
    Guard-->>API: Sanitized query (or 400 blocked)
    API->>Repo: search_documents(tenant_id, query_embedding)
    Repo->>PG: BEGIN; SELECT set_config('app.tenant_id', $1, true)
    Repo->>PG: SELECT ... FROM embeddings ORDER BY embedding <=> $1::vector
    PG->>PG: Enforce FORCE RLS USING (tenant_id = NULLIF(current_setting(...), '')::uuid)
    PG-->>Repo: Tenant-only rows (0 cross-tenant leakage)
    Repo-->>API: SearchMatch list
    API-->>Client: 200 OK JSON response
```

## How PostgreSQL FORCE RLS fails closed

Standard `ENABLE ROW LEVEL SECURITY` still allows table owners and `BYPASSRLS` roles to read every row. This kit closes that gap across four layers in [001_init_pgvector_rls.sql](migrations/001_init_pgvector_rls.sql):

1. Every tenant table (`tenants`, `documents`, `embeddings`) enables both `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY`, so policies apply even to the table owner.
2. Runtime database access runs as `app_reader_writer`, created with `NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS` and limited to `SELECT` on `tenants` plus DML on `documents` and `embeddings`.
3. Every policy applies the same predicate to both `USING` and `WITH CHECK`:

```sql
tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
```

When `app.tenant_id` is unset or empty, `NULLIF(..., '')::uuid` evaluates to `NULL`. Equality against `NULL` yields `UNKNOWN`, so reads return zero rows and writes fail immediately. If a caller sets a non-UUID string, the cast raises an error and aborts the transaction.
4. `embeddings` references `documents` through a composite foreign key `(tenant_id, doc_id)`, preventing an embedding row from linking to another tenant's document even if an application bug occurs.

All SQL statements in `PostgresPgvectorRepository` are static string constants passed with parameter tuples. An AST test in [test_repository.py](tests/test_repository.py) fails CI if an f-string or dynamic SQL concatenation enters `repository.py`.

## Project layout

```text
migrations/
  001_init_pgvector_rls.sql   # Extensions, app_reader_writer role, HNSW index, FORCE RLS
  002_seed_synthetic.sql      # Two synthetic demo tenants using transaction-local set_config
postman/
  collection.json             # Postman Collection v2.1.0 with prerequest + pm.test assertions
  env.example.json            # Placeholder local environment variables
src/pgvector_rls_rag_kit/
  app.py                      # FastAPI endpoints and fail-closed exception handlers
  embeddings.py               # Deterministic offline hash embedder + Azure OpenAI client
  models.py                   # Frozen Pydantic v2 request and response schemas
  repository.py               # PostgresPgvectorRepository + InMemoryRlsRepository mirror
  security.py                 # Constant-time bearer binding, UUID checks, injection guards
tests/
  test_api_isolation.py       # End-to-end FastAPI cross-tenant isolation and auth checks
  test_embeddings.py          # Deterministic and mocked Azure OpenAI embedder tests
  test_migrations_audit.py    # Static SQL audit for FORCE RLS, HNSW, and zero SECURITY DEFINER
  test_postman_collection.py  # Schema, variable coverage, and pm.test assertion checks
  test_repository.py          # Static AST SQL audit + fail-closed repository tests
  test_security.py            # UUID, SQL parameter guard, SQLi, and prompt injection tests
```

## Quick start

### 1. Install dependencies

```bash
python -m pip install -e ".[dev]"
```

For live PostgreSQL or Azure Database for PostgreSQL connections, install the PostgreSQL extra:

```bash
python -m pip install -e ".[postgres,dev]"
```

### 2. Run static checks and pytest

```bash
ruff check src tests
bandit -r src -c pyproject.toml
pytest --cov=pgvector_rls_rag_kit --cov-report=term-missing --cov-fail-under=85
```

### 3. Run the FastAPI server and Postman / Newman suite

Start the local server using the placeholder credentials from `.env.example` and `postman/env.example.json`:

```bash
export RAG_BACKEND=memory
export TENANT_A_ID=11111111-1111-4111-8111-111111111111
export TENANT_A_TOKEN=replace-with-local-tenant-a-token
export TENANT_B_ID=22222222-2222-4222-8222-222222222222
export TENANT_B_TOKEN=replace-with-local-tenant-b-token
uvicorn pgvector_rls_rag_kit.app:app --host 127.0.0.1 --port 8000
```

In a second shell, run the Postman collection through Newman:

```bash
npx --yes newman run postman/collection.json -e postman/env.example.json
```

The Newman suite verifies nine API scenarios:

1. `GET /health` returns HTTP `200` with `rls_enforced: true`.
2. Tenant A ingests a technical document (`201`).
3. Tenant B ingests a document containing a canary token (`201`).
4. Tenant A semantic search returns only Tenant A rows with zero Tenant B leakage.
5. Tenant A requesting Tenant B's document UUID receives `404` without revealing existence.
6. A request missing `X-Tenant-ID` fails closed (`401`).
7. A request pairing Tenant A's bearer token with Tenant B's `X-Tenant-ID` receives `403`.
8. A SQL injection search payload (`' OR 1=1 --`) is rejected with `400` (`SQL_INJECTION_DETECTED`).
9. A prompt injection search payload is rejected with `400` (`PROMPT_INJECTION_DETECTED`).

### 4. Apply migrations to PostgreSQL / Azure Database for PostgreSQL

On Azure Database for PostgreSQL Flexible Server, allowlist the `vector` extension in Server Parameters (`azure.extensions`), then apply both migrations in order:

```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/001_init_pgvector_rls.sql
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/002_seed_synthetic.sql
```

Set `RAG_BACKEND=postgres`, `DATABASE_URL` pointing to the least-privilege `app_reader_writer` login, and optionally switch `EMBEDDING_PROVIDER=azure_openai` (updating `embeddings.embedding` to match your Azure OpenAI deployment dimension, such as `vector(1536)`).

## Certification mapping

| Certification | Repository evidence |
| --- | --- |
| Microsoft Applied Skills: Build AI-powered solutions by using Microsoft Azure Database for PostgreSQL | `migrations/001_init_pgvector_rls.sql` (`vector` extension, HNSW `vector_cosine_ops` index), `PostgresPgvectorRepository` cosine distance `<=>` queries, and `AzureOpenAIEmbedder` |
| Google Cloud Security & IAM | Least-privilege `app_reader_writer` (`NOBYPASSRLS`), `FORCE ROW LEVEL SECURITY` fail-closed policies, SHA-256 constant-time bearer-to-tenant binding, and zero hardcoded runtime secrets |
| Postman API Testing Path (v12) | `postman/collection.json` (v2.1.0 schema, collection auth inheritance, `prerequest` correlation script, chained environment variables, automated `pm.test` assertions) verified in CI with Newman |

## License

MIT License. Copyright (c) 2026 Khalef Abdelmadjid. See [LICENSE](LICENSE).
