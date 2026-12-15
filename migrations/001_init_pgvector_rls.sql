-- 001_init_pgvector_rls.sql
-- Multi-tenant RAG schema for PostgreSQL 16+ / Azure Database for PostgreSQL
-- Enforces fail-closed Row Level Security (ENABLE + FORCE RLS) on all tenant tables.

BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Least-privilege application role: no superuser, no schema DDL, cannot bypass RLS.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_reader_writer') THEN
        CREATE ROLE app_reader_writer
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOREPLICATION
            NOBYPASSRLS;
    ELSE
        ALTER ROLE app_reader_writer
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOREPLICATION
            NOBYPASSRLS;
    END IF;
END
$$;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO app_reader_writer;

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    slug text NOT NULL UNIQUE CHECK (char_length(slug) BETWEEN 2 AND 64),
    display_name text NOT NULL CHECK (char_length(display_name) BETWEEN 1 AND 128),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id uuid NOT NULL REFERENCES tenants (tenant_id) ON DELETE CASCADE,
    title text NOT NULL CHECK (char_length(title) BETWEEN 1 AND 200),
    content text NOT NULL CHECK (char_length(content) >= 1),
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_documents_tenant_doc UNIQUE (tenant_id, doc_id)
);

-- Default vector(8) matches the deterministic offline embedder for local/CI runs.
-- For Azure OpenAI text-embedding-3-small (1536) or text-embedding-3-large (3072),
-- update the vector dimension before applying in production.
CREATE TABLE IF NOT EXISTS embeddings (
    embedding_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id uuid NOT NULL,
    doc_id uuid NOT NULL,
    chunk_index integer NOT NULL DEFAULT 0 CHECK (chunk_index >= 0),
    chunk_text text NOT NULL CHECK (char_length(chunk_text) >= 1),
    embedding vector(8) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT fk_embeddings_document
        FOREIGN KEY (tenant_id, doc_id)
        REFERENCES documents (tenant_id, doc_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_embeddings_tenant_doc_chunk UNIQUE (tenant_id, doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_created
    ON documents (tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_embeddings_tenant_doc
    ON embeddings (tenant_id, doc_id);

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw_cosine
    ON embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Enable AND force Row Level Security on every tenant table.
-- FORCE ROW LEVEL SECURITY ensures even the table owner cannot bypass policies.
ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenants FORCE ROW LEVEL SECURITY;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

ALTER TABLE embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE embeddings FORCE ROW LEVEL SECURITY;

-- Strict fail-closed policies:
-- If app.tenant_id is unset or empty, NULLIF(..., '')::uuid returns NULL.
-- Comparisons against NULL evaluate to UNKNOWN, returning 0 rows on reads
-- and rejecting every write via WITH CHECK.
DROP POLICY IF EXISTS tenants_isolation_policy ON tenants;
CREATE POLICY tenants_isolation_policy
    ON tenants
    AS PERMISSIVE
    FOR ALL
    TO PUBLIC
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid);

DROP POLICY IF EXISTS documents_isolation_policy ON documents;
CREATE POLICY documents_isolation_policy
    ON documents
    AS PERMISSIVE
    FOR ALL
    TO PUBLIC
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid);

DROP POLICY IF EXISTS embeddings_isolation_policy ON embeddings;
CREATE POLICY embeddings_isolation_policy
    ON embeddings
    AS PERMISSIVE
    FOR ALL
    TO PUBLIC
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid);

-- Least-privilege runtime permissions: no DDL, no tenant table mutations.
REVOKE ALL ON tenants, documents, embeddings FROM PUBLIC;
GRANT SELECT ON tenants TO app_reader_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON documents TO app_reader_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON embeddings TO app_reader_writer;

COMMIT;
