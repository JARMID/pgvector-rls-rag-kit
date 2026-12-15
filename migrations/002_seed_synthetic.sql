-- 002_seed_synthetic.sql
-- Synthetic technical documentation fixtures for two isolated demo tenants.
-- Because FORCE ROW LEVEL SECURITY is active, each block binds app.tenant_id
-- locally inside its transaction before inserting rows.

BEGIN;

SELECT set_config('app.tenant_id', '11111111-1111-4111-8111-111111111111', true);

INSERT INTO tenants (tenant_id, slug, display_name)
VALUES (
    '11111111-1111-4111-8111-111111111111',
    'tenant-alpha',
    'Tenant Alpha Engineering'
)
ON CONFLICT (tenant_id) DO NOTHING;

INSERT INTO documents (doc_id, tenant_id, title, content, metadata)
VALUES (
    'aaaaaaaa-1111-4111-8111-111111111101',
    '11111111-1111-4111-8111-111111111111',
    'PostgreSQL HNSW Index Tuning Guide',
    'Configure pgvector HNSW indexes with vector_cosine_ops, m=16, and ef_construction=64 for balanced recall and memory footprint.',
    '{"category": "database", "region": "eu-west"}'::jsonb
)
ON CONFLICT (doc_id) DO NOTHING;

INSERT INTO embeddings (tenant_id, doc_id, chunk_index, chunk_text, embedding)
VALUES (
    '11111111-1111-4111-8111-111111111111',
    'aaaaaaaa-1111-4111-8111-111111111101',
    0,
    'Configure pgvector HNSW indexes with vector_cosine_ops, m=16, and ef_construction=64 for balanced recall and memory footprint.',
    '[0.500000, 0.250000, 0.250000, 0.250000, 0.500000, 0.250000, 0.250000, 0.433013]'::vector
)
ON CONFLICT (tenant_id, doc_id, chunk_index) DO NOTHING;

COMMIT;

BEGIN;

SELECT set_config('app.tenant_id', '22222222-2222-4222-8222-222222222222', true);

INSERT INTO tenants (tenant_id, slug, display_name)
VALUES (
    '22222222-2222-4222-8222-222222222222',
    'tenant-beta',
    'Tenant Beta Security'
)
ON CONFLICT (tenant_id) DO NOTHING;

INSERT INTO documents (doc_id, tenant_id, title, content, metadata)
VALUES (
    'bbbbbbbb-2222-4222-8222-222222222201',
    '22222222-2222-4222-8222-222222222222',
    'Workload Identity Federation Runbook',
    'Replace long-lived service account JSON keys with short-lived federated OIDC tokens scoped to least-privilege IAM roles.',
    '{"category": "iam", "region": "us-central"}'::jsonb
)
ON CONFLICT (doc_id) DO NOTHING;

INSERT INTO embeddings (tenant_id, doc_id, chunk_index, chunk_text, embedding)
VALUES (
    '22222222-2222-4222-8222-222222222222',
    'bbbbbbbb-2222-4222-8222-222222222201',
    0,
    'Replace long-lived service account JSON keys with short-lived federated OIDC tokens scoped to least-privilege IAM roles.',
    '[-0.353553, 0.353553, 0.353553, 0.353553, -0.353553, 0.353553, 0.353553, 0.353553]'::vector
)
ON CONFLICT (tenant_id, doc_id, chunk_index) DO NOTHING;

COMMIT;
