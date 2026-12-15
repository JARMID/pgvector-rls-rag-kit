"""Static SQL security audit for PostgreSQL pgvector and FORCE RLS migrations."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = REPO_ROOT / "migrations"
INIT_SQL_PATH = MIGRATIONS_DIR / "001_init_pgvector_rls.sql"
SEED_SQL_PATH = MIGRATIONS_DIR / "002_seed_synthetic.sql"


def test_init_migration_enables_required_extensions() -> None:
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    assert re.search(r"CREATE EXTENSION IF NOT EXISTS\s+vector\s*;", sql, re.IGNORECASE)
    assert re.search(r"CREATE EXTENSION IF NOT EXISTS\s+pgcrypto\s*;", sql, re.IGNORECASE)


def test_init_migration_defines_least_privilege_nobypassrls_role() -> None:
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    assert "app_reader_writer" in sql
    assert re.search(r"\bNOSUPERUSER\b", sql)
    assert re.search(r"\bNOBYPASSRLS\b", sql)
    assert not re.search(r"\bBYPASSRLS\b", sql)


def test_init_migration_enables_and_forces_rls_on_all_tenant_tables() -> None:
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    for table in ("tenants", "documents", "embeddings"):
        assert re.search(
            rf"ALTER TABLE\s+{table}\s+ENABLE ROW LEVEL SECURITY\s*;",
            sql,
            re.IGNORECASE,
        ), f"Missing ENABLE ROW LEVEL SECURITY on {table}"
        assert re.search(
            rf"ALTER TABLE\s+{table}\s+FORCE ROW LEVEL SECURITY\s*;",
            sql,
            re.IGNORECASE,
        ), f"Missing FORCE ROW LEVEL SECURITY on {table}"


def test_init_migration_policies_fail_closed_with_current_setting() -> None:
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    predicate = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid"
    assert sql.count(predicate) >= 6, "Each of 3 tenant tables needs USING and WITH CHECK"
    for table in ("tenants", "documents", "embeddings"):
        pattern = re.compile(
            rf"CREATE POLICY\s+{table}_isolation_policy.*?ON\s+{table}.*?"
            rf"USING\s*\(\s*{re.escape(predicate)}\s*\).*?"
            rf"WITH CHECK\s*\(\s*{re.escape(predicate)}\s*\)\s*;",
            re.IGNORECASE | re.DOTALL,
        )
        assert pattern.search(sql), f"Missing strict fail-closed USING + WITH CHECK on {table}"


def test_init_migration_has_hnsw_index_and_zero_security_definer() -> None:
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    assert re.search(
        r"USING\s+hnsw\s*\(\s*embedding\s+vector_cosine_ops\s*\)",
        sql,
        re.IGNORECASE,
    )
    for migration_file in MIGRATIONS_DIR.glob("*.sql"):
        content = migration_file.read_text(encoding="utf-8")
        assert not re.search(r"SECURITY\s+DEFINER", content, re.IGNORECASE), (
            f"Unexpected SECURITY DEFINER found in {migration_file.name}"
        )


def test_seed_migration_sets_transaction_local_tenant_context() -> None:
    sql = SEED_SQL_PATH.read_text(encoding="utf-8")
    assert "tenant-alpha" in sql
    assert "tenant-beta" in sql
    alpha_set = (
        "SELECT set_config('app.tenant_id', "
        "'11111111-1111-4111-8111-111111111111', true);"
    )
    beta_set = (
        "SELECT set_config('app.tenant_id', "
        "'22222222-2222-4222-8222-222222222222', true);"
    )
    assert alpha_set in sql
    assert beta_set in sql
