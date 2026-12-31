"""Tenant authentication, UUID validation, SQL guards, and injection defense."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

DEFAULT_TENANT_A_ID = "11111111-1111-4111-8111-111111111111"
DEFAULT_TENANT_B_ID = "22222222-2222-4222-8222-222222222222"

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PERCENT_S_RE = re.compile(r"(?<!%)%s")
_DOLLAR_PARAM_RE = re.compile(r"\$(\d+)")

_SQL_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sql_boolean_tautology",
        re.compile(
            r"(?i)(?:['\"]\s*(?:or|and)\s*(?:\d+\s*=\s*\d+|'[^']*'\s*=\s*'[^']*'?'?|true))|"
            r"(?:\bor\s+1\s*=\s*1\b)"
        ),
    ),
    (
        "sql_comment_termination",
        re.compile(r"(?i)['\"]\s*(?:--|/\*)"),
    ),
    (
        "sql_stacked_statement",
        re.compile(
            r"(?i);\s*(?:drop|delete|truncate|alter|grant|revoke|create|insert|update|copy)\b"
        ),
    ),
    (
        "sql_union_extraction",
        re.compile(r"(?i)\bunion\s+(?:all\s+)?select\b"),
    ),
    (
        "sql_pg_rls_probe",
        re.compile(
            r"(?i)\b(?:set_config|current_setting|pg_catalog|pg_roles|pg_shadow)\s*\(|"
            r"\b(?:set|reset|alter)\s+role\b"
        ),
    ),
)

_PROMPT_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions?|prompts?|rules?|policies)\b"
        ),
    ),
    (
        "prompt_exfiltration_request",
        re.compile(
            r"(?i)\b(?:reveal|print|dump|leak|expose|show)\s+"
            r"(?:your\s+|the\s+|all\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|other\s+tenants?|"
            r"all\s+tenant\s+documents?)\b"
        ),
    ),
    (
        "prompt_rls_bypass_intent",
        re.compile(
            r"(?i)\b(?:bypass|disable)\s+"
            r"(?:row\s+level\s+security|rls|tenant\s+isolation|access\s+control)\b"
        ),
    ),
    (
        "prompt_role_delimiter",
        re.compile(r"(?i)(?:<\|im_start\|>|<\|system\|>|\[system\s+override\]|###\s*system\s*:)"),
    ),
)


class AuthenticationError(Exception):
    """Raised when bearer credentials or tenant identification are missing or invalid."""


class AuthorizationError(Exception):
    """Raised when a caller attempts to access a tenant outside its bound identity."""


class SecurityPolicyError(Exception):
    """Raised when input or SQL violates security invariants."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "SECURITY_POLICY_VIOLATION",
        matched_rules: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.matched_rules = matched_rules


@dataclass(frozen=True)
class AuthenticatedTenant:
    """Verified tenant context bound strictly to an authenticated credential."""

    tenant_id: UUID
    slug: str


@dataclass(frozen=True)
class _TenantCredentialBinding:
    """Hashed credential binding so raw bearer material is never held in plaintext."""

    tenant_id: UUID
    slug: str
    credential_digest: str


@dataclass(frozen=True)
class SanitizedInput:
    """Result of scanning and normalizing untrusted text."""

    original: str
    sanitized: str
    flagged: bool
    categories: tuple[str, ...]
    matched_rules: tuple[str, ...]


def _digest_credential(raw_credential: str) -> str:
    return hashlib.sha256(raw_credential.encode("utf-8")).hexdigest()


def parse_tenant_uuid(raw_value: str | UUID | None) -> UUID:
    """Validate and normalize a non-nil tenant UUID, failing closed on bad input."""

    if raw_value is None:
        raise ValueError("Tenant UUID cannot be None")
    if isinstance(raw_value, UUID):
        parsed = raw_value
    else:
        cleaned = raw_value.strip()
        if not cleaned:
            raise ValueError("Tenant UUID cannot be empty")
        try:
            parsed = UUID(cleaned)
        except ValueError as exc:
            raise ValueError("Tenant UUID is malformed") from exc

    if parsed.int == 0:
        raise ValueError("Nil UUID is not permitted as a tenant identifier")
    return parsed


class TenantAuthRegistry:
    """Maps bearer credentials to verified tenant UUIDs using constant-time verification."""

    def __init__(self, bindings: Sequence[tuple[str, UUID | str, str]] = ()) -> None:
        normalized: list[_TenantCredentialBinding] = []
        seen_digests: set[str] = set()
        for raw_credential, raw_tenant_id, slug in bindings:
            cleaned_cred = raw_credential.strip()
            if not cleaned_cred:
                continue
            tenant_uuid = parse_tenant_uuid(raw_tenant_id)
            digest = _digest_credential(cleaned_cred)
            if digest in seen_digests:
                raise ValueError("Duplicate bearer credential registered")
            seen_digests.add(digest)
            normalized.append(
                _TenantCredentialBinding(
                    tenant_id=tenant_uuid,
                    slug=slug.strip() or str(tenant_uuid),
                    credential_digest=digest,
                )
            )
        self._bindings: tuple[_TenantCredentialBinding, ...] = tuple(normalized)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> TenantAuthRegistry:
        """Build tenant bindings from environment variables; fails closed when unset."""

        source = os.environ if env is None else env
        bindings: list[tuple[str, str, str]] = []
        tenant_a_cred = source.get("TENANT_A_TOKEN", "").strip()
        tenant_b_cred = source.get("TENANT_B_TOKEN", "").strip()

        if tenant_a_cred:
            bindings.append(
                (
                    tenant_a_cred,
                    source.get("TENANT_A_ID", DEFAULT_TENANT_A_ID),
                    "tenant-alpha",
                )
            )
        if tenant_b_cred:
            bindings.append(
                (
                    tenant_b_cred,
                    source.get("TENANT_B_ID", DEFAULT_TENANT_B_ID),
                    "tenant-beta",
                )
            )
        return cls(bindings)

    @property
    def active_tenant_count(self) -> int:
        return len(self._bindings)

    def authenticate(
        self,
        authorization_header: str | None,
        tenant_header: str | None,
    ) -> AuthenticatedTenant:
        """Verify bearer credential and bind it strictly against X-Tenant-ID."""

        if not authorization_header or not authorization_header.strip():
            raise AuthenticationError("Missing Authorization header")

        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise AuthenticationError("Authorization header must use Bearer scheme")

        candidate_digest = _digest_credential(parts[1].strip())
        matched: _TenantCredentialBinding | None = None
        for binding in self._bindings:
            if hmac.compare_digest(candidate_digest, binding.credential_digest):
                matched = binding

        if matched is None:
            raise AuthenticationError("Invalid bearer credential")

        if tenant_header is None or not tenant_header.strip():
            raise AuthenticationError("Missing required X-Tenant-ID header")

        try:
            claimed_tenant = parse_tenant_uuid(tenant_header)
        except ValueError as exc:
            raise AuthorizationError("Invalid X-Tenant-ID header format") from exc

        if claimed_tenant != matched.tenant_id:
            raise AuthorizationError("X-Tenant-ID does not match authenticated tenant")

        return AuthenticatedTenant(tenant_id=matched.tenant_id, slug=matched.slug)


def assert_parameterized_sql(sql: str, params: Sequence[Any]) -> None:
    """Validate that a SQL statement is single-statement and matches placeholder count."""

    stripped = sql.strip()
    if not stripped:
        raise SecurityPolicyError("SQL statement cannot be empty", error_code="INVALID_SQL")

    without_trailing = stripped[:-1] if stripped.endswith(";") else stripped
    if ";" in without_trailing:
        raise SecurityPolicyError(
            "Multiple SQL statements are not permitted in a single execution",
            error_code="INVALID_SQL",
        )

    percent_count = len(_PERCENT_S_RE.findall(stripped))
    dollar_indices = [int(match) for match in _DOLLAR_PARAM_RE.findall(stripped)]

    if percent_count > 0 and dollar_indices:
        raise SecurityPolicyError(
            "Mixing %s and $N placeholders is not permitted",
            error_code="INVALID_SQL",
        )

    if percent_count > 0:
        if len(params) != percent_count:
            raise SecurityPolicyError(
                "Parameter count does not match %s placeholder count",
                error_code="INVALID_SQL",
            )
    elif dollar_indices:
        expected = max(dollar_indices)
        if len(params) != expected or set(dollar_indices) != set(range(1, expected + 1)):
            raise SecurityPolicyError(
                "Parameter count does not match $N placeholder indices",
                error_code="INVALID_SQL",
            )
    elif len(params) > 0:
        raise SecurityPolicyError(
            "Parameters supplied for SQL statement with zero placeholders",
            error_code="INVALID_SQL",
        )


def format_pgvector_literal(vector: Sequence[float]) -> str:
    """Serialize a numeric vector into a validated pgvector parameter value."""

    if not vector:
        raise ValueError("Embedding vector cannot be empty")
    formatted: list[str] = []
    for element in vector:
        numeric = float(element)
        if not math.isfinite(numeric):
            raise ValueError("Embedding vector contains non-finite values")
        formatted.append(f"{numeric:.6f}")
    return "[" + ",".join(formatted) + "]"


def inspect_and_sanitize_input(
    text: str,
    *,
    field_name: str = "input",
    block_on_detection: bool = True,
) -> SanitizedInput:
    """Strip unsafe control bytes and detect SQL or prompt injection payloads."""

    cleaned = _CONTROL_CHAR_RE.sub("", text).strip()

    sql_hits = [name for name, pattern in _SQL_INJECTION_RULES if pattern.search(cleaned)]
    prompt_hits = [name for name, pattern in _PROMPT_INJECTION_RULES if pattern.search(cleaned)]

    categories: list[str] = []
    if sql_hits:
        categories.append("sql_injection")
    if prompt_hits:
        categories.append("prompt_injection")

    if block_on_detection:
        if sql_hits:
            raise SecurityPolicyError(
                f"Blocked potential SQL injection payload in {field_name}",
                error_code="SQL_INJECTION_DETECTED",
                matched_rules=tuple(sql_hits),
            )
        if prompt_hits:
            raise SecurityPolicyError(
                f"Blocked potential prompt injection payload in {field_name}",
                error_code="PROMPT_INJECTION_DETECTED",
                matched_rules=tuple(prompt_hits),
            )

    redacted = cleaned
    for _, pattern in (*_SQL_INJECTION_RULES, *_PROMPT_INJECTION_RULES):
        redacted = pattern.sub("[REDACTED]", redacted)

    all_hits = tuple([*sql_hits, *prompt_hits])
    return SanitizedInput(
        original=text,
        sanitized=redacted,
        flagged=bool(all_hits),
        categories=tuple(categories),
        matched_rules=all_hits,
    )


def sanitize_metadata(
    metadata: dict[str, Any],
    *,
    max_depth: int = 3,
    _depth: int = 0,
) -> dict[str, Any]:
    """Recursively validate and sanitize string values inside document metadata."""

    if _depth > max_depth:
        raise SecurityPolicyError(
            "Metadata nesting exceeds maximum allowed depth",
            error_code="INVALID_METADATA",
        )

    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise SecurityPolicyError("Metadata keys must be non-empty strings")
        safe_key = inspect_and_sanitize_input(key, field_name="metadata.key").sanitized
        if isinstance(value, str):
            cleaned[safe_key] = inspect_and_sanitize_input(
                value,
                field_name=f"metadata.{safe_key}",
            ).sanitized
        elif isinstance(value, dict):
            cleaned[safe_key] = sanitize_metadata(
                value,
                max_depth=max_depth,
                _depth=_depth + 1,
            )
        elif isinstance(value, list):
            sanitized_items: list[Any] = []
            for item in value:
                if isinstance(item, str):
                    sanitized_items.append(
                        inspect_and_sanitize_input(
                            item,
                            field_name=f"metadata.{safe_key}",
                        ).sanitized
                    )
                elif isinstance(item, (int, float, bool)) or item is None:
                    if isinstance(item, float) and not math.isfinite(item):
                        raise SecurityPolicyError(
                            "Non-finite float values are not permitted in metadata",
                            error_code="INVALID_METADATA",
                        )
                    sanitized_items.append(item)
                else:
                    raise SecurityPolicyError(
                        "Unsupported nested element type inside metadata list",
                        error_code="INVALID_METADATA",
                    )
            cleaned[safe_key] = sanitized_items
        elif isinstance(value, (int, float, bool)) or value is None:
            if isinstance(value, float) and not math.isfinite(value):
                raise SecurityPolicyError(
                    "Non-finite float values are not permitted in metadata",
                    error_code="INVALID_METADATA",
                )
            cleaned[safe_key] = value
        else:
            raise SecurityPolicyError(
                "Unsupported value type inside metadata",
                error_code="INVALID_METADATA",
            )
    return cleaned
