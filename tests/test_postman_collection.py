"""Structural and assertion validation for the Postman v12 collection and environment."""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTION_PATH = REPO_ROOT / "postman" / "collection.json"
ENV_PATH = REPO_ROOT / "postman" / "env.example.json"


def test_postman_collection_schema_and_auth_structure() -> None:
    collection = json.loads(COLLECTION_PATH.read_text(encoding="utf-8"))
    assert collection["info"]["schema"] == (
        "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
    )
    assert collection["auth"]["type"] == "bearer"

    events = {event["listen"]: event for event in collection.get("event", [])}
    assert "prerequest" in events
    prerequest_code = "\n".join(events["prerequest"]["script"]["exec"])
    assert "X-Request-ID" in prerequest_code


def test_postman_collection_covers_all_required_security_scenarios() -> None:
    collection = json.loads(COLLECTION_PATH.read_text(encoding="utf-8"))
    items = collection["item"]
    assert len(items) >= 8

    all_tests_text = []
    for item in items:
        item_events = {event["listen"]: event for event in item.get("event", [])}
        assert "test" in item_events, f"Missing pm.test script on {item['name']}"
        script_body = "\n".join(item_events["test"]["script"]["exec"])
        assert "pm.test(" in script_body, f"No pm.test assertion in {item['name']}"
        all_tests_text.append(script_body)

    joined = "\n".join(all_tests_text)
    assert "pm.response.to.have.status(200)" in joined
    assert "pm.response.to.have.status(201)" in joined
    assert "pm.response.to.have.status(404)" in joined
    assert "pm.response.to.have.status(403)" in joined
    assert "pm.response.to.have.status(400)" in joined
    assert "[401, 403]" in joined
    assert "SQL_INJECTION_DETECTED" in joined
    assert "PROMPT_INJECTION_DETECTED" in joined
    assert "BETA-ONLY-CANARY-9481" in joined


def test_postman_environment_defines_all_variables_with_placeholders() -> None:
    collection_raw = COLLECTION_PATH.read_text(encoding="utf-8")
    env = json.loads(ENV_PATH.read_text(encoding="utf-8"))
    assert env["_postman_variable_scope"] == "environment"

    env_map = {entry["key"]: entry["value"] for entry in env["values"]}
    referenced_vars = set(re.findall(r"\{\{([a-zA-Z0-9_]+)\}\}", collection_raw))
    missing = referenced_vars - set(env_map.keys())
    assert not missing, (
        f"Variables referenced in collection missing from env.example.json: {missing}"
    )

    assert "replace-with" in env_map["tenant_a_token"]
    assert "replace-with" in env_map["tenant_b_token"]
