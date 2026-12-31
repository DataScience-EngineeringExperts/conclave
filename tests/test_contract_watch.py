"""Synthetic, network-free contract watcher regressions."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
import typer
from typer.testing import CliRunner

from conclave.contract_watch import watch

app = typer.Typer()
app.command()(watch)
runner = CliRunner()


def report(tmp_path, old, new):
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps(old))
    after.write_text(json.dumps(new))
    result = runner.invoke(app, [str(before), str(after)])
    return result.exit_code, json.loads(result.stdout)


def schema_document():
    return {
        "openapi": "3.1.0",
        "paths": {
            "/chat": {
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Request"}}
                        },
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Response"}
                                }
                            },
                        },
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "Request": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string"},
                        "messages": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"role": {"type": "string"}}},
                        },
                    },
                    "required": ["model"],
                },
                "Response": {
                    "type": "object",
                    "properties": {"usage": {"$ref": "#/components/schemas/Usage"}},
                },
                "Usage": {
                    "type": "object",
                    "required": ["total_tokens"],
                    "properties": {"total_tokens": {"type": "integer"}},
                },
            }
        },
    }


def test_openapi_nested_required_and_type_changes(tmp_path):
    old = schema_document()
    new = deepcopy(old)
    request = new["components"]["schemas"]["Request"]
    request["required"].append("messages")
    request["properties"]["messages"]["items"]["properties"]["role"]["type"] = "integer"
    usage = new["components"]["schemas"]["Usage"]
    usage["required"] = []
    usage["properties"]["total_tokens"]["type"] = "string"
    code, payload = report(tmp_path, old, new)
    assert code == 1
    assert payload["counts"]["possible_breaking"] == 4
    assert any(
        c["location"].endswith("/properties/usage/properties/total_tokens")
        and c["kind"] == "type_changed"
        for c in payload["changes"]
    )
    assert any(
        c["location"].endswith("/properties/messages/items/properties/role")
        and c["kind"] == "type_changed"
        for c in payload["changes"]
    )


def test_endpoint_and_field_additions_and_removals(tmp_path):
    old = schema_document()
    new = deepcopy(old)
    new["paths"]["/chat/extra"] = {"get": {"responses": {"204": {}}}}
    new["components"]["schemas"]["Request"]["properties"]["temperature"] = {"type": "number"}
    code, payload = report(tmp_path, old, new)
    assert code == 0
    assert {c["kind"] for c in payload["changes"]} == {"endpoint_added", "field_added"}
    code, payload = report(tmp_path, new, old)
    assert code == 1
    assert {c["kind"] for c in payload["changes"]} == {"endpoint_removed", "field_removed"}
    assert sum(c["kind"] == "field_removed" for c in payload["changes"]) == 1


def test_parameter_overrides_and_request_body_required(tmp_path):
    old = schema_document()
    item = old["paths"]["/chat"]
    item["parameters"] = [
        {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}
    ]
    item["post"]["parameters"] = [{"name": "limit", "in": "query", "schema": {"type": "integer"}}]
    item["post"]["requestBody"]["required"] = False
    new = deepcopy(old)
    new["paths"]["/chat"]["post"]["parameters"][0]["required"] = True
    new["paths"]["/chat"]["post"]["requestBody"]["required"] = True
    code, payload = report(tmp_path, old, new)
    assert code == 1
    assert any(
        c["location"].endswith("parameters/query/limit") and c["kind"] == "required_changed"
        for c in payload["changes"]
    )
    assert any(
        c["location"].endswith("requestBody") and c["kind"] == "required_changed"
        for c in payload["changes"]
    )


def test_examples_descriptions_and_remote_reference_ignored_or_unobservable(tmp_path):
    old = schema_document()
    new = deepcopy(old)
    response = new["components"]["schemas"]["Response"]
    response["example"] = {"api_key": "private-example-value"}
    response["description"] = "private-description-value"
    code, payload = report(tmp_path, old, new)
    assert code == 0
    assert payload["changes"] == []
    response["properties"]["usage"] = {"$ref": "https://example.invalid/private-ref-value"}
    code, payload = report(tmp_path, old, new)
    assert code == 1
    assert [c["kind"] for c in payload["changes"]] == ["schema_unobservable"]
    assert "private-" not in json.dumps(payload)


def test_recursive_reference_is_bounded(tmp_path):
    old = schema_document()
    old["components"]["schemas"]["Usage"]["properties"]["recursive"] = {
        "$ref": "#/components/schemas/Usage"
    }
    code, payload = report(tmp_path, old, old)
    assert code == 1
    assert payload["counts"]["unobservable"] == 1


def test_discovery_catalog_drift_and_provider_observability(tmp_path):
    old = {
        "a": {"status": "listed", "pinned": ["p"], "missing": ["m"], "other": ["x"]},
        "b": {"status": "listed", "pinned": ["b1"], "missing": [], "other": []},
        "c": {"status": "missing-key"},
    }
    new = {
        "c": {"status": "listed", "pinned": ["c1"], "missing": [], "other": []},
        "b": {"status": "error", "reason": "private-error-detail"},
        "a": {"status": "listed", "pinned": ["m"], "missing": ["p"], "other": ["y"]},
    }
    code, payload = report(tmp_path, old, new)
    assert code == 1
    assert payload["counts"] == {"possible_breaking": 2, "unobservable": 2, "addition": 2}
    assert {c["model"] for c in payload["changes"] if c["kind"] == "model_removed"} == {"p", "x"}
    assert {c["location"] for c in payload["changes"] if c["kind"] == "provider_unobservable"} == {
        "b",
        "c",
    }
    assert "private-error-detail" not in json.dumps(payload)
    assert report(tmp_path, dict(reversed(list(old.items()))), new)[1] == payload


@pytest.mark.parametrize(
    "invalid", [{}, {"openapi": "2.0"}, {"a": {"status": "listed"}}, {"a": {"status": 123}}]
)
def test_invalid_data_yields_sanitized_json(tmp_path, invalid):
    code, payload = report(tmp_path, invalid, invalid)
    assert code == 2
    assert payload == {"error": "invalid or unreadable snapshot", "changes": []}


def test_parse_error_does_not_expose_input(tmp_path):
    bad = tmp_path / "secret-file-name"
    bad.write_text('{"private-credential-value": ')  # invalid JSON
    result = runner.invoke(app, [str(bad), str(bad)])
    assert result.exit_code == 2
    assert "private-credential-value" not in result.output
    assert "secret-file-name" not in result.output


def test_optional_request_object_and_new_media_are_additive(tmp_path):
    old = schema_document()
    new = deepcopy(old)
    new["components"]["schemas"]["Request"]["properties"]["optional"] = {
        "type": "object",
        "required": ["field"],
        "properties": {"field": {"type": "string"}},
    }
    new["paths"]["/chat"]["post"]["requestBody"]["content"]["application/xml"] = {
        "schema": {"type": "string"}
    }
    code, payload = report(tmp_path, old, new)
    assert code == 0
    assert payload["counts"]["addition"] == 3
