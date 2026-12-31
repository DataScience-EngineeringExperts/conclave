"""Offline comparison of OpenAPI 3 and model-discovery contract snapshots."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import typer

_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
_TYPES = {"array", "boolean", "integer", "null", "number", "object", "string"}
_MAX_DEPTH = 32
_MAX_BYTES = 16 * 1024 * 1024
_UNOBSERVABLE = "unobservable"
_BREAKING = "possible_breaking"
_ADDITION = "addition"


class InvalidSnapshot(ValueError):
    """A malformed or unsupported input snapshot."""


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidSnapshot("expected a JSON object")
    return value


def _strings(value: Any) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise InvalidSnapshot("expected a list of strings")
    return set(value)


def _required(node: dict[str, Any]) -> bool:
    required = node.get("required", False)
    if not isinstance(required, bool):
        raise InvalidSnapshot("expected a boolean required flag")
    return required


def _pointer(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def _change(kind: str, severity: str, location: str, **details: Any) -> dict[str, Any]:
    return {"kind": kind, "severity": severity, "location": location, **details}


class _OpenAPI:
    """Project schemas onto structural fields, excluding example and metadata values."""

    def __init__(self, document: dict[str, Any]):
        self.document = document
        self.endpoints: set[str] = set()
        self.fields: dict[str, tuple[str, bool, tuple[str, ...]]] = {}
        self.unknown: set[str] = set()
        for path, item in _object(document.get("paths")).items():
            if path.startswith("x-"):
                continue
            if not path.startswith("/") or "#" in path or " " in path:
                raise InvalidSnapshot("invalid OpenAPI path")
            item = self._resolve(item, f"PATH {path}")
            if item is None:
                continue
            for method in sorted(_METHODS & item.keys()):
                endpoint = f"{method.upper()} {path}"
                self.endpoints.add(endpoint)
                self._operation(item, endpoint, _object(item[method]))

    def _resolve(self, node: Any, location: str) -> dict[str, Any] | None:
        refs = set()
        node = _object(node)
        while "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str):
                raise InvalidSnapshot("invalid schema reference")
            if not ref.startswith("#/") or ref in refs or len(refs) >= _MAX_DEPTH:
                self.unknown.add(location)
                return None
            if node.keys() - {"$ref", "summary", "description", "title", "example", "examples"}:
                self.unknown.add(location)
                return None
            refs.add(ref)
            target: Any = self.document
            for part in unquote(ref[2:]).split("/"):
                if not isinstance(target, dict):
                    target = None
                    break
                target = target.get(part.replace("~1", "/").replace("~0", "~"))
            if not isinstance(target, dict):
                self.unknown.add(location)
                return None
            node = target
        return node

    def _schema(
        self, node: Any, location: str, side: str, required: bool, ancestors: tuple[int, ...] = ()
    ):
        if len(ancestors) >= _MAX_DEPTH or len(self.fields) >= 50_000:
            self.unknown.add(location)
            return
        if isinstance(node, bool):
            self.fields[location] = (side, required, ("any" if node else "never",))
            return
        node = self._resolve(node, location)
        if node is None:
            return
        if id(node) in ancestors:
            self.unknown.add(location)
            return
        if node.get("readOnly" if side == "request" else "writeOnly") is True:
            return
        ancestors = (*ancestors, id(node))
        properties = _object(node.get("properties", {}))
        raw_type = node.get("type", "object" if properties else "any")
        types = {raw_type} if isinstance(raw_type, str) else _strings(raw_type)
        if not types or ("type" in node and not types <= _TYPES):
            raise InvalidSnapshot("invalid schema type")
        if node.get("nullable") is True:
            types.add("null")
        self.fields[location] = (side, required, tuple(sorted(types)))
        # These composition and conditional semantics require a full JSON Schema engine.
        if {"allOf", "anyOf", "oneOf", "not", "if", "dependentSchemas"} & node.keys():
            self.unknown.add(location)
            return
        required_names = _strings(node.get("required", []))
        for name in sorted(properties.keys() | required_names):
            child = properties.get(name, {})
            self._schema(
                child,
                f"{location}/properties/{_pointer(name)}",
                side,
                name in required_names,
                ancestors,
            )
        if "items" in node:
            self._schema(node["items"], f"{location}/items", side, False, ancestors)
        if isinstance(node.get("additionalProperties"), dict):
            self._schema(
                node["additionalProperties"],
                f"{location}/additionalProperties",
                side,
                False,
                ancestors,
            )

    def _content(self, node: dict[str, Any], location: str, side: str):
        for media, entry in _object(node.get("content", {})).items():
            self._schema(
                _object(entry).get("schema", {}),
                f"{location}/{_pointer(media)}",
                side,
                False,
            )

    def _operation(self, item: dict[str, Any], endpoint: str, operation: dict[str, Any]):
        # Operation-level parameters override path-level declarations by (in, name).
        parameters = {}
        for parent in (item, operation):
            entries = parent.get("parameters", [])
            if not isinstance(entries, list):
                raise InvalidSnapshot("invalid parameters")
            for entry in entries:
                param = self._resolve(entry, f"{endpoint}#/parameters")
                if param is None:
                    continue
                source, name = param.get("in"), param.get("name")
                if source not in ("query", "path", "header", "cookie") or not isinstance(name, str):
                    raise InvalidSnapshot("invalid parameter identity")
                parameters[source, name] = param
        for (source, name), param in parameters.items():
            location = f"{endpoint}#/parameters/{source}/{_pointer(name)}"
            if "content" in param:
                self.fields[location] = ("request", _required(param), ("parameter",))
                self._content(param, location, "request")
            else:
                self._schema(param.get("schema", {}), location, "request", _required(param))
        if "requestBody" in operation:
            location = f"{endpoint}#/requestBody"
            body = self._resolve(operation["requestBody"], location)
            if body is not None:
                self.fields[location] = ("request", _required(body), ("body",))
                self._content(body, location, "request")
        for status, entry in _object(operation.get("responses")).items():
            if status.startswith("x-"):
                continue
            if not re.fullmatch(r"default|[1-5](?:[0-9]{2}|XX)", status):
                raise InvalidSnapshot("invalid response status")
            location = f"{endpoint}#/responses/{status}"
            response = self._resolve(entry, location)
            if response is not None:
                self.fields[location] = ("response", False, ("response",))
                self._content(response, location, "response")


def _under_unknown(location: str, unknown: set[str]) -> bool:
    while "#/" in location:
        if location in unknown:
            return True
        location = location.rsplit("/", 1)[0]
    return False


def _parent_existed(location: str, old: _OpenAPI, new: _OpenAPI) -> bool:
    while "#/" in location:
        location = location.rsplit("/", 1)[0]
        if location in new.fields:
            return location in old.fields
    return True


def _openapi_changes(before: dict, after: dict) -> list[dict]:
    old, new = _OpenAPI(before), _OpenAPI(after)
    unknown = old.unknown | new.unknown
    changes = [_change("schema_unobservable", _UNOBSERVABLE, location) for location in unknown]
    for endpoint in old.endpoints - new.endpoints:
        if f"PATH {endpoint.split(' ', 1)[1]}" not in unknown:
            changes.append(_change("endpoint_removed", _BREAKING, endpoint))
    for endpoint in new.endpoints - old.endpoints:
        if f"PATH {endpoint.split(' ', 1)[1]}" not in unknown:
            changes.append(_change("endpoint_added", _ADDITION, endpoint))
    # Compare fields only on common endpoints and outside unresolved schema locations.
    common = old.endpoints & new.endpoints
    for location in old.fields.keys() | new.fields.keys():
        if location.split("#", 1)[0] not in common:
            continue
        if _under_unknown(location, unknown):
            continue
        previous, current = old.fields.get(location), new.fields.get(location)
        if current is None:
            changes.append(_change("field_removed", _BREAKING, location))
        elif previous is None:
            required_request = current[0] == "request" and current[1]
            risk = (
                _BREAKING if required_request and _parent_existed(location, old, new) else _ADDITION
            )
            changes.append(_change("field_added", risk, location, required=current[1]))
        else:
            side, was_required, old_types = previous
            _, is_required, new_types = current
            if old_types != new_types:
                changes.append(
                    _change("type_changed", _BREAKING, location, before=old_types, after=new_types)
                )
            if was_required != is_required:
                breaking = is_required if side == "request" else not is_required
                changes.append(
                    _change(
                        "required_changed",
                        _BREAKING if breaking else _ADDITION,
                        location,
                        before=was_required,
                        after=is_required,
                    )
                )
    return changes


def _catalog(document: dict) -> dict[str, tuple[set[str], set[str]] | None]:
    providers = {}
    for provider, entry in document.items():
        entry = _object(entry)
        if not isinstance(entry.get("status"), str):
            raise InvalidSnapshot("invalid provider status")
        if entry["status"] != "listed":
            providers[provider] = None
            continue
        pinned, missing, other = (
            _strings(entry.get(group)) for group in ("pinned", "missing", "other")
        )
        if pinned & missing or pinned & other or missing & other:
            raise InvalidSnapshot("overlapping model groups")
        providers[provider] = (pinned | other, missing)
    return providers


def _catalog_changes(before: dict, after: dict) -> list[dict]:
    old, new = _catalog(before), _catalog(after)
    changes = []
    for provider in old.keys() | new.keys():
        previous, current = old.get(provider), new.get(provider)
        if previous is None or current is None:
            changes.append(
                _change(
                    "provider_unobservable",
                    _UNOBSERVABLE,
                    provider,
                    before_observed=previous is not None,
                    after_observed=current is not None,
                )
            )
            continue
        old_models, old_missing = previous
        new_models, new_missing = current
        for model in new_models - old_models:
            changes.append(_change("model_added", _ADDITION, provider, model=model))
        for model in old_models - new_models:
            changes.append(_change("model_removed", _BREAKING, provider, model=model))
        for model in new_missing - old_missing - old_models:
            changes.append(_change("pinned_model_missing", _BREAKING, provider, model=model))
    return changes


def _kind(document: dict) -> str:
    if "openapi" in document:
        version = document["openapi"]
        if not isinstance(version, str) or not re.fullmatch(r"3\.\d+\.\d+", version):
            raise InvalidSnapshot("expected an OpenAPI 3 document")
        return "openapi"
    if not document:
        raise InvalidSnapshot("empty snapshot")
    return "discover"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidSnapshot("duplicate JSON keys")
    return result


def _invalid_constant(_: str) -> None:
    raise InvalidSnapshot("non-finite JSON constant")


def _read(path: Path) -> dict:
    with path.open("rb") as handle:
        content = handle.read(_MAX_BYTES + 1)
    if len(content) > _MAX_BYTES:
        raise InvalidSnapshot("snapshot exceeds the input size limit")
    return _object(
        json.loads(content, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    )


def watch(before: Path, after: Path) -> None:
    """Compare two local OpenAPI 3 or discover JSON snapshots and emit a drift report."""
    try:
        old, new = _read(before), _read(after)
        kind = _kind(old)
        if _kind(new) != kind:
            raise InvalidSnapshot("snapshot kinds differ")
        changes = _openapi_changes(old, new) if kind == "openapi" else _catalog_changes(old, new)
    except (OSError, ValueError, RecursionError):
        # Never interpolate an input value, path, or parse exception into diagnostics.
        typer.echo(json.dumps({"error": "invalid or unreadable snapshot", "changes": []}))
        raise typer.Exit(2) from None
    changes.sort(key=lambda change: (change["location"], change["kind"], change.get("model", "")))
    counts = {
        severity: sum(c["severity"] == severity for c in changes)
        for severity in (_BREAKING, _UNOBSERVABLE, _ADDITION)
    }
    typer.echo(json.dumps({"kind": kind, "counts": counts, "changes": changes}, sort_keys=True))
    if counts[_BREAKING] or counts[_UNOBSERVABLE]:
        raise typer.Exit(1)
