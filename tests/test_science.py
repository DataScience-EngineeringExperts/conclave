"""Offline coverage of the optional scientific review routes."""

import json

import httpx
import pytest
from typer.testing import CliRunner

from conclave.adapters import OutputContract, ProviderError, resolve_adapter
from conclave.cli import app
from conclave.config import ConclaveConfig, load_config
from conclave.science import CORE, MODELS

runner = CliRunner()


def test_profile_is_opt_in(tmp_path):
    result = runner.invoke(app, ["science", "profile"])
    assert result.exit_code == 0
    path = tmp_path / "profile.yaml"
    path.write_text(result.stdout)
    config = load_config(path)
    assert config.resolve_council("default") == CORE
    assert len(config.resolve_council("science_challenge")) == 5
    assert set(config.resolve_council("science_comparison")).isdisjoint(CORE)
    assert config.synthesizer == "astra63" and not config.cache
    assert "science_core" not in load_config(tmp_path / "missing").councils
    for alias, model in MODELS.items():
        assert config.resolve_model_id(alias) == model
        adapter = resolve_adapter(model, config)
        url, _, body = adapter.build_request(
            model, [{"role": "user", "content": "Test"}], 0.7, 30, "fixture"
        )
        assert body["model"] == model.split("/", 1)[1]
        if alias == "astra63":
            assert url.endswith("/v1/responses") and body["store"] is False
        if alias in {"astra63", "fable52", "opus56"}:
            assert "temperature" not in body


@pytest.mark.parametrize("alias", ["fable52", "opus56"])
def test_native_json_for_current_claude(alias):
    model = MODELS[alias]
    adapter = resolve_adapter(model)
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    _, _, body = adapter.build_request(
        model, [], 0.0, 30, "fixture", output_contract=OutputContract(schema=schema)
    )
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
    assert "tool_choice" not in body and "tools" not in body and "temperature" not in body
    text, _ = adapter.parse_response(200, {"content": [{"type": "text", "text": "{}"}]})
    assert text == "{}"
    with pytest.raises(ProviderError):
        adapter.parse_response(
            200, {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "partial"}]}
        )
    with pytest.raises(ProviderError):
        adapter.parse_sse_event(
            "message_delta", '{"type":"message_delta","delta":{"stop_reason":"refusal"}}'
        )


def test_no_truncated_chat_answers():
    adapter = resolve_adapter(MODELS["grok47"])
    choice = {"finish_reason": "length", "message": {"content": "partial"}}
    with pytest.raises(ProviderError):
        adapter.parse_response(200, {"choices": [choice]})
    with pytest.raises(ProviderError):
        adapter.parse_sse_event("", json.dumps({"choices": [choice]}))


@pytest.mark.parametrize(
    "prefix",
    [
        "http://bedrock-runtime.us-east-1.amazonaws.com",
        "https://unrelated.example",
        "https://[broken",
        "https://other@bedrock-runtime.us-east-1.amazonaws.com",
    ],
)
def test_bad_converse_urls_are_local_errors(prefix):
    cfg = ConclaveConfig(
        endpoints={
            "aws": {
                "protocol": "bedrock-converse",
                "env_var": "FAKE",
                "completions_url": prefix + "/model/example/converse",
            }
        }
    )
    with pytest.raises(ProviderError) as exc:
        resolve_adapter("aws/example", cfg)
    assert exc.value.category == "bad_request"


def test_converse_route_must_match_requested_model():
    cfg = ConclaveConfig(
        endpoints={
            "aws": {
                "protocol": "bedrock-converse",
                "env_var": "FAKE",
                "completions_url": "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.example-v1%3A0/converse",
            }
        }
    )
    adapter = resolve_adapter("aws/us.example-v1:0", cfg)
    assert adapter.prefix == "bedrock" and adapter.env_vars == ("FAKE",)
    with pytest.raises(ProviderError):
        resolve_adapter("aws/different", cfg)


def test_list_catalog_is_read_only_and_preserves_pins(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fixture-only")

    def get(client, url, **kw):
        assert url == "https://api.fireworks.ai/inference/v1/models"
        assert kw["follow_redirects"] is False
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": i.split("/", 1)[1]}
                    for i in MODELS.values()
                    if i.startswith("fireworks/")
                ]
                + [
                    {"id": "accounts/fireworks/models/new"},
                    {"id": "accounts/unrelated/models/hidden"},
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "get", get)
    out = runner.invoke(app, ["science", "discover", "--provider", "fireworks"])
    assert out.exit_code == 0
    row = json.loads(out.stdout)["fireworks"]
    assert row["other"] == ["accounts/fireworks/models/new"] and len(row["pinned"]) == 4
    assert "fixture-only" not in out.stdout


def test_anthropic_paging_and_missing_ids(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-only")
    calls = []

    def get(client, url, **kw):
        calls.append(kw["params"].copy())
        return httpx.Response(
            200, json={"data": [{"id": "other"}], "has_more": len(calls) == 1, "last_id": "other"}
        )

    monkeypatch.setattr(httpx.Client, "get", get)
    out = runner.invoke(app, ["science", "discover", "--provider", "anthropic"])
    assert out.exit_code == 1 and calls[-1]["after_id"] == "other"
    assert len(json.loads(out.stdout)["anthropic"]["missing"]) == 2


@pytest.mark.parametrize("code", [301, 401, 429, 503])
def test_listing_failures_never_echo_response(monkeypatch, code):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    monkeypatch.setattr(
        httpx.Client, "get", lambda *a, **kw: httpx.Response(code, text="fixture-only")
    )
    out = runner.invoke(app, ["science", "discover", "--provider", "openai"])
    assert out.exit_code == 1 and str(code) in out.stdout and "fixture-only" not in out.stdout


@pytest.mark.parametrize("size,floor", [(3, 4736), (5, 6528)])
def test_eval_plan_limits(tmp_path, size, floor):
    tasks = tmp_path / "tasks.json"
    plan = tmp_path / "plan.json"
    tasks.write_text(json.dumps({"tasks": [{"task_id": "t", "prompt": "check"}]}))
    args = ["eval", "plan", str(tasks), str(plan), "--study-id", "s", "--roster-size", str(size)]
    assert runner.invoke(app, args + ["--max-output-tokens", "1200"]).exit_code == 2
    assert not plan.exists()
    assert runner.invoke(app, args[:-1] + ["27"]).exit_code == 2
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert {c["max_output_tokens"] for c in json.loads(plan.read_text())["planned_runs"]} == {floor}


async def test_profile_call_and_actual_settings(monkeypatch, tmp_path):
    import conclave.transport as transport
    from conclave.providers import call_model, receipt_from_answer

    path = tmp_path / "profile.yml"
    path.write_text(runner.invoke(app, ["science", "profile"]).stdout)
    config = load_config(path)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    sent = []

    async def post(url, headers, body, timeout):
        sent.append(body)
        return 200, {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ],
        }

    monkeypatch.setattr(transport, "post_json", post)
    for explicit in [None, 4096]:
        answer = await call_model(
            "astra63",
            MODELS["astra63"],
            [{"role": "user", "content": "Check"}],
            config=config,
            max_output_tokens=explicit,
            timeout=30,
        )
        assert answer.ok
        receipt = receipt_from_answer(answer, temperature=0.7, timeout=30)
        assert receipt.generation_settings == {"timeout": 30, "max_output_tokens": explicit or 8192}
        assert sent[-1]["max_output_tokens"] == explicit or (
            explicit is None and sent[-1]["max_output_tokens"] == 8192
        )
        assert "temperature" not in sent[-1]


def test_watch_command_round_trip(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {"openai": {"status": "listed", "pinned": ["example"], "missing": [], "other": []}}
        )
    )
    result = runner.invoke(app, ["science", "watch", str(path), str(path)])
    assert result.exit_code == 0 and json.loads(result.stdout)["changes"] == []
