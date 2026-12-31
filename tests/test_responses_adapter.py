"""Offline wire-format tests for the native Responses adapter."""

import pytest

from conclave.adapters import OutputContract, ProviderAdapter, ProviderError, ToolSpec
from conclave.adapters.responses import ResponsesAdapter
from conclave.models import TokenUsage


def _message(*blocks):
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": list(blocks),
    }


def _text(text):
    return {"type": "output_text", "text": text, "annotations": []}


def test_responses_request_text_only():
    adapter = ResponsesAdapter()
    assert isinstance(adapter, ProviderAdapter)
    assert adapter.prefix == "openai"
    assert adapter.env_vars == ("OPENAI_API_KEY",)
    messages = [
        {"role": "system", "content": "Answer accurately"},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]
    url, headers, body = adapter.build_request(
        "openai/gpt-6.3-astra", messages, 0.7, 120, "fake-key"
    )
    assert url == "https://api.openai.com/v1/responses"
    assert headers == {"Authorization": "Bearer fake-key", "Content-Type": "application/json"}
    assert body == {"model": "gpt-6.3-astra", "input": messages, "store": False}


@pytest.mark.parametrize("name", [None, "member_answer"])
@pytest.mark.parametrize("strict", [True, False])
def test_responses_native_output_contract_and_token_cap(name, strict):
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    contract = OutputContract(schema=schema, schema_name=name, strict=strict)
    _, _, body = ResponsesAdapter().build_request(
        "openai/gpt-6-luna",
        [{"role": "user", "content": "Provide JSON"}],
        None,
        30,
        "fake-key",
        output_contract=contract,
        max_output_tokens=2048,
    )
    assert body["text"] == {
        "format": {
            "type": "json_schema",
            "name": name or "verdict",
            "schema": schema,
            "strict": strict,
        }
    }
    assert body["max_output_tokens"] == 2048
    assert "temperature" not in body
    assert "response_format" not in body
    assert "max_tokens" not in body


def test_responses_contract_without_schema_keeps_text_mode():
    _, _, body = ResponsesAdapter().build_request(
        "openai/gpt-6-luna", [], None, 30, "fake-key", output_contract=OutputContract()
    )
    assert "text" not in body


def test_responses_parses_all_text_blocks_and_provider_usage():
    payload = {
        "status": "completed",
        "error": None,
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Hidden"}]},
            _message(_text("Part one. "), _text("Part two. ")),
            _message(_text("Part three.")),
        ],
        "usage": {
            "input_tokens": 35,
            "input_tokens_details": {"cached_tokens": 10},
            "output_tokens": 28,
            "output_tokens_details": {"reasoning_tokens": 20},
            "total_tokens": 63,
        },
    }
    text, usage = ResponsesAdapter().parse_response(200, payload)
    assert text == "Part one. Part two. Part three."
    assert usage == TokenUsage(prompt_tokens=35, completion_tokens=28, total_tokens=63)


def test_responses_without_usage():
    assert ResponsesAdapter().parse_response(
        200, {"status": "completed", "output": [_message(_text("hello"))]}
    ) == (
        "hello",
        None,
    )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (None, "non-JSON"),
        ({}, "missing output array"),
        ({"output_text": "SDK property"}, "missing output array"),
        ({"output": [None]}, "invalid output item"),
        (
            {"output": [{"type": "message", "role": "assistant", "status": "completed"}]},
            "missing message content",
        ),
        ({"output": [_message(None)]}, "invalid content block"),
        ({"output": [_message(_text(17))]}, "invalid output text"),
        ({"output": [_message(_text("  "))]}, "empty response"),
        ({"output": [{"type": "reasoning", "summary": []}]}, "empty response"),
        ({"output": [_message({"type": "refusal", "refusal": "Cannot comply"})]}, "refusal"),
        (
            {"output": [_message(_text("partial"), {"type": "refusal", "refusal": "No"})]},
            "refusal",
        ),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [_message(_text("partial"))],
            },
            "incomplete response.*max_output_tokens",
        ),
        (
            {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
            "content_filter",
        ),
        ({"status": "failed", "error": {"message": "provider failure"}}, "provider failure"),
        ({"status": "in_progress", "output": [_message(_text("partial"))]}, "did not complete"),
        ({"output": [_message(_text("partial")) | {"status": "incomplete"}]}, "incomplete output"),
        ({"output": [_message(_text("no")) | {"role": "user"}]}, "non-assistant"),
        (
            {"output": [_message(_text("hello"))], "usage": {"input_tokens": 3}},
            "malformed response usage",
        ),
        ({"output": [_message(_text("hello"))], "usage": []}, "malformed response usage"),
        (
            {
                "output": [_message(_text("hello"))],
                "usage": {"input_tokens": 1, "output_tokens": -1, "total_tokens": 0},
            },
            "malformed response usage",
        ),
    ],
)
def test_responses_rejects_unusable_payload(payload, match):
    if isinstance(payload, dict):
        payload.setdefault("status", "completed")
    with pytest.raises(ProviderError, match=match) as caught:
        ResponsesAdapter().parse_response(200, payload)
    assert caught.value.category == "malformed_response"


@pytest.mark.parametrize(
    ("status", "category"), [(401, "auth"), (429, "quota"), (503, "unavailable")]
)
def test_responses_http_error_uses_shared_category_and_redaction(status, category):
    with pytest.raises(ProviderError, match=f"HTTP {status}") as caught:
        ResponsesAdapter().parse_response(status, {"error": {"message": "Bearer fake-echo-key"}})
    assert caught.value.category == category
    assert caught.value.http_status == status
    assert "fake-echo-key" not in str(caught.value)


def test_responses_streaming_and_agentic_features_are_disabled():
    adapter = ResponsesAdapter()
    assert not adapter.supports_streaming
    assert not adapter.supports_tool_calls
    with pytest.raises(ProviderError, match="streaming is not implemented"):
        adapter.stream_request("openai/gpt-6-luna", [], None, 30, "fake-key")
    with pytest.raises(ProviderError, match="streaming is not implemented"):
        adapter.parse_sse_event("response.output_text.delta", "{}")
    with pytest.raises(ProviderError, match="agentic tool calling is not implemented"):
        adapter.build_request(
            "openai/gpt-6-luna", [], None, 30, "fake-key", tools=[ToolSpec("test", "test", {})]
        )
    with pytest.raises(ProviderError, match="parse_agentic_response is not implemented"):
        adapter.parse_agentic_response(200, {})
