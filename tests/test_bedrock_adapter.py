"""Offline tests of the fixed-endpoint Bedrock Converse wire contract."""

from __future__ import annotations

from copy import deepcopy

import pytest

from conclave.adapters.base import OutputContract, ProviderAdapter, ProviderError, ToolSpec
from conclave.adapters.bedrock import BedrockAdapter
from conclave.models import TokenUsage

URL = "https://bedrock-runtime.us-east-1.amazonaws.com/model/example.model-v1:0/converse"
MODEL = "bedrock/example.model-v1:0"


@pytest.fixture
def adapter() -> BedrockAdapter:
    return BedrockAdapter(completions_url=URL, env_var="CUSTOM_BEDROCK_TOKEN")


@pytest.fixture
def response() -> dict:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "private reasoning"}}},
                    {"text": "first "},
                    {"text": "second"},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 11, "outputTokens": 4, "totalTokens": 15},
    }


def test_build_request_uses_fixed_url_and_converse_payload(adapter):
    messages = [
        {"role": "system", "content": "be clear"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "system", "content": "use citations"},
        {"role": "user", "content": "follow up"},
    ]
    original = deepcopy(messages)
    assert isinstance(adapter, ProviderAdapter)
    assert adapter.prefix == "bedrock"
    assert adapter.env_vars == ("CUSTOM_BEDROCK_TOKEN",)
    url, headers, body = adapter.build_request(
        MODEL, messages, 0.7, 30.0, "dummy", max_output_tokens=128
    )
    assert url == URL
    assert headers == {"Authorization": "Bearer dummy", "Content-Type": "application/json"}
    assert body == {
        "system": [{"text": "be clear"}, {"text": "use citations"}],
        "messages": [
            {"role": "user", "content": [{"text": "q"}]},
            {"role": "assistant", "content": [{"text": "prior answer"}]},
            {"role": "user", "content": [{"text": "follow up"}]},
        ],
        "inferenceConfig": {"maxTokens": 128},
    }
    assert messages == original


def test_optional_fields_are_omitted(adapter):
    url, _, body = adapter.build_request(
        MODEL, [{"role": "user", "content": "q"}], None, 30.0, "dummy"
    )
    assert url == URL
    assert body == {"messages": [{"role": "user", "content": [{"text": "q"}]}]}


def test_structured_contract_falls_back_to_text(adapter):
    _, _, body = adapter.build_request(
        MODEL,
        [{"role": "user", "content": "q"}],
        0.5,
        30.0,
        "dummy",
        output_contract=OutputContract(schema={"type": "object"}),
    )
    assert body == {"messages": [{"role": "user", "content": [{"text": "q"}]}]}


@pytest.mark.parametrize(
    "message",
    [
        {"role": "tool", "content": "result"},
        {"role": "user", "content": [{"type": "text", "text": "q"}]},
        {"role": "user"},
    ],
)
def test_reject_unsupported_request_messages(adapter, message):
    with pytest.raises(ProviderError) as error:
        adapter.build_request(MODEL, [message], None, 30.0, "dummy")
    assert error.value.category == "bad_request"


def test_no_streaming_or_agentic_tools(adapter):
    assert adapter.supports_streaming is False
    assert adapter.supports_tool_calls is False
    messages = [{"role": "user", "content": "q"}]
    with pytest.raises(ProviderError, match="streaming"):
        adapter.stream_request(MODEL, messages, None, 30.0, "dummy")
    with pytest.raises(ProviderError, match="streaming"):
        adapter.parse_sse_event("", "{}")
    with pytest.raises(ProviderError, match="agentic"):
        adapter.build_request(
            MODEL,
            messages,
            None,
            30.0,
            "dummy",
            tools=[ToolSpec(name="test", description="test", input_schema={})],
        )
    with pytest.raises(ProviderError, match="agentic"):
        adapter.parse_agentic_response(200, {})


def test_parse_complete_answer_excludes_reasoning_and_maps_usage(adapter, response):
    text, usage = adapter.parse_response(200, response)
    assert text == "first second"
    assert usage == TokenUsage(prompt_tokens=11, completion_tokens=4, total_tokens=15)


def test_parse_stop_sequence_and_missing_usage(adapter, response):
    response["stopReason"] = "stop_sequence"
    del response["usage"]
    assert adapter.parse_response(200, response) == ("first second", None)


@pytest.mark.parametrize(
    "stop_reason",
    [
        None,
        "max_tokens",
        "tool_use",
        "guardrail_intervened",
        "content_filtered",
        "malformed_model_output",
        "malformed_tool_use",
        "model_context_window_exceeded",
        "unknown",
    ],
)
def test_incomplete_or_unsupported_stop_reasons_fail_even_with_text(adapter, response, stop_reason):
    response["stopReason"] = stop_reason
    with pytest.raises(ProviderError, match="stopReason") as error:
        adapter.parse_response(200, response)
    assert error.value.category == "malformed_response"


@pytest.mark.parametrize(
    "payload",
    [
        "not JSON",
        {"stopReason": "end_turn", "output": {}},
        {"stopReason": "end_turn", "output": {"message": {"role": "user", "content": []}}},
    ],
)
def test_parse_malformed_response(adapter, payload):
    with pytest.raises(ProviderError):
        adapter.parse_response(200, payload)


@pytest.mark.parametrize("blocks", [None, [], [None], [{"text": 42}], [{"text": "  "}], [{}]])
def test_parse_invalid_or_empty_content(adapter, response, blocks):
    response["output"]["message"]["content"] = blocks
    with pytest.raises(ProviderError):
        adapter.parse_response(200, response)


@pytest.mark.parametrize(
    "usage", [{}, "no", {"inputTokens": -1, "outputTokens": 4, "totalTokens": 3}]
)
def test_parse_invalid_usage(adapter, response, usage):
    response["usage"] = usage
    with pytest.raises(ProviderError, match="usage"):
        adapter.parse_response(200, response)


@pytest.mark.parametrize(
    ("status", "category"),
    [(400, "bad_request"), (403, "auth"), (408, "timeout"), (429, "quota"), (503, "unavailable")],
)
def test_parse_http_error_uses_standard_normalization(adapter, status, category):
    with pytest.raises(ProviderError, match=f"bedrock: HTTP {status}: error") as error:
        adapter.parse_response(status, {"message": "error"})
    assert error.value.category == category
    assert error.value.http_status == status
