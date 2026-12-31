"""Buffered adapter for the native OpenAI Responses API."""

from __future__ import annotations

from pydantic import ValidationError

from ..models import TokenUsage, categorize_http_status
from ..registry import PROVIDER_ENV_VARS
from .base import OutputContract, ProviderError, SSEDelta, ToolSpec, status_error
from .openai_compat import OpenAICompatAdapter


class ResponsesAdapter(OpenAICompatAdapter):
    """Translate text generation into the Responses API wire format.

    The common OpenAI request builder supplies the existing bearer header and
    model-name handling. Responses uses an independent input and output schema.
    Streaming callers use the existing buffered fallback in ``providers``.
    """

    supports_streaming = False
    supports_tool_calls = False

    def __init__(self) -> None:
        super().__init__(
            prefix="openai",
            completions_url="https://api.openai.com/v1/responses",
            env_vars=tuple(PROVIDER_ENV_VARS["openai"]),
        )

    def build_request(
        self,
        model_id: str,
        messages: list[dict],
        temperature: float | None,
        timeout: float,
        api_key: str,
        output_contract: OutputContract | None = None,
        max_output_tokens: int | None = None,
        tools: list[ToolSpec] | None = None,
        tool_choice: str | None = None,
    ) -> tuple[str, dict[str, str], dict]:
        """Build a stateless Responses request with the native schema format."""
        url, headers, body = super().build_request(
            model_id, messages, None, timeout, api_key, tools=tools, tool_choice=tool_choice
        )
        # Text-only system, user and assistant messages support the same roles
        # and string content in both APIs. Sampling controls are omitted for
        # compatibility with reasoning models.
        body["input"] = body.pop("messages")
        body["store"] = False
        if max_output_tokens is not None:
            body["max_output_tokens"] = max_output_tokens
        if output_contract is not None and output_contract.schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": output_contract.schema_name or "verdict",
                    "schema": output_contract.schema,
                    "strict": output_contract.strict,
                }
            }
        return url, headers, body

    def parse_response(self, status: int, payload: object) -> tuple[str, TokenUsage | None]:
        """Extract completed assistant text and usage from typed output items."""
        if status < 200 or status >= 300:
            raise ProviderError(
                status_error(self.prefix, status, payload, secondary_keys=("code", "type")),
                category=categorize_http_status(status),
                http_status=status,
            )
        if not isinstance(payload, dict):
            raise ProviderError(f"openai: non-JSON response body (status {status})")
        if payload.get("error") is not None:
            raise ProviderError(
                status_error(self.prefix, status, payload, secondary_keys=("code",))
            )

        response_status = payload.get("status")
        if response_status == "incomplete":
            details = payload.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            known_reasons = (
                "max_output_tokens",
                "max_messages",
                "content_filter",
                "steered",
                "reasoning_deadline_exceeded",
            )
            label = f" ({reason})" if reason in known_reasons else ""
            raise ProviderError(f"openai: incomplete response{label}")
        if response_status != "completed":
            raise ProviderError("openai: response did not complete")

        output = payload.get("output")
        if not isinstance(output, list):
            raise ProviderError("openai: malformed response, missing output array")
        text_parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                raise ProviderError("openai: malformed response, invalid output item")
            if item.get("type") != "message":
                continue  # Reasoning and other non-message items are not answer text.
            if item.get("role") != "assistant":
                raise ProviderError("openai: malformed response, non-assistant output message")
            if item.get("status") != "completed":
                raise ProviderError("openai: incomplete output message")
            content = item.get("content")
            if not isinstance(content, list):
                raise ProviderError("openai: malformed response, missing message content")
            for block in content:
                if not isinstance(block, dict):
                    raise ProviderError("openai: malformed response, invalid content block")
                if block.get("type") == "refusal":
                    raise ProviderError("openai: response contained a refusal")
                if block.get("type") == "output_text":
                    part = block.get("text")
                    if not isinstance(part, str):
                        raise ProviderError("openai: malformed response, invalid output text")
                    text_parts.append(part)

        text = "".join(text_parts)
        if not text.strip():
            raise ProviderError("openai: empty response (no output text)")
        return text, _parse_usage(payload.get("usage"))

    def stream_request(
        self,
        model_id: str,
        messages: list[dict],
        temperature: float | None,
        timeout: float,
        api_key: str,
        output_contract: OutputContract | None = None,
        max_output_tokens: int | None = None,
        tools: list[ToolSpec] | None = None,
        tool_choice: str | None = None,
    ) -> tuple[str, dict[str, str], dict]:
        """Require callers to use the buffered fallback for streaming."""
        raise ProviderError("openai: Responses streaming is not implemented")

    def parse_sse_event(self, event: str, data: str) -> SSEDelta:
        """Responses streaming frames are currently unsupported."""
        raise ProviderError("openai: Responses streaming is not implemented")


def _parse_usage(raw: object) -> TokenUsage | None:
    """Map input/output token totals without double-counting reasoning tokens."""
    if raw is None:
        return None
    if (
        not isinstance(raw, dict)
        or any(
            type(raw.get(field)) is not int or raw[field] < 0
            for field in ("input_tokens", "output_tokens", "total_tokens")
        )
        or raw["input_tokens"] + raw["output_tokens"] != raw["total_tokens"]
    ):
        raise ProviderError("openai: malformed response usage")
    try:
        return TokenUsage(
            prompt_tokens=raw["input_tokens"],
            completion_tokens=raw["output_tokens"],
            total_tokens=raw["total_tokens"],
        )
    except (KeyError, ValidationError) as exc:
        raise ProviderError("openai: malformed response usage") from exc
