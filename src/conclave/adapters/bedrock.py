"""Text-only Amazon Bedrock Converse adapter for a fixed custom endpoint.

The configured URL identifies the model, including its inference profile if
applicable. The existing custom-endpoint bearer transport and env-var contract
are reused. Converse requests put system instructions in a separate list of
text blocks, and model turns in ``messages``. Sampling parameters are omitted
for compatibility with reasoning models.
"""

from __future__ import annotations

from ..logging import get_logger
from ..models import TokenUsage, categorize_http_status
from .base import AgenticResponse, OutputContract, ProviderError, SSEDelta, ToolSpec, status_error
from .openai_compat import OpenAICompatAdapter

logger = get_logger(__name__)


class BedrockAdapter(OpenAICompatAdapter):
    """Speak Bedrock Converse over the configured, single-model endpoint."""

    supports_streaming = False
    supports_tool_calls = False

    def __init__(self, completions_url: str, env_var: str) -> None:
        super().__init__(prefix="bedrock", completions_url=completions_url, env_vars=(env_var,))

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
        """Map plain-text conversation turns and the optional token cap."""
        # Obtain the same URL and bearer headers as any custom endpoint.
        url, headers, _ = super().build_request(
            model_id, messages, None, timeout, api_key, tools=tools, tool_choice=tool_choice
        )
        if output_contract is not None:
            logger.warning("bedrock: structured output is unsupported; sending free-prose request")

        system: list[dict[str, str]] = []
        turns: list[dict] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise ProviderError(
                    "bedrock: Converse requires plain-text system, user or assistant messages",
                    category="bad_request",
                )
            if role == "system":
                system.append({"text": content})
            else:
                turns.append({"role": role, "content": [{"text": content}]})

        body: dict = {"messages": turns}
        if system:
            body["system"] = system
        if max_output_tokens is not None:
            body["inferenceConfig"] = {"maxTokens": max_output_tokens}
        return url, headers, body

    def parse_response(self, status: int, payload: object) -> tuple[str, TokenUsage | None]:
        """Return visible assistant text only after a complete Converse turn."""
        if not 200 <= status < 300:
            raise ProviderError(
                status_error(self.prefix, status, payload, secondary_keys=("type",)),
                category=categorize_http_status(status),
                http_status=status,
            )
        if not isinstance(payload, dict):
            raise ProviderError(f"bedrock: non-JSON response body (status {status})")

        stop_reason = payload.get("stopReason")
        if stop_reason not in ("end_turn", "stop_sequence"):
            raise ProviderError("bedrock: incomplete or unsupported response stopReason")

        try:
            message = payload["output"]["message"]
            blocks = message["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(
                "bedrock: malformed response, missing output.message.content"
            ) from exc
        if message.get("role") != "assistant" or not isinstance(blocks, list):
            raise ProviderError("bedrock: malformed response, invalid assistant content")

        parts: list[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                raise ProviderError("bedrock: malformed response content block")
            if "text" in block:
                value = block["text"]
                if not isinstance(value, str):
                    raise ProviderError("bedrock: malformed response text block")
                parts.append(value)
            # Other blocks, including reasoningContent, are not visible answer text.
        text = "".join(parts)
        if not text.strip():
            raise ProviderError("bedrock: empty response (no text content)")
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
        """Reject streaming; the provider call path uses a buffered fallback."""
        raise ProviderError("bedrock: Converse streaming is unsupported")

    def parse_sse_event(self, event: str, data: str) -> SSEDelta:
        """Converse uses a separate streaming protocol; no SSE parser applies."""
        raise ProviderError("bedrock: Converse streaming is unsupported")

    def parse_agentic_response(self, status: int, payload: object) -> AgenticResponse:
        """This adapter supports plain text only."""
        raise ProviderError("bedrock: agentic tool calling is unsupported")


def _parse_usage(raw: object) -> TokenUsage | None:
    """Map Converse's required non-negative integer counts when usage is supplied."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProviderError("bedrock: malformed response usage")
    counts = [raw.get(key) for key in ("inputTokens", "outputTokens", "totalTokens")]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ProviderError("bedrock: malformed response usage counts")
    return TokenUsage(prompt_tokens=counts[0], completion_tokens=counts[1], total_tokens=counts[2])
