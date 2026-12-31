"""Pinned, opt-in evidence review profiles and read-only model discovery."""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

import httpx
import typer
import yaml

from . import transport
from .adapters import resolve_adapter
from .config import ConclaveConfig
from .contract_watch import watch
from .providers import _resolve_key

app = typer.Typer(help="Inspect the science review panel without running inference.")
app.command("watch")(watch)
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
MODELS = {
    "astra63": "openai/gpt-6.3-astra",
    "fable52": "anthropic/claude-fable-5-2",
    "glm54": "fireworks/accounts/fireworks/models/glm-5p4",
    "grok47": "xai/grok-4.7",
    "kimi31": "fireworks/accounts/fireworks/models/kimi-k3p1-pro",
    "opus56": "anthropic/claude-opus-5-6",
    "deepv4": "deepseek/deepseek-v4-pro",
    "qwen38": "fireworks/accounts/fireworks/models/qwen3p8-max",
    "minimax4": "fireworks/accounts/fireworks/models/minimax-m4",
}
CORE = ["astra63", "fable52", "glm54"]
CATALOGS = {
    "openai": "https://api.openai.com/v1/models",
    "anthropic": "https://api.anthropic.com/v1/models",
    "xai": "https://api.x.ai/v1/models",
    "fireworks": "https://api.fireworks.ai/inference/v1/models",
    "deepseek": "https://api.deepseek.com/models",
}


def science_config() -> dict:
    """Return a standalone profile. The ordinary default council stays untouched."""
    return {
        "endpoints": {
            "fireworks": {"completions_url": FIREWORKS_URL, "env_var": "FIREWORKS_API_KEY"}
        },
        "models": MODELS.copy(),
        "councils": {
            "default": list(CORE),
            "science_core": list(CORE),
            "science_challenge": [*CORE, "grok47", "kimi31"],
            "science_comparison": ["deepv4", "qwen38", "minimax4"],
        },
        "synthesizer": "astra63",
        "max_output_tokens": 8192,
        "synthesizer_chain": [],
        "cache": False,
    }


@app.command("profile")
def profile() -> None:
    """Print a standalone YAML profile for use with CONCLAVE_CONFIG."""
    typer.echo(yaml.safe_dump(science_config(), sort_keys=False), nl=False)


def _ids(data: object) -> set[str]:
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError("unexpected model list")
    result = set()
    for row in data["data"]:
        name = row.get("id") if isinstance(row, dict) else None
        if not isinstance(name, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,199}", name
        ):
            raise ValueError("unexpected model ID")
        result.add(name)
    return result


def _inventory(provider: str, client: httpx.Client) -> dict:
    # Use only the bundled vendor routes, never an address from a user profile or response.
    url = CATALOGS[provider]
    pins = [m for m in MODELS.values() if m.startswith(provider + "/")]
    target = pins[0]
    adapter = resolve_adapter(target, ConclaveConfig(**science_config()))
    key = _resolve_key(adapter)
    if not key:
        return {"status": "unconfigured"}
    endpoint, headers, _ = adapter.build_request(
        target, [{"role": "user", "content": "catalog"}], None, 10.0, key
    )
    if urlsplit(endpoint).netloc != urlsplit(url).netloc:
        return {"status": "route mismatch"}
    params: dict[str, str] = {"limit": "100"} if provider == "anthropic" else {}
    ids: set[str] = set()
    for _ in range(20):
        response = client.get(url, headers=headers, params=params, follow_redirects=False)
        if response.status_code != 200:
            return {"status": "HTTP " + str(response.status_code)}
        data = response.json()
        page = _ids(data)
        if key in str(page):
            return {"status": "unexpected catalog content"}
        ids.update(page)
        if not data.get("has_more"):
            break
        cursor = data.get("last_id")
        if provider != "anthropic" or cursor not in page or params.get("after_id") == cursor:
            return {"status": "incomplete catalog"}
        params["after_id"] = cursor
    else:
        return {"status": "incomplete catalog"}
    if provider == "fireworks":
        ids = {s for s in ids if s.startswith("accounts/fireworks/models/")}
    pinned = {m.split("/", 1)[1] for m in pins}
    return {
        "status": "listed",
        "pinned": sorted(ids & pinned),
        "missing": sorted(pinned - ids),
        "other": sorted(ids - pinned),
    }


@app.command("discover")
def discover(
    provider: str = typer.Option(
        "all", "--provider", help="openai, anthropic, fireworks, xai, deepseek or all"
    ),
) -> None:
    """Compare provider catalogs to pinned IDs. No inference or automatic substitutions."""
    if provider != "all" and provider not in CATALOGS:
        raise typer.BadParameter("Choose one of " + ", ".join(CATALOGS))
    transport.guard_transport_logging()
    result = {}
    with httpx.Client(timeout=10.0, follow_redirects=False) as client:
        for name in CATALOGS if provider == "all" else [provider]:
            try:
                result[name] = _inventory(name, client)
            except (httpx.HTTPError, ValueError, TypeError):
                result[name] = {"status": "catalog unavailable"}
    typer.echo(json.dumps(result, indent=2, sort_keys=True))
    if any(r["status"] != "listed" or r.get("missing") for r in result.values()):
        raise typer.Exit(1)
