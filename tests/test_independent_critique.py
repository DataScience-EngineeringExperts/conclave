"""Offline regression coverage for independent adversarial review."""

import json

import pytest
from typer.testing import CliRunner

from conclave import Council, cli
from conclave.config import ConclaveConfig
from conclave.models import CouncilResult, ModelAnswer
from tests.conftest import install_council_script, make_failed_answer, make_ok_answer, make_response

MODELS = {
    "writer": "openai/first",
    "critic": "anthropic/second",
    "alias": "openai/first",
    "mirror": "xai/first",
    "other": "gemini/third",
}


def council(*members, judge="writer", cache=False):
    return Council(
        models=list(members), synthesizer=judge, config=ConclaveConfig(models=MODELS), cache=cache
    )


def ok(name):
    return make_ok_answer(name, MODELS[name])


@pytest.mark.parametrize("extra", [None, "alias", "mirror", "failed", "blank"])
async def test_no_independent_critic_preserves_evidence_and_skips_judge(monkeypatch, keys, extra):
    roster = ["writer"]
    script = {"writer": ok("writer")}
    if extra is not None:
        name = extra if extra in MODELS else "critic"
        roster.append(name)
        script[name] = ok(name)
        if extra == "failed":
            script[name] = make_failed_answer(name, MODELS[name], "quota", 429)
        if extra == "blank":
            script[name].answer = "  \t"
    calls = install_council_script(monkeypatch, script)
    result = await council(*roster, judge="other>writer").adversarial("q")
    adv = result.adversarial
    assert result.degraded and not adv.review_complete
    assert adv.independent_critique_count == 0
    assert adv.verdict is result.synthesis is None
    assert adv.judge is adv.judge_model_id is adv.judge_is_proposer is None
    assert result.synthesis_error == adv.verdict_error
    assert "independent critique" in adv.verdict_error
    assert calls == roster
    assert [a.name for a in result.answers] == roster
    assert len(result.manifest.receipts) == len(roster)
    assert not result.manifest.adjudication_succession
    assert not result.primary_failed_over
    assert result.manifest.providers_called == roster
    assert [r.name for r in result.manifest.receipts] == roster
    assert all(r.phase != "judge" for r in result.manifest.receipts)


async def test_critics_are_relative_to_actual_proposer(monkeypatch, keys):
    bad = ok("critic")
    bad.answer = " "
    calls = install_council_script(
        monkeypatch, {"critic": bad, "writer": ok("writer"), "alias": ok("alias")}
    )
    r = await council("critic", "writer", "alias").adversarial("q")
    assert r.adversarial.proposer == "writer"
    assert r.degraded and not r.adversarial.review_complete
    assert r.answers[0].failure_category == "malformed_response"
    assert calls == ["critic", "writer", "alias"]


async def test_judge_gets_only_distinct_critics(keys, patch_call_model):
    prompts = []

    def handler(model, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        return make_response(f"reply-{len(prompts)}")

    patch_call_model(handler)
    config = ConclaveConfig(models={**MODELS, "critic2": MODELS["critic"]})
    c = Council(models=["writer", "alias", "critic", "critic2"], synthesizer="alias", config=config)
    r = await c.adversarial("q")
    assert r.adversarial.review_complete and not r.degraded
    assert r.adversarial.independent_critique_count == 1
    assert r.adversarial.judge_is_proposer is True
    assert len(r.adversarial.critiques) == 3
    assert "reply-3" in prompts[-1]
    assert "reply-2" not in prompts[-1] and "reply-4" not in prompts[-1]


async def test_blank_judge_is_terminal(keys, monkeypatch):
    blank = ok("other")
    blank.answer = "  "
    calls = install_council_script(
        monkeypatch, {"writer": ok("writer"), "critic": ok("critic"), "other": blank}
    )
    r = await council("writer", "critic", judge="other>writer").adversarial("q")
    assert calls == ["writer", "critic", "other"]
    assert r.degraded and not r.adversarial.review_complete
    assert r.adversarial.verdict is None
    assert r.manifest.adjudication_succession[-1].outcome == "terminal_failure"
    assert r.manifest.adjudication_succession[-1].failure_category == "malformed_response"


@pytest.mark.parametrize(
    ("field", "missing"), [("critiques", []), ("judge", " "), ("judge_model_id", None)]
)
async def test_incomplete_review_retries_then_caches_success(
    monkeypatch, keys, tmp_path, field, missing
):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    script = {
        "writer": ok("writer"),
        "critic": make_failed_answer("critic", MODELS["critic"], "timeout", 408),
    }
    calls = install_council_script(monkeypatch, script)
    c = council("writer", "critic", cache=True)
    first = await c.adversarial("q")
    assert first.degraded and not list(tmp_path.rglob("*.json"))
    script["critic"] = ok("critic")
    second = await c.adversarial("q")
    assert not second.cached and second.adversarial.review_complete
    third = await c.adversarial("q")
    assert third.cached and third.adversarial.review_complete
    assert len(calls) == 5
    # An incomplete archive cannot make itself complete via saved computed fields.
    path = next(tmp_path.rglob("*.json"))
    data = json.loads(path.read_text())
    data["result"]["adversarial"][field] = missing
    archived = CouncilResult.model_validate(data["result"])
    assert archived.degraded and not archived.adversarial.review_complete
    path.write_text(json.dumps(data))
    assert not (await c.adversarial("q")).cached
    assert len(calls) == 8


@pytest.mark.parametrize("as_json", [False, True])
def test_single_member_cli_keeps_proposal_and_exits_three(monkeypatch, keys, tmp_path, as_json):
    monkeypatch.setattr(cli, "load_config", lambda: ConclaveConfig(models=MODELS))
    calls = install_council_script(monkeypatch, {"writer": ok("writer")})
    path = tmp_path / "result.json"
    args = [
        "ask",
        "q",
        "-c",
        "writer",
        "-s",
        "writer",
        "--mode",
        "adversarial",
        "--json-output",
        str(path),
    ]
    result = CliRunner().invoke(cli.app, args + (["--json"] if as_json else []))
    assert result.exit_code == 3 and calls == ["writer"]
    payload = json.loads(path.read_text())
    assert payload["degraded"] and payload["adversarial"]["independent_critique_count"] == 0
    assert payload["adversarial"]["review_complete"] is False
    assert payload["adversarial"]["proposal"]["answer"]
    assert payload["synthesis"] is None
    if as_json:
        assert json.loads(result.stdout) == payload
    else:
        assert "independent critique" in result.output.lower()
        assert "VERDICT" not in result.stdout


def test_blank_proposal_cli_is_no_answer(monkeypatch, keys):
    monkeypatch.setattr(cli, "load_config", lambda: ConclaveConfig(models=MODELS))
    blank = ModelAnswer(name="writer", model_id=MODELS["writer"], answer="  ")
    calls = install_council_script(monkeypatch, {"writer": blank})
    res = CliRunner().invoke(
        cli.app, ["ask", "q", "-c", "writer", "-s", "writer", "--mode", "adversarial", "--json"]
    )
    assert res.exit_code == 1 and calls == ["writer"]
    assert json.loads(res.stdout)["synthesis"] is None
