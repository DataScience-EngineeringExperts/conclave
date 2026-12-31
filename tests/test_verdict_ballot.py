"""Independent responder and answer references must agree before scoring."""

import json
from itertools import permutations

import pytest

from conclave.council import Council
from conclave.models import CouncilResult, EliteResult, ModelAnswer
from conclave.verdict_synthesis import extract_verdict


def answers():
    return [
        ModelAnswer(name=name, model_id="test/" + name, answer=stance, answer_id=key)
        for name, stance, key in (("A", "yes", "a"), ("B", "yes", "b"), ("C", "no", "c"))
    ]


def ballot():
    return {
        "verdict_applies": True,
        "verdict_type": "review",
        "headline": "Two in favor",
        "recommendation": "Consider dissent",
        "positions": [
            dict(
                label="yes", summary="Agree", providers=["A", "B"], evidence_answer_ids=["a", "b"]
            ),
            dict(label="no", summary="Dissent", providers=["C"], evidence_answer_ids=["c"]),
        ],
        "provider_votes": [
            dict(provider=name, position_label=stance)
            for name, stance in zip("ABC", ("yes", "yes", "no"), strict=True)
        ],
        "minority_reports": [dict(providers=["C"], claim="Wait", evidence_answer_ids=["c"])],
        "conflicts": [dict(topic="decision", position_labels=["yes", "no"])],
    }


async def run(*outputs, members=None):
    calls = []

    async def reply(name, model_id, messages, **kwargs):
        output = outputs[min(len(calls), len(outputs) - 1)]
        calls.append(messages)
        return ModelAnswer(
            name=name,
            model_id=model_id,
            answer=(output if isinstance(output, str) else json.dumps(output)),
        )

    result = await extract_verdict(
        "Decide",
        answers() if members is None else members,
        synthesizer_name="judge",
        synthesizer_model_id="test/judge",
        call_model_func=reply,
    )
    return result, calls


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda d: d["provider_votes"].pop(), id="missing-dissenter"),
        pytest.param(lambda d: d["provider_votes"].clear(), id="empty"),
        pytest.param(
            lambda d: d["provider_votes"].append(dict(provider="C", position_label="yes")),
            id="duplicate-last",
        ),
        pytest.param(
            lambda d: d["provider_votes"].insert(0, dict(provider="C", position_label="yes")),
            id="duplicate-first",
        ),
        pytest.param(
            lambda d: d["provider_votes"].append(dict(provider="D", position_label="yes")),
            id="unknown",
        ),
        pytest.param(
            lambda d: d["provider_votes"][2].update(position_label="yes"), id="vote-position"
        ),
        pytest.param(
            lambda d: d["provider_votes"][2].update(position_label="other"), id="undeclared"
        ),
        pytest.param(lambda d: d["positions"][1].update(label="  YES "), id="label-collision"),
        pytest.param(
            lambda d: d["positions"][0].update(providers=["A", "A"]), id="duplicate-member"
        ),
        pytest.param(
            lambda d: d["positions"][0].update(providers=["A", "B", "C"]), id="two-positions"
        ),
        pytest.param(
            lambda d: d["positions"][1].update(evidence_answer_ids=["a"]), id="wrong-seat"
        ),
        pytest.param(
            lambda d: d["positions"][0].update(evidence_answer_ids=["b"]), id="partial-evidence"
        ),
        pytest.param(
            lambda d: d["positions"][1].update(evidence_answer_ids=["foreign-answer"]),
            id="unknown-answer",
        ),
        pytest.param(
            lambda d: d["minority_reports"][0].update(providers=["D"]), id="unknown-minority"
        ),
        pytest.param(
            lambda d: d["minority_reports"][0].update(evidence_answer_ids=["a"]),
            id="wrong-minority",
        ),
        pytest.param(
            lambda d: d["conflicts"][0].update(position_labels=["yes", "other"]),
            id="unknown-conflict",
        ),
        pytest.param(
            lambda d: d["conflicts"][0].update(position_labels=["yes", "yes"]), id="same-conflict"
        ),
    ],
)
async def test_inconsistent_assignments_exhaust_one_repair(corrupt):
    bad = ballot()
    corrupt(bad)
    result, calls = await run(bad)
    assert len(calls) == 2
    assert result.verdict is None
    assert result.verdict_absent_reason == "verdict extraction failed schema validation"
    assert result.failure_category == "malformed_response"
    assert len(result.attempt_receipts) == 2
    assert "foreign-answer" not in calls[1][-1]["content"]


async def test_repair_recovers_dissent_and_reordering_cannot_erase_it():
    bad = ballot()
    bad["provider_votes"].pop()
    for votes in permutations(ballot()["provider_votes"]):
        good = ballot()
        good["provider_votes"] = votes
        result, calls = await run(bad, good)
        assert len(calls) == 2
        assert result.verdict.consensus_score == pytest.approx(2 / 3)
        assert result.verdict.conflicts[0].consensus_score == pytest.approx(2 / 3)


async def test_repeated_json_key_cannot_replace_a_vote_array():
    data = json.dumps(ballot())
    result, calls = await run('{"provider_votes":[],' + data[1:])
    assert len(calls) == 2 and result.verdict is None


async def test_shared_provider_gets_distinct_seats():
    members = answers()
    members[2].name = "A"
    data = ballot()
    for group in data["positions"] + data["minority_reports"]:
        group["providers"] = ["Seat " + str("ABC".index(n) + 1) for n in group["providers"]]
    for index, vote in enumerate(data["provider_votes"], 1):
        vote["provider"] = f"Seat {index}"
    result, calls = await run(data, members=members)
    assert "from Seat 1" in calls[0][1]["content"]
    assert "from Seat 3" in calls[0][1]["content"]
    assert result.verdict.consensus_score == pytest.approx(2 / 3)
    assert members[0].name == members[2].name == "A"


async def test_no_ambiguous_evidence_identity():
    members = answers()
    members[2].answer_id = "a"
    data = ballot()
    data["positions"][1]["evidence_answer_ids"] = ["a"]
    data["minority_reports"][0]["evidence_answer_ids"] = ["a"]
    result, _ = await run(data, members=members)
    assert result.verdict is None


async def test_abstention_is_visible_and_never_unanimous_or_ready():
    data = ballot()
    data["positions"].pop()
    data["conflicts"].clear()
    data["minority_reports"].clear()
    data["provider_votes"][2]["position_label"] = "abstain"
    members = answers()
    members[2].answer = "Cannot decide"
    result, calls = await run(data, members=members)
    assert len(calls) == 1
    assert result.verdict.consensus_score is None
    assert result.verdict.consensus_label == "none"
    council = CouncilResult(
        prompt="Decide", mode="elite", elite=EliteResult(), verdict=result.verdict
    )
    Council._set_elite_readiness(council)
    assert council.elite.decision_readiness == "not_ready"


async def test_empty_references_are_resolved_from_actual_seats():
    data = ballot()
    for group in data["positions"] + data["minority_reports"]:
        group["evidence_answer_ids"] = []
    data["positions"][0]["providers"].reverse()
    data["provider_votes"][0]["position_label"] = "  YES "
    result, calls = await run(data)
    assert len(calls) == 1
    assert result.verdict.positions[0].evidence_answer_ids == ["b", "a"]
    assert result.verdict.minority_reports[0].evidence_answer_ids == ["c"]
    assert result.verdict.consensus_score == pytest.approx(2 / 3)


def test_repeated_model_with_distinct_aliases_is_supported():
    from conclave.config import ConclaveConfig

    config = ConclaveConfig(models={"left": "test/chat", "right": "test/chat"})
    assert Council(models=["left", "right"], config=config).requested_models == ["left", "right"]
    with pytest.raises(ValueError, match="distinct"):
        Council(models=["left", "left"], config=config)
