"""Cross-check a verdict against the exact answers sent to its extractor."""

from __future__ import annotations

from .agreement import _normalize_label
from .verdict import CouncilPosition, MinorityReport, VerdictExtractionModel

ABSTAIN = "abstain"


class BallotError(ValueError):
    """A fixed explanation suitable for a repair request."""


def _bind_answers(group: CouncilPosition | MinorityReport, seats: dict[str, str]) -> None:
    names = group.providers
    if not names or len(set(names)) != len(names) or not set(names) <= seats.keys():
        raise BallotError("Each group must name distinct responding members.")
    expected = [seats[name] for name in names]
    supplied = group.evidence_answer_ids
    if supplied and (len(supplied) != len(expected) or set(supplied) != set(expected)):
        raise BallotError("Answer IDs must match exactly the listed members of each group.")
    # Membership uniquely determines the IDs. Empty lists request that mapping.
    group.evidence_answer_ids = expected


def reconcile_ballot(extraction: VerdictExtractionModel, seats: dict[str, str]) -> None:
    """Require a complete, unambiguous assignment. Only edit the freshly parsed reply."""
    if not extraction.verdict_applies:
        return
    if len(set(seats.values())) != len(seats) or any(not key.strip() for key in seats.values()):
        raise BallotError("Each responding member needs a distinct answer ID.")

    votes: dict[str, str] = {}
    for vote in extraction.provider_votes:
        if vote.provider not in seats or vote.provider in votes:
            raise BallotError("Use only responding member names, once each.")
        label = _normalize_label(vote.position_label)
        if not label:
            raise BallotError("Each vote must identify a position or explicitly abstain.")
        votes[vote.provider] = label
    if votes.keys() != seats.keys():
        raise BallotError("Record one vote for every respondent, including explicit abstentions.")

    positions: dict[str, str] = {}
    assigned: set[str] = set()
    for position in extraction.positions:
        label = _normalize_label(position.label)
        if not label or label == ABSTAIN or label in positions:
            raise BallotError(
                "Use distinct nonempty position labels. Abstentions have no position."
            )
        positions[label] = position.label
        _bind_answers(position, seats)
        for name in position.providers:
            if name in assigned or votes[name] != label:
                raise BallotError("Assign each voting member only to their own position.")
            assigned.add(name)
    if assigned != {name for name, label in votes.items() if label != ABSTAIN}:
        raise BallotError("Every non-abstaining vote must have a matching position.")

    for vote in extraction.provider_votes:
        label = votes[vote.provider]
        vote.position_label = ABSTAIN if label == ABSTAIN else positions[label]
    for report in extraction.minority_reports:
        _bind_answers(report, seats)
    for conflict in extraction.conflicts:
        labels = [_normalize_label(label) for label in conflict.position_labels]
        if (
            len(labels) < 2
            or len(labels) != len(set(labels))
            or not set(labels) <= positions.keys()
        ):
            raise BallotError("A conflict must reference at least two distinct declared positions.")
        conflict.position_labels = [positions[label] for label in labels]
