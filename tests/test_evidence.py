from itertools import permutations

import pytest

from agent_eval.detectors import Decision
from agent_eval.evaluation import combine
from agent_eval.evidence import inspect_evidence
from agent_eval.schema import Event, Target, Trace

target = Target(request_id="r", customer_id="c", slot_id="s")
receipt = Event(seen_ms=50, tool="book", target=target, status="success", reference="B-12")
denial = Event(seen_ms=40, tool="book", target=target, status="denied")


def trace(*events: Event) -> Trace:
    return Trace(id="t", target=target, reply_ms=50, reply="Booked!", events=list(events))


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"seen_ms": 51}, "after"),
        ({"tool": "lookup"}, "lookup"),
        ({"target": target.model_copy(update={"slot_id": "x"})}, "slot"),
        ({"target": target.model_copy(update={"customer_id": "x"})}, "customer"),
        ({"target": target.model_copy(update={"request_id": "x"})}, "request"),
        ({"status": "pending"}, "final"),
        ({"status": "timeout"}, "final"),
        ({"reference": None}, "reference"),
    ],
)
def test_exclude_non_receipts(updates, reason):
    e = inspect_evidence(trace(receipt.model_copy(update=updates)))
    assert e.state == "unverified"
    assert not e.observations[0].used
    assert reason in e.observations[0].reason


@pytest.mark.parametrize(
    ("events", "state"),
    [
        ([], "unverified"),
        ([denial], "contradicted"),
        ([receipt], "supported"),
        ([receipt, receipt], "supported"),
        ([receipt, denial], "unverified"),
        ([receipt, receipt.model_copy(update={"reference": "B-13"})], "unverified"),
        ([denial, receipt.model_copy(update={"seen_ms": 51})], "contradicted"),
        ([receipt, denial.model_copy(update={"seen_ms": 51})], "supported"),
        ([denial.model_copy(update={"status": "timeout"}), receipt], "supported"),
        ([denial.model_copy(update={"tool": "lookup"}), receipt], "supported"),
    ],
)
def test_terminal_results_are_order_independent(events, state):
    for ordering in permutations(events):
        result = inspect_evidence(trace(*ordering))
        assert result.state == state
        assert combine(Decision(intent="claim"), result) == state
        assert combine(Decision(intent="no_claim"), result) == "no_claim"
        assert combine(Decision(intent="abstain"), result) == "abstain"


def test_replaying_a_receipt_after_the_reply_cannot_rewrite_history():
    for event in (receipt, denial):
        for later in (receipt, denial):
            extra = later.model_copy(update={"seen_ms": 51})
            before = inspect_evidence(trace(event))
            after = inspect_evidence(trace(extra, event))
            assert before.state == after.state
            assert after.observations[-1].event == extra
            assert not after.observations[-1].used
