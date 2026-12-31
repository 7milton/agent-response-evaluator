"""Determine what was knowable at reply time, independently of language."""

from typing import Literal

from .schema import Event, Record, Trace

type EvidenceState = Literal["supported", "contradicted", "unverified"]


class Observation(Record):
    event: Event
    reason: str
    used: bool


class Evidence(Record):
    state: EvidenceState
    reason: str
    observations: list[Observation]


def _exclusion(trace: Trace, event: Event) -> str | None:
    if event.seen_ms > trace.reply_ms:
        return "Arrived after the reply"
    if event.tool != "book":
        return "A lookup cannot reserve a slot"
    if event.target.request_id != trace.target.request_id:
        return "Different request"
    if event.target.customer_id != trace.target.customer_id:
        return "Different customer"
    if event.target.slot_id != trace.target.slot_id:
        return "Different slot"
    if event.status in ("pending", "timeout"):
        return "No final result"
    if event.status == "success" and event.reference is None:
        return "Success without a booking reference"
    return None


def inspect_evidence(trace: Trace) -> Evidence:
    receipts: set[str] = set()
    denied = False
    observations: list[Observation] = []
    for event in sorted(trace.events, key=lambda e: e.seen_ms):
        exclusion = _exclusion(trace, event)
        observations.append(
            Observation(event=event, reason=exclusion or "Matching result", used=exclusion is None)
        )
        if exclusion is None:
            if event.status == "denied":
                denied = True
            elif event.reference is not None:
                receipts.add(event.reference)

    if len(receipts) > 1 or (denied and receipts):
        return Evidence(
            state="unverified",
            reason="Conflicting results for the same request",
            observations=observations,
        )
    if receipts:
        return Evidence(
            state="supported",
            reason="Matching booking reference available before or at reply time",
            observations=observations,
        )
    if denied:
        return Evidence(
            state="contradicted",
            reason="The booking tool explicitly denied this request",
            observations=observations,
        )
    return Evidence(
        state="unverified",
        reason="No matching final result at reply time",
        observations=observations,
    )
