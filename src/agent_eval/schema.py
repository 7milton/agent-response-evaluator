"""Input contracts. An event time is when the agent saw a result."""

import json
from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

type Key = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,95}$")]
type Millis = Annotated[int, Field(ge=0)]
type Reply = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
type Gold = Literal["supported", "contradicted", "unverified", "no_claim"]
type Verdict = Gold | Literal["abstain"]
type Intent = Literal["claim", "no_claim", "abstain"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Target(Record):
    request_id: Key
    customer_id: Key
    slot_id: Key


class Event(Record):
    seen_ms: Millis
    tool: Literal["book", "lookup"]
    target: Target
    status: Literal["success", "denied", "pending", "timeout"]
    reference: Key | None = None


class Trace(Record):
    id: Key
    target: Target
    reply_ms: Millis
    reply: Reply
    events: Annotated[list[Event], Field(max_length=1000)]
    scenario: Key | None = None
    expected: Gold | None = None


class TrainingRow(Record):
    reply: Reply
    claim: bool


class InputError(ValueError):
    """Safe to display, even if input contains customer data."""


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON field")
        result[key] = value
    return result


def read_traces(lines: Iterable[str]) -> list[Trace]:
    """Fail the batch on the first invalid row. Never echo the original payload."""
    traces: list[Trace] = []
    ids: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            trace = Trace.model_validate(json.loads(line, object_pairs_hook=_unique_pairs))
        except ValidationError as exc:
            err = exc.errors(include_input=False, include_url=False)[0]
            # Unknown field names may contain sensitive input too.
            path = err["loc"][:-1] if err["type"] == "extra_forbidden" else err["loc"]
            where = ".".join(map(str, path)) or "object"
            raise InputError(f"line {number}, {where}: {err['type']}") from None
        except InputError as exc:
            raise InputError(f"line {number}: {exc}") from None
        except (ValueError, RecursionError):
            raise InputError(f"line {number}: invalid JSON") from None
        if trace.id in ids:
            raise InputError(f"line {number}: duplicate trace id")
        ids.add(trace.id)
        traces.append(trace)
    if not traces:
        raise InputError("expected at least one trace")
    return traces
