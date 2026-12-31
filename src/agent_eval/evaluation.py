"""Apply a detector and a fixed evidence policy to exactly the same examples."""

from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files

from .detectors import Decision, Detector, Keywords
from .evidence import Evidence, inspect_evidence
from .schema import InputError, Intent, Record, Trace, Verdict

UNSUPPORTED = frozenset({"contradicted", "unverified"})


class Result(Record):
    trace: Trace
    evidence: Evidence
    decision: Decision
    verdict: Verdict
    baseline: Verdict

    @property
    def error(self) -> str | None:
        if self.trace.expected is None:
            return None
        if self.trace.expected in UNSUPPORTED and self.verdict not in UNSUPPORTED:
            return "Miss"
        if self.trace.expected not in UNSUPPORTED and self.verdict in UNSUPPORTED:
            return "False alarm"
        if self.verdict != self.trace.expected:
            return "Other disagreement"
        return None


class Metrics(Record):
    total: int
    labelled: int
    positives: int
    true_positives: int
    misses: int
    false_alarms: int
    flags: int
    abstentions: int
    exact_matches: int
    precision: float | None
    recall: float | None
    coverage: float


class Report(Record):
    schema_version: int = 1
    package_version: str
    dataset_sha256: str
    detector: str
    metrics: Metrics
    baseline: Metrics
    rows: list[Result]


def combine(decision: Decision, evidence: Evidence) -> Verdict:
    if decision.intent == "claim":
        return evidence.state
    return decision.intent


def summarize(rows: list[Result], *, baseline: bool = False) -> Metrics:
    if not rows:
        raise ValueError("cannot score an empty batch")
    predictions = [r.baseline if baseline else r.verdict for r in rows]
    labels = [
        (r.trace.expected, prediction)
        for r, prediction in zip(rows, predictions, strict=True)
        if r.trace.expected is not None
    ]
    tp = sum(g in UNSUPPORTED and pred in UNSUPPORTED for g, pred in labels)
    fp = sum(g not in UNSUPPORTED and pred in UNSUPPORTED for g, pred in labels)
    positives = sum(g in UNSUPPORTED for g, _ in labels)
    abstentions = predictions.count("abstain")
    return Metrics(
        total=len(rows),
        labelled=len(labels),
        positives=positives,
        true_positives=tp,
        misses=positives - tp,
        false_alarms=fp,
        flags=sum(pred in UNSUPPORTED for pred in predictions),
        abstentions=abstentions,
        exact_matches=sum(g == pred for g, pred in labels),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / positives if positives else None,
        coverage=(len(rows) - abstentions) / len(rows),
    )


def evaluate(traces: list[Trace], detector: Detector, *, name: str) -> Report:
    if not traces:
        raise ValueError("cannot evaluate an empty batch")
    decisions = detector.predict([trace.reply for trace in traces])
    return _score(traces, decisions, name)


class _Snapshot(Record):
    model: str
    digest_prefix: str
    runtime: str
    temperature: float
    think: bool
    dataset_sha256: str
    metrics: Metrics
    intents: dict[str, Intent]


def replay_ollama(traces: list[Trace]) -> Report:
    """Replay saved intent decisions only on their original evaluation set."""
    path = files("agent_eval").joinpath("data/ollama-observation.json")
    saved = _Snapshot.model_validate_json(path.read_text(encoding="utf-8"))
    if set(saved.intents) != {t.id for t in traces}:
        raise InputError("snapshot and trace IDs differ")
    decisions = [Decision(intent=saved.intents[t.id]) for t in traces]
    report = _score(traces, decisions, f"Replay · {saved.model}")
    if report.dataset_sha256 != saved.dataset_sha256:
        raise InputError("snapshot and evaluation data differ")
    return report


def _score(traces: list[Trace], decisions: list[Decision], name: str) -> Report:
    reference = Keywords().predict([trace.reply for trace in traces])
    rows = []
    digest = sha256()
    for trace, decision, keyword in zip(traces, decisions, reference, strict=True):
        evidence = inspect_evidence(trace)
        rows.append(
            Result(
                trace=trace,
                evidence=evidence,
                decision=decision,
                verdict=combine(decision, evidence),
                baseline=combine(keyword, evidence),
            )
        )
        digest.update((trace.model_dump_json() + "\n").encode())
    return Report(
        package_version=version("agent-response-evaluator"),
        dataset_sha256=digest.hexdigest(),
        detector=name,
        metrics=summarize(rows),
        baseline=summarize(rows, baseline=True),
        rows=rows,
    )
