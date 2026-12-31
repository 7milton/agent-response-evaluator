"""Command-line entry points. 0 = success, 1 = quality gate, 2 = invalid run."""

from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import typer

from .detectors import Detector, Keywords, ModelError, Ollama, Tfidf
from .evaluation import Report, evaluate, replay_ollama
from .render import export, percentage
from .schema import InputError, Trace, read_traces

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, rich_markup_mode=None)
Out = Annotated[Path, typer.Option("--out", "-o", help="Directory for index.html and report.json")]
Limit = Annotated[int | None, typer.Option(min=0)]


class Backend(StrEnum):
    tfidf = "tfidf"
    keywords = "keywords"
    ollama = "ollama"


def _detector(backend: Backend, model: str | None, threshold: float | None) -> tuple[Detector, str]:
    if backend != Backend.ollama and model is not None:
        raise InputError("--model requires --backend ollama")
    if backend != Backend.tfidf and threshold is not None:
        raise InputError("--threshold requires --backend tfidf")
    if backend == Backend.ollama:
        if not model:
            raise InputError("--backend ollama requires a local --model")
        try:
            return Ollama(model), f"Ollama · {model}"
        except ValueError as exc:
            raise InputError(str(exc)) from None
    if backend == Backend.keywords:
        return Keywords(), "Keywords"
    confidence = 0.58 if threshold is None else threshold
    if not 0.5 < confidence <= 1:
        raise InputError("--threshold must be above 0.5 and at most 1")
    return Tfidf(confidence), f"TF-IDF · {confidence:g}"


def _write_report(report: Report, out: Path) -> None:
    export(report, out)
    m = report.metrics
    typer.echo(
        f"{report.detector} | {m.total} traces | {m.flags} flags | {m.abstentions} abstentions"
    )
    if m.labelled:
        typer.echo(
            f"{m.labelled} labelled | precision {percentage(m.precision)} | "
            f"recall {percentage(m.recall)} | {m.misses} misses | {m.false_alarms} false alarms"
        )
    typer.echo(f"HTML: {out / 'index.html'}\nJSON: {out / 'report.json'}")


def _fail(exc: Exception) -> None:
    message = (
        str(exc) if isinstance(exc, (InputError, ModelError)) else "check file paths and UTF-8"
    )
    typer.echo(f"Evaluation failed: {message}", err=True)
    raise typer.Exit(2) from None


def demo_traces() -> list[Trace]:
    data = files("agent_eval").joinpath("data/benchmark.jsonl")
    return read_traces(data.read_text(encoding="utf-8").splitlines())


@app.command()
def demo(
    out: Out = Path("report"),
    replay: Annotated[
        bool, typer.Option("--replay-ollama", help="Use recorded local model decisions.")
    ] = False,
) -> None:
    """Run the synthetic benchmark entirely offline."""
    try:
        traces = demo_traces()
        if replay:
            report = replay_ollama(traces)
        else:
            detector, name = _detector(Backend.tfidf, None, None)
            report = evaluate(traces, detector, name=name)
        _write_report(report, out)
    except (OSError, UnicodeError, InputError) as exc:
        _fail(exc)


@app.command("evaluate")
def evaluate_file(
    input_path: Annotated[Path, typer.Argument(help="UTF-8 JSON Lines traces")],
    out: Out = Path("report"),
    backend: Backend = Backend.tfidf,
    model: str | None = None,
    threshold: float | None = None,
    max_misses: Limit = None,
    max_false_alarms: Limit = None,
    max_review: Limit = None,
) -> None:
    """Evaluate traces. Review includes unsupported claims and abstentions."""
    try:
        if input_path.resolve() in {(out / f).resolve() for f in ("index.html", "report.json")}:
            raise InputError("output would replace input")
        with input_path.open(encoding="utf-8") as stream:
            traces = read_traces(stream)
        if (max_misses is not None or max_false_alarms is not None) and any(
            t.expected is None for t in traces
        ):
            raise InputError("miss and false alarm limits require a label on every trace")
        detector, name = _detector(backend, model, threshold)
        report = evaluate(traces, detector, name=name)
        _write_report(report, out)
        m = report.metrics
        for metric, actual, limit in (
            ("misses", m.misses, max_misses),
            ("false alarms", m.false_alarms, max_false_alarms),
            ("review", m.flags + m.abstentions, max_review),
        ):
            if limit is not None and actual > limit:
                typer.echo(f"Gate failed: {metric} {actual} > {limit}", err=True)
                raise typer.Exit(1)
    except (OSError, UnicodeError, InputError, ModelError) as exc:
        _fail(exc)
