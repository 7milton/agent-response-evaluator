"""Export a portable report. Both formats contain the original replies."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from jinja2 import Environment, PackageLoader, StrictUndefined

from .evaluation import Report


def percentage(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def as_html(report: Report) -> str:
    env = Environment(
        loader=PackageLoader("agent_eval"), autoescape=True, undefined=StrictUndefined
    )
    env.filters["pct"] = percentage
    return env.get_template("report.html").render(report=report)


def _write(path: Path, text: str) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
    ) as stream:
        stream.write(text)
        stream.close()
        Path(stream.name).replace(path)


def export(report: Report, output: Path) -> None:
    html = as_html(report)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "report.json", report.model_dump_json(indent=2) + "\n")
    _write(output / "index.html", html)
