import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_eval.cli import app, demo_traces
from agent_eval.evaluation import Report
from agent_eval.schema import InputError, read_traces

runner = CliRunner()
example = Path(__file__).parents[1] / "examples/bookings.jsonl"


def test_demo_creates_a_portable_report(tmp_path):
    result = runner.invoke(app, ["demo", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = Report.model_validate_json((tmp_path / "report.json").read_text())
    html = (tmp_path / "index.html").read_text()
    assert len(report.rows) == 80
    assert html.count("<article ") == 80
    assert "booking-062" in html
    assert "97.4%" in html
    assert "Arrived after the reply" in html
    assert "+280 ms" in html
    assert 'src="http' not in html


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["--max-misses", "0"], 0),
        (["--max-false-alarms", "0"], 1),
        (["--max-review", "2"], 1),
        (["--max-review", "3"], 0),
        (["--threshold", "1", "--max-review", "3"], 1),
        (["--threshold", "0.5"], 2),
        (["--backend", "ollama"], 2),
        (["--model", "unused"], 2),
        (["--backend", "keywords", "--threshold", "0.7"], 2),
        (["--backend", "keywords"], 0),
    ],
)
def test_gates_keep_the_report_on_quality_failure(tmp_path, args, code):
    result = runner.invoke(app, ["evaluate", str(example), "-o", str(tmp_path), *args])
    assert result.exit_code == code, result.output
    assert (tmp_path / "index.html").exists() == (code != 2)
    if code == 1:
        assert "Gate failed" in result.output


def test_escape_untrusted_reply_and_handle_unlabelled_input(tmp_path):
    reply = "</script><img src=x onerror=alert(1)>"
    trace = demo_traces()[0].model_copy(update={"expected": None, "reply": reply})
    path = tmp_path / "custom.jsonl"
    path.write_text(trace.model_dump_json())
    args = ["evaluate", str(path), "-o", str(tmp_path)]
    assert runner.invoke(app, [*args, "--max-misses", "0"]).exit_code == 2
    assert runner.invoke(app, args).exit_code == 0
    html = (tmp_path / "index.html").read_text()
    assert reply not in html and "&lt;/script&gt;" in html
    assert "Add expected verdicts" in html
    assert json.loads((tmp_path / "report.json").read_text())["rows"][0]["trace"]["reply"] == reply


@pytest.mark.parametrize(
    "change",
    [
        {"reply_ms": -1},
        {"reply_ms": True},
        {"reply_ms": "10"},
        {"events": [{}]},
        {"id": "padded "},
        {"expected": "abstain"},
        {"reply": "   "},
        {"PRIVATE-DATA": "PRIVATE-DATA"},
    ],
)
def test_invalid_trace_has_a_line_number_without_payload(change):
    row = demo_traces()[0].model_dump()
    with pytest.raises(InputError, match="line 2") as exc:
        read_traces(["", json.dumps(row | change)])
    assert "PRIVATE-DATA" not in str(exc.value)


def test_no_ambiguous_json_or_duplicate_trace_ids():
    line = demo_traces()[0].model_dump_json()
    with pytest.raises(InputError, match="duplicate trace"):
        read_traces([line, line])
    with pytest.raises(InputError, match="duplicate JSON"):
        read_traces(['{"nested":{"key":1,"key":2}}'])
    with pytest.raises(InputError, match="at least one"):
        read_traces(["", "\t"])


def test_results_cannot_overwrite_input(tmp_path):
    path = tmp_path / "report.json"
    original = example.read_bytes()
    path.write_bytes(original)
    result = runner.invoke(app, ["evaluate", str(path), "-o", str(tmp_path)])
    assert result.exit_code == 2
    assert path.read_bytes() == original


def test_invalid_json_does_not_get_logged(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text("NOT-JSON-PRIVATE")
    result = runner.invoke(app, ["evaluate", str(path), "-o", str(tmp_path)])
    assert result.exit_code == 2
    assert "NOT-JSON-PRIVATE" not in result.output
    assert "line 1" in result.output
