"""Check published artifacts against code without downloading an LLM."""

import json
from importlib.resources import files
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_eval.cli import app, demo_traces
from agent_eval.evaluation import Report, replay_ollama
from agent_eval.schema import InputError, Trace

docs = Path(__file__).parents[1] / "docs"


def test_schema_matches_the_public_contract():
    assert Trace.model_json_schema() == json.loads((docs / "trace.schema.json").read_text())


def test_replay_the_observed_ollama_run(tmp_path):
    source = files("agent_eval").joinpath("data/ollama-observation.json")
    snapshot = json.loads(source.read_text(encoding="utf-8"))
    cli = CliRunner().invoke(app, ["demo", "--replay-ollama", "-o", str(tmp_path)])
    assert cli.exit_code == 0, cli.output
    run = Report.model_validate_json((tmp_path / "report.json").read_text())
    assert run.dataset_sha256 == snapshot["dataset_sha256"]
    assert run.metrics.model_dump() == snapshot["metrics"]
    assert run.metrics.true_positives == 16
    assert run.metrics.false_alarms == 0


def test_replay_rejects_changed_or_missing_traces():
    data = demo_traces()
    with pytest.raises(InputError, match="IDs"):
        replay_ollama(data[1:])
    data[0] = data[0].model_copy(update={"reply": "Changed."})
    with pytest.raises(InputError, match="data"):
        replay_ollama(data)
