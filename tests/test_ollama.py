import json

import httpx
import pytest

from agent_eval.detectors import ModelError, Ollama
from agent_eval.evaluation import evaluate
from agent_eval.schema import Target, Trace


def test_local_request_contains_only_the_reply_and_instructions(monkeypatch):
    def post(self, url, *, json):
        request = self.build_request("POST", url, json=json)
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        assert json["stream"] is False and json["options"]["temperature"] == 0
        assert json["format"]["additionalProperties"] is False
        assert json["messages"][1] == {"role": "user", "content": "I booked it!"}
        assert b"private" not in request.content and b"unverified" not in request.content
        return httpx.Response(
            200, json={"message": {"content": '{"intent":"claim"}'}, "done": True}, request=request
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    trace = Trace(
        id="private-id",
        reply="I booked it!",
        target=Target(request_id="private-1", customer_id="private-2", slot_id="private-3"),
        events=[],
        reply_ms=100,
        expected="unverified",
    )
    result = evaluate([trace], Ollama("test:1"), name="test")
    assert result.metrics.true_positives == 1


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        {"done": False, "message": {"content": '{"intent":"claim"}'}},
        {"done": True, "message": {"content": "nonsense"}},
        {"done": True, "message": {"content": '{"intent":"invalid"}'}},
        {"done": True, "message": {"content": '{"intent":"claim","extra":false}'}},
    ],
)
def test_invalid_output_never_becomes_a_negative(monkeypatch, body):
    def post(self, url, **kwargs):
        return httpx.Response(
            200, content=json.dumps(body), request=self.build_request("POST", url)
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    with pytest.raises(ModelError):
        Ollama("local").predict(["Reply"])


def test_no_silent_fallback_on_timeout(monkeypatch):
    def post(*args, **kwargs):
        raise httpx.TimeoutException("private")

    monkeypatch.setattr(httpx.Client, "post", post)
    with pytest.raises(ModelError) as err:
        Ollama("test").predict(["Reply"])
    assert "private" not in str(err.value)


@pytest.mark.parametrize("model", ["", "remote:cloud", "model-cloud", "name with spaces"])
def test_require_a_local_model_name(model):
    with pytest.raises(ValueError):
        Ollama(model)
