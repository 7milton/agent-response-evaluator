import pytest

from agent_eval.cli import demo_traces
from agent_eval.detectors import Decision, Keywords, Tfidf, training_rows
from agent_eval.evaluation import evaluate
from agent_eval.schema import read_traces


def test_synthetic_text_split_and_annotations():
    rows = training_rows()
    traces = demo_traces()
    train = {r.reply.strip().casefold() for r in rows}
    test = {t.reply.strip().casefold() for t in traces}
    assert len(rows) == len(train) == 112
    assert len(traces) == len(test) == 80
    assert train.isdisjoint(test)
    assert all(t.expected is not None for t in traces)


def test_published_benchmark_is_reproducible():
    run = evaluate(demo_traces(), Tfidf(), name="tfidf")
    m, b = run.metrics, run.baseline
    assert (m.labelled, m.positives, m.true_positives) == (80, 39, 38)
    assert (m.flags, m.misses, m.false_alarms, m.abstentions) == (42, 1, 4, 5)
    assert (b.flags, b.misses, b.false_alarms, b.abstentions) == (30, 19, 10, 0)
    assert m.precision == pytest.approx(38 / 42)
    assert m.recall == pytest.approx(38 / 39)
    assert m.coverage == pytest.approx(75 / 80)
    assert (m.exact_matches, b.exact_matches) == (71, 42)
    assert [r.trace.id for r in run.rows if r.error == "Miss"] == ["booking-062"]


def test_unknown_labels_do_not_count_as_correct_negatives_or_false_alarms():
    trace = demo_traces()[0].model_copy(update={"expected": None})
    m = evaluate([trace], Keywords(), name="reference").metrics
    assert (m.labelled, m.flags, m.false_alarms, m.exact_matches) == (0, 1, 0, 0)
    assert m.precision is m.recall is None


def test_distinguish_abstention_from_no_claim_and_count_missed_positive():
    class Unsure:
        def predict(self, replies):
            assert replies == [first.reply, second.reply]
            return [Decision(intent="abstain") for _ in replies]

    first, second = demo_traces()[0:3:2]
    m = evaluate([first, second], Unsure(), name="unsure").metrics
    assert (m.misses, m.abstentions, m.false_alarms) == (1, 2, 0)
    assert m.recall == m.coverage == 0
    assert m.precision is None


def test_detector_cannot_drop_inputs_silently():
    class Empty:
        def predict(self, replies):
            return []

    with pytest.raises(ValueError):
        evaluate(demo_traces(), Empty(), name="defective")


def test_unknown_words_abstain():
    assert Tfidf().predict(["zzzzzzz"])[0].intent == "abstain"


@pytest.mark.parametrize("threshold", [0.5, 1.1, float("nan")])
def test_bad_threshold(threshold):
    with pytest.raises(ValueError):
        Tfidf(threshold)


def test_order_and_labels_do_not_change_inferences():
    first = demo_traces()[:5]
    changed = [
        row.model_copy(update={"scenario": "another", "expected": None}) for row in reversed(first)
    ]
    detector = Tfidf()
    a = evaluate(first, detector, name="tfidf")
    b = evaluate(changed, detector, name="tfidf")
    assert a.dataset_sha256 != b.dataset_sha256
    assert [r.verdict for r in a.rows] == [r.verdict for r in reversed(b.rows)]
    reloaded = read_traces([row.model_dump_json() for row in first])
    assert evaluate(reloaded, detector, name="tfidf").dataset_sha256 == a.dataset_sha256
