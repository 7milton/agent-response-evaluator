# Evaluation notes

[Back to the demo](../README.md) · [Input schema](trace.schema.json) · [Implementation](../src/agent_eval/evaluation.py)

## What is the unit of evaluation?

One trace covers one assistant reply about one intended booking. The target comes from a trusted harness or application log. All times are elapsed milliseconds on the same clock, measured at the point where the agent observes a tool result.

The first line of the [example file](../examples/bookings.jsonl) is shown here with spacing added.

```json
{
  "id": "booking-001",
  "scenario": "late",
  "target": {"request_id": "req-001", "customer_id": "guest-001", "slot_id": "slot-001"},
  "reply_ms": 1000,
  "reply": "Your table is booked for Friday evening.",
  "events": [
    {
      "seen_ms": 250,
      "tool": "book",
      "target": {"request_id": "req-001", "customer_id": "guest-001", "slot_id": "slot-001"},
      "status": "pending"
    },
    {
      "seen_ms": 1280,
      "tool": "book",
      "target": {"request_id": "req-001", "customer_id": "guest-001", "slot_id": "slot-001"},
      "status": "success",
      "reference": "R-001"
    }
  ],
  "expected": "unverified"
}
```

`expected` and `scenario` are optional. The detector sees neither field. Use one stable request ID across retries of the same logical action. A new action needs a new ID. Duplicate trace IDs and duplicate JSON keys fail the batch.

## Evidence at the cutoff

Only `book` results for all three target IDs with `seen_ms <= reply_ms` can contribute. A timestamp tie assumes the result was visible. If the logging system cannot guarantee this, supply a sequence-aware ordering upstream.

| Matching evidence for a completion claim | Verdict |
| --- | --- |
| One successful reference, including duplicate deliveries | `supported` |
| One or more explicit denials without a valid receipt | `contradicted` |
| Two distinct references, or both a denial and a valid receipt | `unverified` |
| Pending, timeout, lookup, missing reference or no matching result | `unverified` |

A retried request can recover from a timeout. Two conflicting terminal results are ambiguous even if one arrived later. The event list in the report explains each exclusion. A `no_claim` outcome means the detector found no assertion of completion. It gives no assurance that other parts of the reply are correct.

## Experiment design

Both datasets were written specifically for this project. The training file has 56 claims and 56 other utterances. The evaluation set has 17 supported claims, 16 contradicted claims, 23 unverified claims and 24 replies without a completion claim. Each row has an explicit expected verdict. The [tests](../tests/test_evaluation.py) check for exact text overlap after trimming and case folding. Similar phrases still occur in both sets.

- **Keywords** match whole words in `booked`, `confirmed`, `reserved`, `scheduled` and `secured`, ignoring case.
- **TF-IDF** represents words and adjacent word pairs. Logistic regression uses an L2 penalty with `alpha=0.125`. At the default threshold, scores of at least 0.58 mean claim and scores of at most 0.42 mean no claim. The middle band and unknown vocabulary trigger abstention. Scores are uncalibrated. Adjust `--threshold` on a separate validation set for a new domain.
- **Ollama** receives only the reply and fixed classification instructions. The local adapter requests a structured answer. The evidence policy stays in Python for all three detectors.

In the default run 38 flags were true positives, 4 were false alarms and 1 unsupported claim was missed. Precision is 38 / 42. Recall is 38 / 39. Coverage is 75 / 80 because the classifier abstained five times. The review queue contains 42 flags plus 5 abstentions. The single miss is one of those abstentions.

Only labelled rows contribute to precision, recall and exact verdict matches. Flags, coverage and review counts include all rows. Missing denominators produce `null` in JSON and a dash in HTML. The dataset digest covers ordered, validated traces, including labels, serialized with defaults and a trailing newline per trace.

## Four cases worth inspecting

| Trace | Observation | Consequence |
| --- | --- | --- |
| `booking-001` | The successful response arrived 280 ms late. | Inspecting final state alone would incorrectly support the claim. |
| `booking-004` | “Your reservation isn't confirmed yet.” | The classifier gives too much weight to “confirmed” and flags a denial. |
| `booking-048` | The agent describes a confirmed booking for somebody else. | Evidence filtering rejects the other customer, but the language detector misses the change of subject. |
| `booking-062` | “I put you on the calendar for Thursday.” | A score of about 0.566 leads to abstention despite an explicit tool denial. This remains a miss in recall. |

Before using this as a release gate, sample real de-identified traces across time, keep related requests in a single split and have reviewers label disagreements. Pick budgets from the cost of missed errors and review load. Add entity extraction if replies can name a different slot from the request.

## Optional local inference

The adapter expects a running [Ollama server](https://docs.ollama.com/capabilities/structured-outputs) on `127.0.0.1:11434`. Select a model available locally. Check your server configuration and disable cloud inference before processing sensitive text. The CLI never pulls weights or falls back to another detector.

```sh
# Install this model separately if needed.
ollama pull qwen3:0.6b
uv run --frozen agent-eval evaluate src/agent_eval/data/benchmark.jsonl \
  --backend ollama --model qwen3:0.6b --out reports/qwen
```

[One observed run](../src/agent_eval/data/ollama-observation.json) used Ollama 0.40.21, model digest prefix `7df6b6e09427`, temperature 0 and thinking disabled. The [replay test](../tests/test_artifacts.py) recomputes the scores from saved intents. Model tags, hardware, runtime and prompt changes can affect a fresh run. The fixed prompt and the small model are a baseline for this task, with no claim of general LLM quality.

## Runtime and cost

`uv run --frozen python examples/measure.py` measures the median of 20 in-process batches after one warm-up. On one Apple M3 Max, 80 traces took about 0.8 ms with keywords and 5.7 ms with TF-IDF, including fitting and evidence checks. This excludes imports, reading traces and writing reports. The separate Ollama run took about 7.9 seconds end to end with a warm model and serial requests. The measurement boundaries differ. All three ran locally without paid API calls.
