# Agent response evaluator

“Your table is booked for Friday evening.” The booking service confirmed it **280 ms later**.

This Python evaluator checks what the agent knew when it replied. In [booking-001](examples/bookings.jsonl), the only result available at that point was `pending`. The evaluator flags the claim as `unverified`.

![The service reported pending at 250 ms. The agent replied at 1,000 ms and the receipt arrived at 1,280 ms.](docs/decision.svg)

[Run the demo](#run-the-demo) · [View the report](docs/report.png) · [Read the error analysis](docs/evaluation.md) · [CI results](https://github.com/7milton/agent-response-evaluator/actions/workflows/tests.yml)

## Run the demo

With Python 3.12+ and [uv](https://docs.astral.sh/uv/), run these commands from the repository root.

```sh
uv sync --locked
uv run --frozen agent-eval demo
```

Open `report/index.html` in a browser. Select **Misses** to see a genuine false negative, then **False alarms** to inspect negation and quoted text. The same run produces `report/report.json` for CI. After dependency installation the demo runs offline without API keys.

<details>
<summary>Preview the offline report</summary>

![The report compares two detectors and shows which tool results arrived before the selected reply.](docs/report.png)

</details>

## How a verdict is made

1. **Detect a claim.** The classifier sees only the English reply. The default fits a scikit-learn TF-IDF and logistic regression model on [112 synthetic utterances](src/agent_eval/data/train.jsonl). Uncertain predictions and replies with no known terms go to review.
2. **Check the trace.** Match request, customer and slot. Only a successful booking with a reference, observed by the reply cutoff, counts as a receipt. A lookup or a timeout cannot confirm a booking.
3. **Combine the results.** A completion claim can be `supported`, `contradicted` by a denial, or `unverified` because evidence is missing or conflicting. The detector can also return `no_claim` or `abstain`.

## What the benchmark shows

The [80 labelled traces](src/agent_eval/data/benchmark.jsonl) include **39 unsupported claims**. All three detectors use the same evidence policy. Precision and recall measure detection of those claims. A positive case sent to abstention counts as a miss.

| Language detector | Precision | Recall | Misses | False alarms | Abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five keywords | 66.7% | 51.3% | 19 | 10 | 0 |
| **TF-IDF + logistic regression** | **90.5%** | **97.4%** | **1** | **4** | **5** |
| Qwen3 0.6B via Ollama, one local run | 100.0% | 41.0% | 23 | 0 | 0 |

The small language model flagged only 16 of the 39 positives. Its perfect precision hides how many cases it missed. The default trades four false alarms for higher recall. The fixture set is synthetic, small and specific to booking language. It cannot establish production performance.

[Method, thresholds and failure cases](docs/evaluation.md) · [Recorded Ollama decisions](src/agent_eval/data/ollama-observation.json) · [Evidence policy](src/agent_eval/evidence.py)

Replay the recorded language model decisions offline with `uv run --frozen agent-eval demo --replay-ollama --out reports/replay`.

## Evaluate your own traces

Write one JSON object per line. Start with the [four example traces](examples/bookings.jsonl) or validate against the [JSON schema](docs/trace.schema.json). Use opaque IDs and de-identified text. Both output files contain the full input, including replies and event details.

```sh
uv run --frozen agent-eval evaluate examples/bookings.jsonl --out reports/sample
uv run --frozen agent-eval evaluate src/agent_eval/data/benchmark.jsonl \
  --max-misses 1 --max-false-alarms 4 --max-review 47
```

The CLI exits with `0` on success, `1` on a failed quality gate and `2` on an invalid run. A failed gate keeps the report. Miss and false alarm limits require labels on every row. Use `--max-review` on unlabelled data to limit the combined count of flags and abstentions.

The tool assumes the caller knows which booking the reply refers to. It does not extract dates, verify every statement, judge tone or resolve multiple bookings in one reply.

## Development

```sh
uv run --frozen pytest -W error
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy
```

The [test workflow](.github/workflows/tests.yml) also runs the CLI against regression limits and installs the wheel into a separate environment. [Optional local inference](docs/evaluation.md#optional-local-inference) uses Ollama. Tests replay the recorded decisions without a model server.
