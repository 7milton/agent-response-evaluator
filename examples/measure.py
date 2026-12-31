"""Time the in-process scoring path, including training and evidence checks."""

from statistics import median
from time import perf_counter

from agent_eval.cli import demo_traces
from agent_eval.detectors import Keywords, Tfidf
from agent_eval.evaluation import evaluate


def main() -> None:
    data = demo_traces()
    for detector in (Keywords, Tfidf):
        times = []
        for _ in range(21):
            start = perf_counter()
            evaluate(data, detector(), name=detector.__name__)
            times.append(perf_counter() - start)
        print(f"{detector.__name__}: {median(times[1:]) * 1000:.2f} ms per {len(data)} traces")


if __name__ == "__main__":
    main()
