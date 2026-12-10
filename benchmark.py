import json
import resource
import statistics
import time

from masslab import fixture, evaluate, step
from hierarchy import HierarchyReader, HierarchyRegistry


def hierarchy_document():
    return [
        {"type": "leaf", "name": "L1",
         "leaves": [{"id": "a", "point": [0.0, 0.0]}, {"id": "b", "point": [1.0, 1.0]}]},
        {"type": "leaf", "name": "L2",
         "leaves": [{"id": "c", "point": [2.0, 0.0]}, {"id": "d", "point": [0.0, 2.0]}]},
        {"type": "group", "name": "root",
         "items": [{"ref": "L1", "share": 1.0}, {"ref": "L2", "share": 1.0}]},
        {"type": "problem", "id": "p1", "x_ref": "root", "x_mass": 1.0,
         "y_ref": "root", "y_mass": 1.0, "epsilon": 0.3},
    ]


def main():
    # Flat solver/learner benchmark, unchanged.
    row = fixture(128, 96)
    runs = []
    for _ in range(5):
        start = time.perf_counter_ns()
        result = evaluate(row)
        runs.append(time.perf_counter_ns() - start)
    model = dict(theta=0., velocity=0., iteration=0)
    batch = [fixture(12, 9, k) for k in range(18, 22)]
    one = step(model, batch, 1)
    three = step(model, batch, 3)
    assert one == three

    # Hierarchical expansion: two complete leaf fragments, each referenced once
    # by one root group.  Fragments are already complete in memory, so warm up
    # once, then time three rounds; each round expands both problem sides.
    registry = HierarchyRegistry()
    for record in hierarchy_document()[:3]:
        registry.add(record)
    registry.compile("root")
    registry.expand("root", 1.0)
    registry.expand("root", 1.0)
    expansion_ms = []
    for _ in range(3):
        start = time.perf_counter_ns()
        registry.expand("root", 1.0)
        registry.expand("root", 1.0)
        expansion_ms.append((time.perf_counter_ns() - start) / 1e6)
    expansion_median_ms = statistics.median(expansion_ms)
    assert expansion_median_ms <= 0.01, expansion_median_ms

    # Parsing measured separately, including the worst-case 1-byte chunking.
    encoded = ("\n".join(json.dumps(record, ensure_ascii=False)
                         for record in hierarchy_document()) + "\n").encode("utf-8")
    parse_runs = []
    for chunk in (len(encoded), 1):
        start = time.perf_counter_ns()
        reader = HierarchyReader()
        for i in range(0, len(encoded), chunk):
            reader.feed(encoded[i:i + chunk])
        parsed = reader.feed(b"", final=True)
        parse_runs.append(dict(chunk_bytes=chunk, ms=(time.perf_counter_ns() - start) / 1e6,
                               problems=len(parsed)))

    # Training on the expanded problem measured separately.
    start = time.perf_counter_ns()
    trained = step(dict(theta=0., velocity=0., iteration=0), parsed, 1)
    train_ms = (time.perf_counter_ns() - start) / 1e6

    print(json.dumps(dict(
        flat_shape=[128, 96], flat_times_ns=runs, flat_median_ns=statistics.median(runs),
        residual=result["residual"], converged=result["converged"],
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        multiprocess_exact=one == three,
        expansion_rounds_ms=expansion_ms,
        expansion_median_ms=expansion_median_ms,
        expansion_budget_ms=0.01,
        parsing=parse_runs,
        train_expanded_ms=train_ms,
        trained_model=trained,
    ), indent=2))


if __name__ == "__main__":
    main()
