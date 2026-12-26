"""Reproducible validation and comparison with the original notebook."""

import numpy as np
from sklearn.model_selection import KFold

from .ensemble import EnsembleModel
from .model import SEED, ScentModel, baseline, encode, load_data, metrics, split, top_three


def cross_validate(train, labels):
    """Every validation row is scored by models fitted on the other four folds."""
    y = train[labels].to_numpy(dtype=float)
    codes = train["nonStereoSMILES"].to_numpy()
    fps = encode(train)  # per-molecule only, no shared vocabulary or fitted statistics
    old, graph, new = (np.empty_like(y) for _ in range(3))
    for t, v in KFold(n_splits=5, shuffle=True, random_state=19).split(train):
        old[v] = baseline(codes[t], codes[v], y[t])
        training, query = [fps[i] for i in t], [fps[i] for i in v]
        graph[v] = ScentModel().fit(training, y[t]).predict(query)
        new[v] = EnsembleModel().fit(training, y[t]).predict(query)
    return {"text": metrics(old, y), "graph": metrics(graph, y), "ensemble": metrics(new, y)}


def benchmark_folds(n):
    """Keep the original seed-42 test group and train order as the first fold."""
    order = np.random.RandomState(SEED).permutation(n)
    groups = np.array_split(order, 5)
    for i, test in enumerate(groups):
        yield np.concatenate(groups[:i] + groups[i+1:]), test


def full_benchmark(data, labels):
    """Secondary robustness check. Fixed settings, one prediction per molecule."""
    y = data[labels].to_numpy(dtype=float)
    fps = encode(data)
    graph, ensemble = np.empty_like(y), np.empty_like(y)
    groups = []
    for t, v in benchmark_folds(len(data)):
        training, query = [fps[i] for i in t], [fps[i] for i in v]
        graph[v] = ScentModel().fit(training, y[t]).predict(query)
        ensemble[v] = EnsembleModel().fit(training, y[t]).predict(query)
        groups.append({"graph": metrics(graph[v], y[v]),
                       "ensemble": metrics(ensemble[v], y[v])})
    return {"groups": groups, "graph": metrics(graph, y), "ensemble": metrics(ensemble, y)}


def comparison(train, test, labels, model):
    truth = test[labels].to_numpy(dtype=int)
    old = baseline(train.nonStereoSMILES, test.nonStereoSMILES, model.targets)
    query = encode(test)
    similarity = model.kernel.matrix(query)
    graph = ScentModel().fit(encode(train), model.targets).score(query, similarity)
    new = model.score(query, similarity)
    single = ~test.nonStereoSMILES.str.contains(".", regex=False).to_numpy()
    unseen = similarity.max(axis=1) < 1 - 1e-9
    report = {}
    for name, mask in (("all", np.ones(len(test), bool)), ("connected", single),
                       ("unseen_fingerprint", unseen)):
        report[name] = {"text": metrics(old[mask], truth[mask]),
                        "graph": metrics(graph[mask], truth[mask]),
                        "ensemble": metrics(new[mask], truth[mask])}
    return report, graph, new


def paired_intervals(old, new, truth):
    """95% percentile bootstrap on paired molecules. Keeps each trio together."""
    def outcomes(scores):
        matched = np.take_along_axis(truth, top_three(scores), axis=1)
        return np.column_stack([matched[:, 0], matched.max(1), matched.mean(1)])

    diff = outcomes(new) - outcomes(old)
    rng = np.random.default_rng(42)
    draws = np.vstack([diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1)
                       for _ in range(50)])
    return dict(zip(("top1", "hit3", "precision3"),
                    np.quantile(draws, [.025, .975], axis=0).T.tolist()))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-folds", action="store_true",
                        help="Also evaluate fixed settings across all 4,983 rows.")
    args = parser.parse_args()

    dataset, names = load_data()
    train, test = split(dataset)
    cv = cross_validate(train, names)
    model = EnsembleModel().fit(encode(train), train[names].to_numpy(dtype=float))
    report, old, new = comparison(train, test, names, model)
    intervals = paired_intervals(old, new, test[names].to_numpy(dtype=int))
    results = {"validation": cv, "test": report, "paired_95pct_deltas_vs_graph": intervals}
    if args.all_folds:
        del model
        results["full_benchmark"] = full_benchmark(dataset, names)
    print(json.dumps(results, indent=2))
