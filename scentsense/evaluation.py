"""Reproducible validation and comparison with the original notebook."""

import numpy as np
from sklearn.model_selection import KFold

from .model import ScentModel, baseline, encode, load_data, metrics, split, top_three


def cross_validate(train, labels):
    """Every validation row is scored by models fitted on the other four folds."""
    y = train[labels].to_numpy(dtype=float)
    codes = train["nonStereoSMILES"].to_numpy()
    fps = encode(train)  # per-molecule only, no shared vocabulary or fitted statistics
    old, new = np.empty_like(y), np.empty_like(y)
    for t, v in KFold(n_splits=5, shuffle=True, random_state=19).split(train):
        old[v] = baseline(codes[t], codes[v], y[t])
        model = ScentModel().fit([fps[i] for i in t], y[t])
        new[v] = model.predict([fps[i] for i in v])
    return {"text": metrics(old, y), "graph": metrics(new, y)}


def comparison(train, test, labels, model):
    truth = test[labels].to_numpy(dtype=int)
    old = baseline(train.nonStereoSMILES, test.nonStereoSMILES, model.targets)
    similarity = model.kernel.matrix(encode(test))
    new = similarity @ model.coefficients + model.mean
    single = ~test.nonStereoSMILES.str.contains(".", regex=False).to_numpy()
    unseen = similarity.max(axis=1) < 1 - 1e-9
    report = {}
    for name, mask in (("all", np.ones(len(test), bool)), ("connected", single),
                       ("unseen_fingerprint", unseen)):
        report[name] = {"text": metrics(old[mask], truth[mask]),
                        "graph": metrics(new[mask], truth[mask])}
    return report, old, new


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
    import json

    dataset, names = load_data()
    train, test = split(dataset)
    cv = cross_validate(train, names)
    model = ScentModel().fit(encode(train), train[names].to_numpy(dtype=float))
    report, old, new = comparison(train, test, names, model)
    intervals = paired_intervals(old, new, test[names].to_numpy(dtype=int))
    print(json.dumps({"validation": cv, "test": report, "paired_95pct_deltas": intervals}, indent=2))
