"""Multi-label prediction from structural similarity, neural networks and trees."""

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits

from .model import ScentModel

SEEDS = (19, 120, 221)
BLEND = (.4, .4, .2)


class DescriptorTable:
    """Fit the vocabulary and scaling once, on the current training rows only."""

    def __init__(self, train):
        self.terms = {}
        self.columns = {}
        frequencies = []
        for key in ("circular", "paths", "pairs", "basic"):
            counts = DictVectorizer(dtype=np.float32)
            matrix = counts.fit_transform([getattr(fp, key) for fp in train])
            frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
            keep = frequency >= 45
            self.terms[key] = counts.get_feature_names_out()[keep].tolist()
            frequencies.extend((key, n) for n in frequency[keep])

        data = self._raw(train)
        self.center = data.mean(axis=0)
        self.scale = data.std(axis=0) + .2
        # Both neural views and the forest always see all 85 graph properties.
        dense = len(train[0].descriptors)
        for minimum in (45, 80, 120):
            selected = [dense + i for i, (key, freq) in enumerate(frequencies)
                        if freq >= minimum and (minimum == 45 or key != "pairs")]
            self.columns[minimum] = np.array([*range(dense), *selected])

    def _raw(self, fps):
        parts = [np.array([fp.descriptors for fp in fps], dtype=np.float32)]
        for key, names in self.terms.items():
            counts = np.array([[row.get(name, 0) for name in names]
                               for row in (getattr(fp, key) for fp in fps)], dtype=float)
            parts.append(np.log1p(counts).astype(np.float32))
        return np.hstack(parts)

    def transform(self, fps):
        x = np.clip((self._raw(fps) - self.center) / self.scale, -4, 4)
        return {k: np.ascontiguousarray(x[:, indices]) for k, indices in self.columns.items()}


def fit_network(x, y, seed, power):
    """Two ReLU layers with dropout and Adam on weighted binary cross-entropy."""
    rng = np.random.default_rng(seed)
    width, batch, dropout = 128, 192, .3
    frequency = np.clip(y.mean(axis=0), 1e-6, 1 - 1e-6)
    weights = (5 / y.sum(axis=1)) ** power

    def normal(shape, scale):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    def mask(a, p):
        return (rng.random(a.shape, dtype=np.float32) > p).astype(np.float32) / (1 - p)

    w0 = normal((x.shape[1], width), 1.5 / np.sqrt(x.shape[1]))
    w1 = normal((width, width), 1.4 / np.sqrt(width))
    w2 = normal((width, y.shape[1]), .02)
    b0, b1 = np.zeros((2, width), dtype=np.float32)
    b2 = np.log(frequency / (1 - frequency))
    params = (w0, b0, w1, b1, w2, b2)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(36):
        shuffled = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            rows = shuffled[start:start + batch]
            inputs = x[rows]
            inputs *= mask(inputs, dropout / 2)
            h0 = inputs @ w0 + b0
            gate0 = (h0 > 0) * mask(h0, dropout)
            h0 *= gate0
            h1 = h0 @ w1 + b1
            gate1 = (h1 > 0) * mask(h1, dropout)
            h1 *= gate1

            error = (expit(h1 @ w2 + b2) - y[rows]) * weights[rows, None]
            grad1 = (error @ w2.T) * gate1
            grad0 = (grad1 @ w1.T) * gate0
            gradients = (inputs.T @ grad0, grad0.sum(0), h0.T @ grad1, grad1.sum(0),
                         h1.T @ error, error.sum(0))
            step += 1
            rate = np.float32(.002 * np.sqrt(1 - .999**step) / (1 - .9**step))
            for param, grad, m, v in zip(params, gradients, first, second):
                m *= .9
                m += .1 * grad
                v *= .999
                v += .001 * grad * grad
                param -= rate * m / (np.sqrt(v) + 1e-7)
    return params


def run_network(x, params):
    w0, b0, w1, b1, w2, b2 = params
    hidden = np.maximum(x @ w0 + b0, 0)
    hidden = np.maximum(hidden @ w1 + b1, 0)
    return expit(hidden @ w2 + b2)


def label_discount(y):
    """Give slightly less weight to notes often recorded together."""
    counts = y.T @ y
    norm = np.sqrt(np.maximum(counts.diagonal(), 1))
    cosine = counts / np.outer(norm, norm)
    return (1 - cosine.clip(0, 1)) ** .1


def diversify(raw, discount):
    """Preserve the first pick and apply a small overlap penalty twice."""
    scores = raw.copy()
    available = np.ones_like(scores, dtype=bool)
    rows = np.arange(len(raw))
    for _ in range(2):
        chosen = np.where(available, scores, -np.inf).argmax(axis=1)
        available[rows, chosen] = False
        scores = np.where(available, scores.clip(0, 1) * discount[chosen], scores)
    return scores


class EnsembleModel(ScentModel):
    def fit(self, train, y):
        y = np.asarray(y, dtype=float)
        if (y.sum(axis=1) == 0).any():
            raise ValueError("Each training row needs at least one recorded scent.")
        # Allow molecules with few recorded notes to carry more weight.
        super().fit(train, y * np.sqrt(5 / y.sum(axis=1, keepdims=True)))
        self.targets = y
        self.discount = label_discount(y)
        self.table = DescriptorTable(train)
        x = self.table.transform(train)
        with threadpool_limits(limits=4, user_api="blas"):
            self.networks = [(key, fit_network(x[key], y.astype(np.float32), seed, power))
                             for key, power in ((80, 0.), (45, .2)) for seed in SEEDS]
        options = dict(n_estimators=96, max_features="sqrt", random_state=19, n_jobs=2)
        self.forests = [
            ExtraTreesRegressor(min_samples_leaf=1, **options).fit(x[120], y),
            RandomForestRegressor(min_samples_leaf=2, **options).fit(x[120], y),
        ]
        return self

    def score(self, query, similarity):
        x = self.table.transform(query)
        graph = super().score(query, similarity)
        neural = np.mean([run_network(x[key], p) for key, p in self.networks], axis=0)
        forest = np.mean([model.predict(x[120]) for model in self.forests], axis=0)
        raw = BLEND[0] * graph + BLEND[1] * neural + BLEND[2] * forest
        return diversify(raw, self.discount)
