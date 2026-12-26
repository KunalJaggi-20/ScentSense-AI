"""Train and evaluate a multi-label kernel ridge model for ScentSense."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from .features import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "curated_GS_LF_merged_4983.csv"
URL = "https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/" + CSV.name
ALPHA = 0.6
BANDWIDTH = 20.0
SEED = 42


def load_data(source=None):
    if source is None:
        source = CSV if CSV.exists() else URL
    data = pd.read_csv(source)
    labels = data.columns.drop(["nonStereoSMILES", "descriptors"]).to_numpy(dtype=str)
    codes = data["nonStereoSMILES"]
    if (len(data) != 4983 or len(labels) != 138 or codes.isna().any()
            or not codes.is_unique or not data[labels].isin([0, 1]).all().all()
            or not data[labels].any(axis=1).all()):
        raise ValueError("Expected the 4,983-row, 138-label OpenPOM dataset.")
    return data, labels


def split(data):
    return train_test_split(data, test_size=0.20, random_state=SEED)


def top_three(scores):
    return np.argsort(-scores, axis=-1, kind="stable")[..., :3]


def metrics(scores, truth):
    matched = np.take_along_axis(truth, top_three(scores), axis=1)
    hits = matched.any(axis=1)
    return {"molecules": len(truth), "hits": int(hits.sum()), "correct": int(matched.sum()),
            "top1": float(matched[:, 0].mean()), "hit3": float(hits.mean()),
            "precision3": float(matched.mean())}


def baseline(train, query, y):
    """Original text-only model. Fit the vocabulary inside each training split."""
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False)
    x = vectorizer.fit_transform(train)
    model = KNeighborsRegressor(n_neighbors=15, metric="cosine", algorithm="brute",
                                weights=lambda d: np.maximum(1 - d, 0) ** 3 + 1e-12)
    return model.fit(x, y).predict(vectorizer.transform(query))


def token_maps(fps):
    # Binary count thresholds make the path dot product sum(min(count_a, count_b)).
    # A path seen three times contributes its first, second and third occurrence.
    yield [f.circular for f in fps]
    yield [{f"{path}|{k}": 1 for path, count in f.paths.items() for k in range(count)}
           for f in fps]
    yield [dict.fromkeys(f.pairs, 1) for f in fps]


class GraphKernel:
    """Mean similarity across three sparse fingerprints and 21 shape/count features."""

    def __init__(self, train):
        self.vocabularies, self.tables, self.sizes = [], [], []
        for maps in token_maps(train):
            vectorizer = DictVectorizer()
            table = vectorizer.fit_transform(maps)
            self.vocabularies.append(vectorizer)
            self.sizes.append(np.asarray(table.sum(axis=1)).ravel())
            table.data = np.sqrt(table.data)
            self.tables.append(table)
        summary = np.asarray([fp.summary for fp in train])
        self.scale = np.maximum(summary.std(axis=0), 0.05)
        self.summary = np.minimum(summary / self.scale, 10.0)

    def matrix(self, query=None):
        if query is None:
            tables, sizes, summary = self.tables, self.sizes, self.summary
        else:
            tables, sizes = [], []
            for vec, maps in zip(self.vocabularies, token_maps(query)):
                table = vec.transform(maps)
                table.data = np.sqrt(table.data)
                tables.append(table)
                # Count unseen features in the denominator too. Ignoring them
                # would inflate similarity for unfamiliar molecules.
                sizes.append(np.array([sum(row.values()) for row in maps]))
            summary = np.minimum(np.asarray([fp.summary for fp in query]) / self.scale, 10.0)

        kernel = cdist(summary, self.summary, metric="sqeuclidean")
        kernel /= -BANDWIDTH
        np.exp(kernel, out=kernel)
        for a, b, na, nb in zip(tables, self.tables, sizes, self.sizes):
            dot = (a @ b.T).toarray()
            denom = na[:, None] + nb[None, :] - dot
            # Empty path or pair sets agree with each other.
            np.divide(dot, denom, out=dot, where=denom > 0)
            dot[denom == 0] = 1.0
            kernel += dot
        return kernel / 4


class ScentModel:
    def fit(self, train, y, alpha=ALPHA):
        self.kernel = GraphKernel(train)
        self.mean = y.mean(axis=0)
        similarity = self.kernel.matrix()
        # A shared kernel solves all 138 label regressions together.
        estimator = KernelRidge(alpha=alpha, kernel="precomputed")
        self.coefficients = estimator.fit(similarity, y - self.mean).dual_coef_
        self.targets = y
        # Bottom 5% of training rows by best NON-self match. This is a warning
        # threshold, not a calibrated error bound or a prediction filter.
        np.fill_diagonal(similarity, -1)
        self.warning_threshold = float(np.quantile(similarity.max(axis=1), 0.05))
        return self

    def score(self, query, similarity):
        return similarity @ self.coefficients + self.mean

    def predict(self, query):
        return self.score(query, self.kernel.matrix(query))

    def explain(self, smiles, labels):
        query = [fingerprint(smiles)]
        similarity = self.kernel.matrix(query)
        scores = self.score(query, similarity)[0]
        similar = similarity[0]
        indices = top_three(scores)
        nearest = np.argsort(-np.round(similar, 10), kind="stable")[:15]
        counts = self.targets[nearest].sum(axis=0)
        best = float(similar.max())
        return {
            "notes": [{"name": str(labels[i]), "score": float(scores[i]), "count": int(counts[i])}
                      for i in indices],
            "similarity": best,
            "trainingMatch": best >= 1 - 1e-9,
            "lowSimilarity": best < self.warning_threshold,
        }


def encode(frame):
    return [fingerprint(s, dataset=True) for s in frame["nonStereoSMILES"]]
