"""Integration check for every connected holdout row. Requires CSV and Node.js."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scentsense.ensemble import EnsembleModel
from scentsense.model import CSV, encode, load_data, metrics, split, top_three

NODE = """
const fs = require("node:fs");
require("./dist/model-data.js");
require("./dist/structure.js");
require("./dist/predictor.js");
const codes = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify({results: codes.map(predictScent), metrics: scentMetrics.connected}));
"""


def check():
    data, labels = load_data(CSV)
    train, test = split(data)
    single = test[~test.nonStereoSMILES.str.contains(".", regex=False)]
    model = EnsembleModel().fit(encode(train), train[labels].to_numpy(dtype=float))
    code = single.nonStereoSMILES.tolist()
    process = subprocess.run(["node", "-e", NODE], cwd=ROOT, check=True, capture_output=True,
                             input=json.dumps(code), text=True)
    actual = json.loads(process.stdout)
    query = encode(single)
    expected = model.kernel.matrix(query)
    scores = model.score(query, expected)
    indices = top_three(scores)
    assert metrics(scores, single[labels].to_numpy(dtype=int)) == actual["metrics"]
    error = 0
    for i, row in enumerate(actual["results"]):
        best = expected[i].max()
        assert abs(row["similarity"] - best) < 1e-9, code[i]
        assert row["lowSimilarity"] == (best < model.warning_threshold), code[i]
        assert row["trainingMatch"] == (best >= 1 - 1e-9), code[i]
        nearby = np.argsort(-np.round(expected[i], 10), kind="stable")[:15]
        counts = model.targets[nearby].sum(axis=0)
        for j, note in zip(indices[i], row["notes"], strict=True):
            assert note["name"] == labels[j], (code[i], note["name"], labels[j])
            assert note["count"] == counts[j], (code[i], note["count"], counts[j])
            error = max(error, abs(note["score"] - scores[i, j]))
    assert len(actual["results"]) == len(single)
    assert error < 1e-5
    print(f"All {len(single)} connected holdout rows match. Largest score difference: {error:.2g}.")


if __name__ == "__main__":
    check()
