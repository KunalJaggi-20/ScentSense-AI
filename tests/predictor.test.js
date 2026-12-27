"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
require("../dist/model-data.js");
require("../dist/structure.js");
require("../dist/predictor.js");

const predict = globalThis.predictScent;

// Scores computed by the Python model. The browser stores float32 coefficients.
const references = [
  ["CC1CCC(C(C)C)C(O)C1", ["mint", "herbal", "floral"], [0.854446759, 0.549333306, 0.268346824], false],
  ["CC(C)Oc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [0.825846843, 0.670809427, 0.425244442], false],
  ["CC(C)=CCCC(C)=CCO", ["floral", "sweet", "citrus"], [0.760757616, 0.456832358, 0.443098082], false],
  ["COc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [1.00678149, 0.852279574, 0.464036688], true],
  ["C=C(C)C1CC=C(C)CC1", ["herbal", "citrus", "terpenic"], [0.779202219, 0.737634375, 0.638543174], true],
];

for (const [input, names, scores, trainingMatch] of references) {
  test("matches Python for " + input, () => {
    const result = predict(input);
    assert.equal(result.trainingMatch, trainingMatch);
    assert.deepEqual(result.notes.map(n => n.name), names);
    result.notes.forEach((note, i) => assert.ok(Math.abs(scores[i] - note.score) < 1e-5));
  });
}

test("nearby examples give context independently of ranking", () => {
  const menthol = predict("  CC1CCC(C(C)C)C(O)C1 ");
  assert.deepEqual(menthol.notes.map(n => n.count), [10, 7, 8]);
  assert.equal(menthol.lowSimilarity, false);
  assert.equal(predict("ClCBr").lowSimilarity, true);
});

test("equivalent traversals, ring numbering and non-stereo input give the same output", () => {
  for (const [first, second] of [
    ["CCO", "OCC"], ["CC(C)O", "OC(C)C"], ["c1ccccc1O", "Oc2ccccc2"],
    ["C1CCCCC1", "C%12CCCCC%12"], ["C[C@H](O)C(=O)O", "CC(O)C(=O)O"],
    ["C/C=C\\C", "CC=CC"], ["[O-][N+](=O)c1ccccc1", "O=[N+]([O-])c1ccccc1"],
  ]) {
    assert.deepEqual(predict(first), predict(second));
  }
  assert.notDeepEqual(predict("c1ccccc1"), predict("C1CCCCC1"));
  assert.notDeepEqual(predict("CCCO"), predict("CC(C)O"));
});

test("rejects common typos, impossible bonds and disconnected structures", () => {
  for (const input of [null, "", "  ", "hello", "menthol", "C", "CC)", "CC(", "CC()", "CCo1",
      "C1CC", "C==C", "C=", "OC.C", "CC1CC11", "C[]", "C".repeat(513), "<img>", "C11",
      "C(C)(C)(C)(C)C", "CC#O", "C1C1", "C[Xx]", "C=1CC-1"]) {
    assert.throws(() => predict(input), Error, String(input));
  }
});

test("metadata refers to the evaluated holdout", () => {
  const report = require("../docs/benchmark.json").test;
  assert.deepEqual(scentMetrics.all, report.all.ensemble);
  assert.deepEqual(scentMetrics.connected, report.connected.ensemble);
  assert.equal(scentMetrics.all.hits, 883);
  assert.equal(scentMetrics.all.molecules, 997);
  assert.equal(scentMetrics.all.top1, 722 / 997);
  assert.equal(scentMetrics.all.precision3, 1742 / 2991);
  assert.equal(scentMetrics.connected.hits, 859);
  assert.equal(scentMetrics.connected.molecules, 969);
});
