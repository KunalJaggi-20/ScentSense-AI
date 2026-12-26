"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
require("../dist/model-data.js");
require("../dist/structure.js");
require("../dist/predictor.js");

const predict = globalThis.predictScent;

// Scores computed by the Python model. The browser stores float32 coefficients.
const references = [
  ["CC1CCC(C(C)C)C(O)C1", ["mint", "herbal", "floral"], [.783586809, .579043989, .332917199], false],
  ["CC(C)Oc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [.760363066, .695902730, .469959329], false],
  ["CC(C)=CCCC(C)=CCO", ["floral", "sweet", "green"], [.862801007, .658540238, .619653426], false],
  ["COc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [1.042340312, .989845323, .450444696], true],
  ["C=C(C)C1CC=C(C)CC1", ["herbal", "sweet", "citrus"], [.923165300, .817524414, .812487198], true],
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
  assert.equal(scentMetrics.all.hits, 876);
  assert.equal(scentMetrics.all.molecules, 997);
  assert.equal(scentMetrics.connected.hits, 853);
  assert.equal(scentMetrics.connected.molecules, 969);
});
