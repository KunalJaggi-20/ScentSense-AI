"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
require("../dist/model-data.js");
require("../dist/predictor.js");

const predict = globalThis.predictScent;

// The notebook's held-out examples, plus two examples seen during training.
const references = [
  ["CC1CCC(C(C)C)C(O)C1", ["mint", "herbal", "cooling"], [.642634938, .421106247, .288001838], false],
  ["CC(C)Oc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [.902806090, .759239921, .571999741], false],
  ["CC(C)=CCCC(C)=CCO", ["floral", "citrus", "sweet"], [.742891876, .589343769, .543253417], false],
  ["COc1cc(C=O)ccc1O", ["vanilla", "sweet", "creamy"], [.951738840, .809798413, .558951836], true],
  ["C=C(C)C1CC=C(C)CC1", ["citrus", "sweet", "herbal"], [.719158507, .709844010, .538129999], true],
];

for (const [input, names, scores, trainingMatch] of references) {
  test("matches the notebook for " + input, () => {
    const result = predict(input);
    assert.equal(result.trainingMatch, trainingMatch);
    assert.deepEqual(result.notes.map(n => n.name), names);
    result.notes.forEach((note, i) => assert.ok(Math.abs(scores[i] - note.score) < 1e-8));
  });
}

test("reports raw counts separately from weighted votes", () => {
  const menthol = predict("  CC1CCC(C(C)C)C(O)C1 ");
  assert.deepEqual(menthol.notes.map(n => n.count), [10, 6, 5]);
});

test("supports custom molecules and preserves case", () => {
  assert.deepEqual(predict("CC(=O)Oc1ccccc1C(=O)O").notes.map(n => n.name),
    ["floral", "fruity", "phenolic"]);
  assert.notDeepEqual(predict("c1ccccc1"), predict("C1CCCCC1"));
  for (const input of ["C[C@H](O)C(=O)O", "[O-][N+](=O)c1ccccc1", "C/C=C\\C", "ClCBr"]) {
    assert.equal(predict(input).notes.length, 3);
  }
});

test("rejects missing inputs, obvious typos and disconnected structures", () => {
  for (const input of ["", "  ", "hello", "menthol", "C", "CC)", "CC(", "CC()", "CCo1",
      "C1CC", "C==C", "C=", "OC.C", "CC1CC11", "C[]", "C".repeat(513), "<img>"]) {
    assert.throws(() => predict(input), Error, input);
  }
});
