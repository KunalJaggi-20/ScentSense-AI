"use strict";

// Basic syntax checks catch typing mistakes. They don't validate valence or
// canonicalize the text, since the notebook uses exactly the submitted SMILES.
function checkSmiles(text) {
  if (!text) throw new Error("Enter a SMILES string or select an example.");
  if (text.length > 512) throw new Error("Try a shorter SMILES string (up to 512 characters).");
  if (text.includes(".")) throw new Error("Enter a single structure without dot-separated fragments.");
  const tokens = /Cl|Br|[BCNOPSFIbcnops]|\[\d{0,3}(?:[A-Z][a-z]?|[bcnops]|se|as)@{0,2}(?:H\d*)?(?:[+-]+\d*)?(?::\d+)?\]|%\d\d|\d|[()=#:/\\-]/gy;
  const branches = [];
  const rings = new Map();
  let i = 0, atom = 0, current = 0, pending = false, branch = false;
  const syntaxError = "Check the SMILES spelling and punctuation. Try an example below.";
  while (i < text.length) {
    const match = tokens.exec(text);
    if (!match) throw new Error(syntaxError);
    const token = match[0];
    i = tokens.lastIndex;
    if (token === "(") {
      if (!current || pending || branch) throw new Error(syntaxError);
      branches.push(current);
      branch = true;
    } else if (token === ")") {
      if (pending || branch || !branches.length) throw new Error("Check the parentheses in your SMILES string.");
      current = branches.pop();
    } else if (/^[%0-9]/.test(token)) {
      if (!current || branch || rings.get(token) === current) throw new Error(syntaxError);
      if (rings.has(token)) rings.delete(token);
      else rings.set(token, current);
      pending = false;
    } else if (/^[-=#:/\\]$/.test(token)) {
      if (pending || !current) throw new Error(syntaxError);
      pending = true;
    } else {
      current = ++atom;
      pending = branch = false;
    }
  }
  if (branches.length) throw new Error("Check the parentheses in your SMILES string.");
  if (rings.size) throw new Error("Each ring number needs a matching number to close the ring.");
  if (pending || !current) throw new Error(syntaxError);
}

function createPredictor(data) {
  function unpack(encoded, ArrayType) {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    return new ArrayType(bytes.buffer);
  }

  const rows = unpack(data.rowStarts, Uint32Array);
  const features = unpack(data.features, Uint16Array);
  const counts = unpack(data.counts, Uint8Array);
  const voteStarts = unpack(data.voteStarts, Uint32Array);
  const votes = unpack(data.votes, Uint8Array);
  const size = rows.length - 1;
  const vocabulary = new Map(data.terms.map((term, i) => [term, i]));
  const k = 15;

  // Reconstruct the notebook's smoothed IDF and L2-normalized training rows.
  const idf = new Float64Array(vocabulary.size);
  for (const term of features) idf[term]++;
  for (let j = 0; j < idf.length; j++) idf[j] = 1 + Math.log((size + 1) / (idf[j] + 1));
  const weights = new Float64Array(counts.length);
  for (let row = 0; row < size; row++) {
    let norm = 0;
    for (let j = rows[row]; j < rows[row + 1]; j++) {
      weights[j] = counts[j] * idf[features[j]];
      norm += weights[j] ** 2;
    }
    norm = Math.sqrt(norm);
    for (let j = rows[row]; j < rows[row + 1]; j++) weights[j] /= norm;
  }

  function predict(input) {
    const text = input.trim();
    checkSmiles(text);
    const query = new Float64Array(vocabulary.size);
    for (let n = 2; n <= 5; n++) {
      for (let i = 0; i <= text.length - n; i++) {
        const id = vocabulary.get(text.slice(i, i + n));
        if (id !== undefined) query[id]++;
      }
    }
    let norm = 0;
    for (let j = 0; j < query.length; j++) {
      query[j] *= idf[j];
      norm += query[j] ** 2;
    }
    if (!norm) throw new Error("No familiar patterns found. Try a longer SMILES string.");
    norm = Math.sqrt(norm);
    for (let j = 0; j < query.length; j++) query[j] /= norm;

    // Cosine similarity is the dot product of the two normalized vectors.
    const similarities = new Float64Array(size);
    for (let row = 0; row < size; row++) {
      let dot = 0;
      for (let j = rows[row]; j < rows[row + 1]; j++) dot += weights[j] * query[features[j]];
      similarities[row] = Math.min(dot, 1);
    }
    // A stable sort keeps training order when neighbours tie at the cutoff.
    const nearest = Array.from(similarities.keys())
      .sort((a, b) => similarities[b] - similarities[a]).slice(0, k);
    const scores = new Float64Array(data.labels.length);
    const support = new Uint8Array(data.labels.length);
    let total = 0;
    for (const row of nearest) {
      const weight = similarities[row] ** 3 + 1e-12;
      total += weight;
      for (let j = voteStarts[row]; j < voteStarts[row + 1]; j++) {
        scores[votes[j]] += weight;
        support[votes[j]]++;
      }
    }
    const notes = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a])
      .slice(0, 3).map(i => ({ name: data.labels[i], score: scores[i] / total, count: support[i] }));
    return { notes, trainingMatch: similarities[nearest[0]] >= 1 - 1e-12 };
  }
  return predict;
}

globalThis.predictScent = createPredictor(globalThis.scentData);
delete globalThis.scentData;
