"use strict";

// Inference only. The exported model already contains the learned coefficients.
function createPredictor(data) {
  if (data.format !== 2) throw new Error("Incompatible ScentSense model. Rebuild the preview.");
  function unpack(encoded, Type) {
    const raw = atob(encoded);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Type(bytes.buffer);
  }
  const { size, scale, labels } = data;
  const train = unpack(data.summary, Float64Array);
  const coefficients = unpack(data.coefficients, Float32Array);
  const voteStarts = unpack(data.voteStarts, Uint32Array);
  const votes = unpack(data.votes, Uint8Array);
  const tables = data.tables.map(item => {
    const vocab = new Map(item.terms.map((term, i) => [term, i]));
    const starts = unpack(item.starts, Uint32Array);
    const indices = unpack(item.indices, Uint16Array);
    const counts = item.counts && unpack(item.counts, Uint16Array);
    const totals = new Uint32Array(size);
    const weights = new Float64Array(indices.length);
    for (let row = 0; row < size; row++) {
      for (let i = starts[row]; i < starts[row + 1]; i++) {
        const count = counts ? counts[i] : 1;
        weights[i] = Math.sqrt(count);
        totals[row] += count;
      }
    }
    return { vocab, starts, indices, totals, weights };
  });
  // Release base64 strings after the arrays have been decoded.
  const { mean, warningThreshold, bandwidth } = data;
  data = null;

  function predict(input) {
    const { maps, summary } = globalThis.scentFingerprint(input);
    const normalized = summary.map((value, j) => Math.min(10, value / scale[j]));
    const similarity = new Float64Array(size);
    for (let row = 0; row < size; row++) {
      let distance = 0;
      for (let j = 0; j < scale.length; j++) {
        distance += (normalized[j] - train[row * scale.length + j]) ** 2;
      }
      similarity[row] = Math.exp(-distance / bandwidth);
    }
    tables.forEach(({ vocab, starts, indices, totals, weights }, t) => {
      const query = new Float64Array(vocab.size);
      let total = 0;
      for (const [term, count] of maps[t]) {
        total += count; // Includes unknown patterns, as in the Python model.
        const id = vocab.get(term);
        if (id !== undefined) query[id] = Math.sqrt(count);
      }
      for (let row = 0; row < size; row++) {
        let dot = 0;
        for (let j = starts[row]; j < starts[row + 1]; j++) dot += weights[j] * query[indices[j]];
        const denom = total + totals[row] - dot;
        similarity[row] += denom === 0 ? 1 : dot / denom;
      }
    });

    const scores = Float64Array.from(mean);
    for (let row = 0; row < size; row++) {
      similarity[row] /= 4;
      const offset = row * labels.length;
      for (let i = 0; i < labels.length; i++) scores[i] += similarity[row] * coefficients[offset + i];
    }

    // Neighbor counts add context only. Ranking comes from kernel ridge above.
    const order = similarity.map(value => Math.round(value * 1e10));
    const nearest = Array.from(order.keys()).sort((a, b) => order[b] - order[a]).slice(0, 15);
    const counts = new Uint8Array(labels.length);
    for (const row of nearest) {
      for (let j = voteStarts[row]; j < voteStarts[row + 1]; j++) counts[votes[j]]++;
    }
    const best = similarity[nearest[0]];
    const notes = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a])
      .slice(0, 3).map(i => ({ name: labels[i], score: scores[i], count: counts[i] }));
    return { notes, similarity: best, trainingMatch: best >= 1 - 1e-9, lowSimilarity: best < warningThreshold };
  }
  return predict;
}

globalThis.scentMetrics = { all: globalThis.scentData.metrics, connected: globalThis.scentData.connected };
globalThis.predictScent = createPredictor(globalThis.scentData);
delete globalThis.scentData;
