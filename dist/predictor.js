"use strict";

// Inference only. The exported model already contains the learned coefficients.
function createPredictor(data) {
  if (data.format !== 3) throw new Error("Incompatible ScentSense model. Rebuild the preview.");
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
  const { terms, blend } = data.ensemble;
  const center = unpack(data.ensemble.center, Float32Array);
  const deviation = unpack(data.ensemble.deviation, Float32Array);
  const discount = unpack(data.ensemble.discount, Float32Array);
  const columns = Object.entries(data.ensemble.columns)
    .map(([key, indices]) => [key, unpack(indices, Uint16Array)]);
  const networks = data.ensemble.networks.map(net => ({
    view: net.view,
    layers: net.layers.map(layer => ({
      weights: unpack(layer.weights, Float32Array),
      bias: unpack(layer.bias, Float32Array),
    })),
  }));
  const trees = data.ensemble.trees.map(tree => {
    const feature = unpack(tree.feature, Int16Array);
    const cuts = unpack(tree.threshold, Float32Array);
    const threshold = new Float32Array(feature.length);
    let j = 0;
    for (let i = 0; i < feature.length; i++) {
      if (feature[i] >= 0) threshold[i] = cuts[j++];
    }
    return { feature, threshold, pointer: unpack(tree.pointer, Uint16Array),
      members: unpack(tree.members, Uint16Array) };
  });

  function transform({ descriptors, counts }) {
    const raw = descriptors.slice();
    for (const [kind, names] of Object.entries(terms)) {
      for (const name of names) raw.push(Math.log1p(counts[kind].get(name) || 0));
    }
    const x = Float32Array.from(raw, (v, i) => {
      const centered = Math.fround(Math.fround(v) - center[i]);
      return Math.min(4, Math.max(-4, centered / deviation[i]));
    });
    const views = {};
    for (const [key, ids] of columns) views[key] = Float32Array.from(ids, i => x[i]);
    return views;
  }

  function neuralScores(views) {
    const total = new Float64Array(labels.length);
    for (const { view, layers } of networks) {
      let input = views[view];
      for (const [level, { weights, bias }] of layers.entries()) {
        const out = Float64Array.from(bias);
        for (let i = 0; i < input.length; i++) {
          if (input[i] === 0) continue;
          const offset = i * out.length;
          for (let j = 0; j < out.length; j++) out[j] += input[i] * weights[offset + j];
        }
        if (level + 1 < layers.length) input = out.map(v => Math.max(0, v));
        else for (let j = 0; j < out.length; j++) total[j] += 1 / (1 + Math.exp(-out[j]));
      }
    }
    return total.map(v => v / networks.length);
  }

  function forestScores(x) {
    const total = new Float64Array(labels.length);
    for (const { feature, pointer, threshold, members } of trees) {
      let node = 0;
      while (feature[node] >= 0) {
        node = x[feature[node]] <= threshold[node] ? node + 1 : pointer[node];
      }
      // The leaf contains row IDs, one per training draw (including repeats).
      const n = -feature[node];
      for (let i = pointer[node]; i < pointer[node] + n; i++) {
        const row = members[i];
        for (let j = voteStarts[row]; j < voteStarts[row + 1]; j++) total[votes[j]] += 1 / n;
      }
    }
    return total.map(v => v / trees.length);
  }

  function combine(graph, fp) {
    const x = transform(fp);
    const neural = neuralScores(x), forest = forestScores(x[120]);
    const scores = graph.map((v, i) => blend[0]*v + blend[1]*neural[i] + blend[2]*forest[i]);
    // Keep each chosen score and reduce remaining scores for overlapping notes.
    const chosen = new Set();
    for (let k = 0; k < 2; k++) {
      let best = -1;
      for (let i = 0; i < scores.length; i++) {
        if (!chosen.has(i) && (best === -1 || scores[i] > scores[best])) best = i;
      }
      chosen.add(best);
      for (let i = 0; i < scores.length; i++) if (!chosen.has(i)) {
        scores[i] = Math.min(1, Math.max(0, scores[i])) * discount[best * labels.length + i];
      }
    }
    return scores;
  }

  // Release base64 strings after the arrays have been decoded.
  const { mean, warningThreshold, bandwidth } = data;
  data = null;

  function predict(input) {
    const fp = globalThis.scentFingerprint(input);
    const { maps, summary } = fp;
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

    const graph = Float64Array.from(mean);
    for (let row = 0; row < size; row++) {
      similarity[row] /= 4;
      const offset = row * labels.length;
      for (let i = 0; i < labels.length; i++) graph[i] += similarity[row] * coefficients[offset + i];
    }

    const scores = combine(graph, fp);
    // The closest 15 molecules give extra context, independent of ranking.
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
