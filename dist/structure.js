"use strict";

// Browser counterpart of scentsense/features.py. Only single, connected
// structures are accepted for interactive predictions.
(() => {
  const elements = new Set("B C N O P S F Cl Br I b c n o p s H Na K Mg Ca Si Al Fe V Co Zn Cr Ti Cu He Bi".split(" "));
  const limits = { C: 4, O: 2, N: 3, F: 1, Cl: 1, Br: 1, I: 1 };
  const extra = bond => bond === "=" ? 1 : (bond === "#" ? 2 : 0);
  const aromatic = name => /^[a-z]/.test(name);
  const syntax = "Check the atoms, bonds and parentheses in your SMILES string.";

  function atomName(token) {
    if (!token.startsWith("[")) return token;
    const name = token.slice(1, -1).replace(/^\d+|@|:\d+$/g, "");
    const element = name.match(/^(?:[A-Z][a-z]?|[bcnops])/)[0];
    if (!elements.has(element)) throw new Error("This element is outside the model’s supported SMILES subset.");
    return ["C", "O", "N", "c"].includes(element) && !/[+-]/.test(name) ? element : name;
  }

  function parse(input) {
    if (typeof input !== "string" || !input.trim()) throw new Error("Enter a SMILES string or select an example.");
    const text = input.trim();
    if (text.length > 512) throw new Error("Try a shorter SMILES string (up to 512 characters).");
    if (text.includes(".")) throw new Error("Enter a single structure without dot-separated fragments.");
    const pattern = /Cl|Br|[BCNOPSFIbcnops]|\[\d{0,3}(?:[A-Z][a-z]?|[bcnops])@{0,2}(?:H\d*)?(?:[+-]+\d*)?(?::\d+)?\]|%\d\d|\d|[()=#:/\\-]/gy;
    const atoms = [], edges = [], branches = [], rings = new Map();
    let current = null, pending = "", branch = false, pos = 0;

    function connect(a, b, bond) {
      if (a === b || edges[a].some(([j]) => j === b)) throw new Error(syntax);
      bond ||= aromatic(atoms[a]) && aromatic(atoms[b]) ? ":" : "-";
      edges[a].push([b, bond]);
      edges[b].push([a, bond]);
    }

    while (pos < text.length) {
      const match = pattern.exec(text);
      if (!match) throw new Error(syntax);
      const token = match[0];
      pos = pattern.lastIndex;
      if (token === "(") {
        if (current === null || pending || branch) throw new Error(syntax);
        branches.push(current);
        branch = true;
      } else if (token === ")") {
        if (!branches.length || branch || pending) throw new Error(syntax);
        current = branches.pop();
      } else if (/^[-=#:/\\]$/.test(token)) {
        if (current === null || pending) throw new Error(syntax);
        pending = ["/", "\\"].includes(token) ? "-" : token;
      } else if (/^[%0-9]/.test(token)) {
        if (current === null || branch) throw new Error(syntax);
        if (rings.has(token)) {
          const [start, bond] = rings.get(token);
          rings.delete(token);
          if (pending && bond && pending !== bond) throw new Error(syntax);
          connect(start, current, pending || bond);
        } else rings.set(token, [current, pending]);
        pending = "";
      } else {
        const index = atoms.length;
        atoms.push(atomName(token));
        edges.push([]);
        if (current !== null) connect(current, index, pending);
        current = index;
        pending = "";
        branch = false;
      }
    }
    if (branches.length || pending || current === null) throw new Error(syntax);
    if (rings.size) throw new Error("Each ring number needs a matching number to close the ring.");
    if (atoms.length < 2) throw new Error("The predictor needs at least two connected atoms.");
    for (const [i, name] of atoms.entries()) {
      const order = edges[i].reduce((s, [, bond]) => s + 1 + extra(bond), 0);
      if (order > (limits[name] ?? 8) || (aromatic(name) && edges[i].length < 2)) throw new Error(syntax);
    }
    return { atoms, edges };
  }

  function smallestRing(edges, root) {
    let best = Infinity;
    const neighbors = edges[root];
    for (let a = 0; a < neighbors.length - 1; a++) {
      const start = neighbors[a][0];
      const queue = [start], distance = new Int32Array(edges.length).fill(-1);
      distance[start] = 0;
      for (const i of queue) {
        for (const [j] of edges[i]) {
          if (j === root || distance[j] !== -1) continue;
          distance[j] = distance[i] + 1;
          queue.push(j);
        }
      }
      for (let b = a + 1; b < neighbors.length; b++) {
        const length = distance[neighbors[b][0]];
        if (length >= 0) best = Math.min(best, length + 2);
      }
    }
    return Number.isFinite(best) ? best : 0;
  }

  // The same 85 graph descriptors as describe() in scentsense/features.py.
  function describe(atoms, edges, degree, codes, matrix, summary) {
    const n = atoms.length, indices = Array.from(atoms.keys());
    const carbon = atoms.map(a => a === "C" || a === "c");
    const aliphatic = atoms.map(a => a === "C");
    const hetero = carbon.map(v => !v);
    const polar = atoms.map(a => ["O", "N", "n", "o", "nH"].includes(a));
    const ar = atoms.map(aromatic);
    const terminal = degree.map(d => d === 1), branch = degree.map(d => d > 2);
    const single = edges.map(list => list.every(([, b]) => b === "-"));
    const unsat = indices.map(i => !single[i] && !ar[i]);
    const attached = edges.map(list => list.some(([j]) => hetero[j]));
    const methyl = indices.map(i => aliphatic[i] && terminal[i] && single[i]);
    const rings = indices.map(i => smallestRing(edges, i));
    const cyclic = rings.map(size => size > 0);
    const count = predicate => indices.filter(predicate).length;
    const size = group => group.filter(Boolean).length;
    const environments = new Set(indices.map(i =>
      atoms[i] + "(" + edges[i].map(([j, bond]) => bond + atoms[j]).sort().join(",") + ")"));
    let total = 0, squares = 0, flexible = 0;
    for (const i of indices) {
      for (const [j, bond] of edges[i]) {
        if (i < j && degree[i] >= 2 && degree[j] >= 2 && bond === "-" &&
            (!cyclic[i] || !cyclic[j])) flexible++;
      }
      for (const d of matrix[i]) {
        total += d;
        squares += d * d;
      }
    }
    const mean = total / (n * n);
    const values = [
      n, size(carbon), size(hetero), size(aliphatic), size(ar), size(unsat), size(polar),
      summary[2], summary[4], summary[3],
      count(i => hetero[i] && terminal[i] && single[i]),
      count(i => hetero[i] && terminal[i] && !single[i]), count(i => hetero[i] && !terminal[i]),
      count(i => attached[i] && carbon[i]), count(i => aliphatic[i] && single[i]),
      size(methyl), size(terminal), size(branch), count(i => degree[i] === 4),
      size(cyclic), flexible, summary[15], summary[16],
      count(i => aliphatic[i] && unsat[i] && !attached[i]),
      count(i => aliphatic[i] && unsat[i] && attached[i]),
      count(i => aliphatic[i] && cyclic[i]), count(i => hetero[i] && cyclic[i]),
      count(i => hetero[i] && !polar[i]),
      ...[3, 4, 5, 6].map(k => count(i => rings[i] === k)), count(i => rings[i] > 6),
      count(i => terminal[i] && carbon[i]), count(i => branch[i] && carbon[i]),
      count(i => single[i] && carbon[i] && degree[i] === 2),
      new Set(codes).size, environments.size, environments.size / n, flexible / n, summary[20],
      mean, Math.min(...matrix.map(row => Math.max(...row))),
      Math.sqrt(Math.max(0, squares / (n * n) - mean ** 2)), total / 2,
    ];
    for (const group of [hetero, terminal, methyl, branch, polar, ar, cyclic, unsat]) {
      if (!group.some(Boolean)) {
        values.push(0, 0, 0, 0, 0);
        continue;
      }
      const nearest = new Int32Array(n).fill(n);
      let max = 0, within = 0, sum = 0;
      for (const i of indices) if (group[i]) {
        for (const j of indices) {
          const d = matrix[i][j];
          max = Math.max(max, d);
          sum += d;
          if (group[j]) within = Math.max(within, d);
          nearest[j] = Math.min(nearest[j], d);
        }
      }
      values.push(max, sum / (n * size(group)), within,
        nearest.reduce((sum, d) => sum + d, 0) / n, Math.max(...nearest));
    }
    return values;
  }

  function fingerprint(input) {
    const { atoms, edges } = parse(input);
    const n = atoms.length;
    const degree = edges.map(a => a.length);
    const core = degree.slice(), leaves = [];
    for (let i = 0; i < n; i++) if (core[i] === 1) leaves.push(i);
    for (const i of leaves) {
      for (const [j] of edges[i]) if (core[j] >= 2 && --core[j] === 1) leaves.push(j);
    }
    const codes = atoms.map((name, i) => {
      const additional = edges[i].reduce((s, [, bond]) => s + extra(bond), 0);
      return name + degree[i] + additional;
    });
    const kinds = codes.map((code, i) => code + (core[i] >= 2 ? "r" : ""));
    const matrix = [], basic = new Map(), pairCounts = new Map();
    const circular = new Map(), paths = new Map(), pairs = new Map();
    function add(map, key) { map.set(key, (map.get(key) || 0) + 1); }
    let tokens = kinds;
    tokens.forEach(t => add(circular, t));
    for (let radius = 1; radius <= 2; radius++) {
      tokens = edges.map((neighbors, i) =>
        tokens[i] + "(" + neighbors.map(([j, bond]) => bond + tokens[j]).sort().join(",") + ")");
      tokens.forEach(t => add(circular, t));
    }

    let diameter = 0;
    for (let root = 0; root < n; root++) {
      const queue = [root];
      const distance = new Int32Array(n).fill(-1);
      distance[root] = 0;
      matrix.push(distance);
      for (const i of queue) {
        for (const [j] of edges[i]) {
          if (distance[j] !== -1) continue;
          distance[j] = distance[i] + 1;
          queue.push(j);
          if (j > root) {
            const prefix = distance[j] + "/";
            const key = prefix + [kinds[root], kinds[j]].sort().join(":");
            pairs.set(key, 1);
            add(pairCounts, key);
            add(basic, prefix + [atoms[root], atoms[j]].sort().join(":"));
            diameter = Math.max(diameter, distance[j]);
          }
        }
      }

      const seen = [root];
      function walk(i, forward, reverse) {
        if (seen.length === 7) return;
        for (const [j, bond] of edges[i]) {
          if (seen.includes(j)) continue;
          const a = forward + bond + atoms[j], b = atoms[j] + bond + reverse;
          if (j > root) add(paths, a < b ? a : b);
          seen.push(j);
          walk(j, a, b);
          seen.pop();
        }
      }
      walk(root, atoms[root], atoms[root]);
    }
    const thresholds = new Map();
    for (const [path, count] of paths) {
      for (let i = 0; i < count; i++) thresholds.set(path + "|" + i, 1);
    }
    const count = name => atoms.filter(t => t === name).length;
    const degreeCount = d => degree.filter(value => value === d).length;
    const bondCount = b => edges.reduce((s, e) => s + e.filter(([, t]) => t === b).length, 0) / 2;
    const hetero = n - count("C") - count("c"), ar = atoms.filter(aromatic).length;
    const summary = [
      n, hetero, count("O"), count("S") + count("s"), count("N") + count("n"),
      count("C"), count("c"), ar, degreeCount(1), degreeCount(2), degreeCount(3), degreeCount(4),
      bondCount("="), bondCount("#"), core.filter(v => v >= 2).length,
      degree.reduce((s, v) => s + v, 0) / 2 - n + 1, diameter, count("C") / n,
      ar / n, hetero / n, 0,
    ];
    const descriptors = describe(atoms, edges, degree, codes, matrix, summary);
    return { maps: [circular, thresholds, pairs], summary, descriptors,
      counts: { circular, paths, pairs: pairCounts, basic } };
  }

  globalThis.scentFingerprint = fingerprint;
})();
