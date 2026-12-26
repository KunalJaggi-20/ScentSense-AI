"""Small, deterministic fingerprints for the non-stereo SMILES in OpenPOM.

This is a bounded subset of SMILES, not a general chemical validity checker.
Training accepts disconnected records for comparison with the original split.
Interactive use is restricted to one connected structure.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
import re

TOKEN = re.compile(
    r"Cl|Br|[BCNOPSFIbcnops]|\[\d{0,3}(?:[A-Z][a-z]?|[bcnops])@{0,2}"
    r"(?:H\d*)?(?:[+-]+\d*)?(?::\d+)?\]|%\d\d|\d|[()=#:/\\.-]"
)
ELEMENTS = set("B C N O P S F Cl Br I b c n o p s H Na K Mg Ca Si Al Fe V Co Zn Cr Ti Cu He Bi".split())
LIMITS = {"C": 4, "O": 2, "N": 3, "F": 1, "Cl": 1, "Br": 1, "I": 1}
SYNTAX = "Check the atoms, bonds and parentheses in your SMILES string."


@dataclass
class Fingerprint:
    circular: Counter
    paths: Counter
    pairs: Counter
    summary: list
    basic: Counter
    descriptors: list


def atom_name(token):
    if not token.startswith("["):
        return token
    name = re.sub(r"^\d+|@|:\d+$", "", token[1:-1])
    element = re.match(r"[A-Z][a-z]?|[bcnops]", name)[0]
    if element not in ELEMENTS:
        raise ValueError("This element is outside the model's supported SMILES subset.")
    # Keep aromatic [nH] and ion distinctions, ignore stereochemical spelling.
    if element in {"C", "O", "N", "c"} and not re.search(r"[+-]", name):
        return element
    return name


def parse(smiles, *, dataset=False):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Enter a SMILES string or select an example.")
    smiles = smiles.strip()
    if len(smiles) > 512:
        raise ValueError("Try a shorter SMILES string (up to 512 characters).")
    if "." in smiles and not dataset:
        raise ValueError("Enter a single structure without dot-separated fragments.")
    atoms, edges, branches, rings = [], [], [], {}
    current, pending, branch, pos = None, "", False, 0

    def connect(a, b, bond):
        if a == b or any(other == b for other, _ in edges[a]):
            raise ValueError(SYNTAX)
        aromatic = atoms[a][0].islower() and atoms[b][0].islower()
        bond = bond or (":" if aromatic else "-")
        edges[a].append((b, bond))
        edges[b].append((a, bond))

    while pos < len(smiles):
        match = TOKEN.match(smiles, pos)
        if match is None:
            raise ValueError(SYNTAX)
        token = match[0]
        pos = match.end()
        if token == "(":
            if current is None or pending or branch:
                raise ValueError(SYNTAX)
            branches.append(current)
            branch = True
        elif token == ")":
            if not branches or branch or pending:
                raise ValueError(SYNTAX)
            current = branches.pop()
        elif token == ".":
            if current is None or branch or pending or branches or rings:
                raise ValueError(SYNTAX)
            current = None
        elif token in "-=#:/\\":
            if current is None or pending:
                raise ValueError(SYNTAX)
            pending = "-" if token in "/\\" else token
        elif token[0].isdigit() or token[0] == "%":
            if current is None or branch:
                raise ValueError(SYNTAX)
            if token in rings:
                start, bond = rings.pop(token)
                if pending and bond and pending != bond:
                    raise ValueError(SYNTAX)
                connect(start, current, pending or bond)
            else:
                rings[token] = current, pending
            pending = ""
        else:
            new = len(atoms)
            atoms.append(atom_name(token))
            edges.append([])
            if current is not None:
                connect(current, new, pending)
            current, branch, pending = new, False, ""

    if branches or pending or current is None:
        raise ValueError(SYNTAX)
    if rings:
        raise ValueError("Each ring number needs a matching number to close the ring.")
    if not dataset and len(atoms) < 2:
        raise ValueError("The predictor needs at least two connected atoms.")
    for atom, neighbors in zip(atoms, edges):
        order = sum({"#": 3, "=": 2}.get(b, 1) for _, b in neighbors)
        if order > LIMITS.get(atom, 8) or (atom[0].islower() and len(neighbors) < 2):
            raise ValueError(SYNTAX)
    return atoms, edges


def fingerprint(smiles, *, dataset=False):
    atoms, edges = parse(smiles, dataset=dataset)
    n = len(atoms)
    # Peel off terminal chains. The remaining 2-core includes rings and bridges
    # between rings, so it is a useful feature even without ring perception.
    degree = [len(neighbors) for neighbors in edges]
    core = degree.copy()
    leaves = [i for i, d in enumerate(core) if d == 1]
    for i in leaves:
        for j, _ in edges[i]:
            if core[j] >= 2:
                core[j] -= 1
                if core[j] == 1:
                    leaves.append(j)

    # Each atom starts with its type, degree, extra bond order and core flag.
    codes = []
    for i, name in enumerate(atoms):
        extra = sum({"=": 1, "#": 2}.get(b, 0) for _, b in edges[i])
        codes.append(f"{name}{degree[i]}{extra}")
    kinds = [code + ("r" if core[i] >= 2 else "") for i, code in enumerate(codes)]
    circular = Counter(kinds)
    tokens = kinds
    for _ in range(2):
        tokens = [
            tokens[i] + "(" + ",".join(sorted(b + tokens[j] for j, b in neighbors)) + ")"
            for i, neighbors in enumerate(edges)
        ]
        circular.update(tokens)

    paths, pairs, basic = Counter(), Counter(), Counter()
    matrix = [[0] * n for _ in atoms]
    diameter = 0
    for root in range(n):
        # Shortest distances between atom types, independent of traversal order.
        queue, distances = [root], {root: 0}
        for i in queue:
            for j, _ in edges[i]:
                if j not in distances:
                    distances[j] = distances[i] + 1
                    queue.append(j)
        for i, distance in distances.items():
            if i > root:
                matrix[root][i] = matrix[i][root] = distance
                prefix = str(distance) + "/"
                pairs[prefix + ":".join(sorted((kinds[root], kinds[i])))] += 1
                basic[prefix + ":".join(sorted((atoms[root], atoms[i])))] += 1
                diameter = max(diameter, distance)

        # Count each simple path of 1–6 bonds once, using its canonical direction.
        def walk(i, seen, forward, reverse):
            if len(seen) == 7:
                return
            for j, bond in edges[i]:
                if j in seen:
                    continue
                a, b = forward + bond + atoms[j], atoms[j] + bond + reverse
                if j > root:
                    paths[min(a, b)] += 1
                walk(j, seen + (j,), a, b)

        walk(root, (root,), atoms[root], atoms[root])

    counts, degrees = Counter(atoms), Counter(degree)
    bonds = Counter(b for neighbors in edges for _, b in neighbors)
    hetero = n - counts["C"] - counts["c"]
    aromatic = sum(t[0].islower() for t in atoms)
    fragments = smiles.count(".")
    summary = [
        n, hetero, counts["O"], counts["S"] + counts["s"], counts["N"] + counts["n"],
        counts["C"], counts["c"], aromatic, degrees[1], degrees[2], degrees[3], degrees[4],
        bonds["="] / 2, bonds["#"] / 2, sum(d >= 2 for d in core),
        sum(degree) / 2 - n + 1 + fragments, diameter, counts["C"] / n,
        aromatic / n, hetero / n, fragments,
    ]
    descriptors = describe(atoms, edges, degree, codes, matrix, summary)
    return Fingerprint(circular, paths, pairs, summary, basic, descriptors)


def smallest_ring(edges, root):
    """Shortest path between two neighbors with the center removed, plus two."""
    lengths = []
    for (start, _), (end, _) in combinations(edges[root], 2):
        seen = {root: -1, start: 0}
        queue = [start]
        for i in queue:
            if i == end:
                lengths.append(seen[i] + 2)
                break
            for j, _ in edges[i]:
                if j not in seen:
                    seen[j] = seen[i] + 1
                    queue.append(j)
    return min(lengths, default=0)


def describe(atoms, edges, degree, codes, matrix, summary):
    """85 count and distance features for the trees and neural networks.

    These are graph measurements, including approximations such as flexible
    single bonds. Distances between disconnected components are stored as zero.
    Keep the order in sync with describe() in dist/structure.js.
    """
    n = len(atoms)
    indices = set(range(n))
    carbon = {i for i in indices if atoms[i] in {"C", "c"}}
    aliphatic = {i for i in indices if atoms[i] == "C"}
    hetero = indices - carbon
    polar = {i for i in indices if atoms[i] in {"O", "N", "n", "o", "nH"}}
    aromatic = {i for i in indices if atoms[i][0].islower()}
    terminal = {i for i in indices if degree[i] == 1}
    branch = {i for i in indices if degree[i] > 2}
    single = {i for i in indices if all(b == "-" for _, b in edges[i])}
    unsat = indices - single - aromatic
    attached = {i for i in indices if any(j in hetero for j, _ in edges[i])}
    methyl = aliphatic & terminal & single
    rings = [smallest_ring(edges, i) for i in range(n)]
    cyclic = {i for i in indices if rings[i]}
    flexible = sum(i < j and degree[i] >= 2 and degree[j] >= 2 and b == "-"
                   and (not rings[i] or not rings[j])
                   for i, neighbors in enumerate(edges) for j, b in neighbors)
    environments = {(atoms[i], tuple(sorted(b + atoms[j] for j, b in edges[i])))
                    for i in indices}
    total = sum(map(sum, matrix))
    mean = total / (n * n)
    variance = sum(x*x for row in matrix for x in row) / (n * n) - mean**2
    values = [
        n, len(carbon), len(hetero), len(aliphatic), len(aromatic), len(unsat), len(polar),
        summary[2], summary[4], summary[3], len(hetero & terminal & single),
        len((hetero & terminal) - single), len(hetero - terminal), len(attached & carbon),
        len(aliphatic & single), len(methyl), len(terminal), len(branch), degree.count(4),
        len(cyclic), flexible, summary[15], summary[16], len((aliphatic & unsat) - attached),
        len(aliphatic & unsat & attached), len(aliphatic & cyclic), len(hetero & cyclic),
        len(hetero - polar),
        *(rings.count(size) for size in (3, 4, 5, 6)), sum(size > 6 for size in rings),
        len(terminal & carbon), len(branch & carbon),
        sum(degree[i] == 2 for i in single & carbon), len(set(codes)), len(environments),
        len(environments)/n, flexible/n, summary[20], mean, min(map(max, matrix)),
        sqrt(max(0., variance)), total/2,
    ]
    for group in (hetero, terminal, methyl, branch, polar, aromatic, cyclic, unsat):
        if not group:
            values.extend([0] * 5)
            continue
        rows = [matrix[i] for i in group]
        nearest = list(map(min, zip(*rows)))
        values.extend([max(map(max, rows)), sum(map(sum, rows)) / (n * len(group)),
                       max(row[j] for row in rows for j in group),
                       sum(nearest) / n, max(nearest)])
    return values
