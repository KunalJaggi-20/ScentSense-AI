"""Small, deterministic fingerprints for the non-stereo SMILES in OpenPOM.

This is a bounded subset of SMILES, not a general chemical validity checker.
Training accepts disconnected records for comparison with the original split.
Interactive use is restricted to one connected structure.
"""

from collections import Counter
from dataclasses import dataclass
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
    pairs: set
    summary: list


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
    kinds = []
    for i, name in enumerate(atoms):
        extra = sum({"=": 1, "#": 2}.get(b, 0) for _, b in edges[i])
        kinds.append(f"{name}{degree[i]}{extra}" + ("r" if core[i] >= 2 else ""))
    circular = Counter(kinds)
    tokens = kinds
    for _ in range(2):
        tokens = [
            tokens[i] + "(" + ",".join(sorted(b + tokens[j] for j, b in neighbors)) + ")"
            for i, neighbors in enumerate(edges)
        ]
        circular.update(tokens)

    paths, pairs = Counter(), set()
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
                pairs.add(str(distance) + "/" + ":".join(sorted((kinds[root], kinds[i]))))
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
    return Fingerprint(circular, paths, pairs, summary)
