"""
Ideal hydrogen positions at crosslink junctions.

pdb2gmx builds hydrogens from ``aminoacids.hdb``, whose reference atoms must
belong to the same residue (or to the backbone neighbours ``-C``/``+N``). A
hydrogen on a heavy atom that a crosslink bonds to another residue (LY2 CB and
LY3 CG of pyridinoline, LGX CE of glucosepane, LZD CE of MOLD, LPS CE of
pentosidine, L4Y CE / L5Y NZ of HLKNL, ...) is therefore placed as if the
partner did not exist: it often sits on, or within 1 A of, the partner atom.

``reposition_junction_hydrogens`` moves those hydrogens to the ideal positions
defined by ALL bonded heavy neighbours of the junction atom, the crosslink
partner included:

* tetrahedral centre (sp3; 4 bonds, or 3 bonds and a lone pair, e.g. N3):
  1 H on 3 heavy neighbours, 2 H on 2 (the CH2 at every junction), 1 H on 2
  (amine with lone pair), 3 or 2 H on 1 (azimuth kept from the current H);
* trigonal centre (sp2 AMBER type): 1 H on 2 heavy neighbours, 2 H on 1
  (in the plane of the neighbour's own substituent);
* linear centre: 1 H on 1 heavy neighbour.

Hydrogen-to-name assignment minimises the total displacement (H names on a
CH2 are not prochirality labels in these topologies). Only coordinates change:
atoms, order, names and every topology term are untouched.

For periodic cells (a crosslink bonds a molecule to its own image) pass a
minimum-image function (``minimum_image(box)``) so that the partner is taken
in its nearest image; otherwise a junction longer than ``max_junction_A`` is
skipped with a warning instead of being used with a wrong partner position.

The standard Amber pipeline (``topology.amber.build_amber99``) calls it on every
merged group after the crosslink topology is completed; custom builders can
call ``reposition_junction_hydrogens_in_gro`` (ITP + GRO) or the array-level
``reposition_junction_hydrogens`` directly.
"""

# Copyright (c) 2024, ColBuilder Development Team
# Distributed under the terms of the Apache License 2.0

import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from colbuilder.core.utils.logger import setup_logger

LOG = setup_logger(__name__)

#: X-H bond lengths (A) by element of the heavy atom (AMBER ff99 equilibrium values).
BOND_LENGTH_A = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.336}
TETRAHEDRAL_DEG = 109.4712206
#: AMBER atom types of trigonal (sp2) centres. Everything else is tetrahedral.
SP2_TYPES = frozenset({"C", "CA", "CB", "CC", "CK", "CM", "CN", "CQ", "CR", "CV", "CW",
                       "C*", "N", "NA", "NB", "NC", "N2", "N*", "O", "O2"})
#: A junction whose partner sits farther than this (A) is not used: the partner is
#: in another periodic image and no minimum-image function was given.
MAX_JUNCTION_A = 2.6
#: Default threshold (A) of the junction contact check.
CONTACT_CHECK_A = 1.6

Delta = Callable[[np.ndarray], np.ndarray]


def element(name: str) -> str:
    """Element of a PDB/GROMACS atom name (leading digits skipped, 1 letter)."""
    stripped = name.lstrip("0123456789")
    return stripped[:1].upper() if stripped else ""


def is_hydrogen(name: str) -> bool:
    return element(name) == "H"


def minimum_image(box: np.ndarray) -> Delta:
    """Minimum-image function for a triclinic box.

    ``box``: 3x3 array whose rows are the box vectors (GROMACS convention, same
    length unit as the coordinates). Returns f(d) mapping difference vectors
    (shape (3,) or (n, 3)) to their shortest periodic equivalents. Fractional
    rounding followed by a search over the 27 neighbouring images makes it exact
    for skewed cells.
    """
    box = np.asarray(box, dtype=float)
    inverse = np.linalg.inv(box)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float) @ box

    def delta(d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        single = d.ndim == 1
        d = np.atleast_2d(d)
        d = d - np.rint(d @ inverse) @ box
        candidates = d[:, None, :] + shifts[None, :, :]
        best = np.argmin(np.einsum("ijk,ijk->ij", candidates, candidates), axis=1)
        out = candidates[np.arange(len(d)), best]
        return out[0] if single else out

    return delta


def gro_box_matrix(box_line: str) -> np.ndarray:
    """3x3 box (rows = vectors, nm) from the last line of a GRO file."""
    v = [float(x) for x in box_line.split()]
    if len(v) == 3:
        return np.diag(v)
    if len(v) != 9:
        raise ValueError(f"Unexpected GRO box line: {box_line!r}")
    # v1(x) v2(y) v3(z) v1(y) v1(z) v2(x) v2(z) v3(x) v3(y)
    return np.array([[v[0], v[3], v[4]], [v[5], v[1], v[6]], [v[7], v[8], v[2]]])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0.0


def _any_perpendicular(axis: np.ndarray) -> np.ndarray:
    trial = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _unit(np.cross(axis, trial))


def ideal_hydrogen_positions(
    centre: np.ndarray,
    heavy: Sequence[np.ndarray],
    n_hydrogens: int,
    trigonal: bool,
    bond_length: float,
    current: Optional[Sequence[np.ndarray]] = None,
    plane_reference: Optional[np.ndarray] = None,
) -> Optional[List[np.ndarray]]:
    """Ideal positions of ``n_hydrogens`` H on ``centre``.

    ``heavy``: positions of all bonded heavy neighbours (partner included), in the
    centre's own image. ``current``: present H positions (they set the azimuth
    when only one heavy neighbour defines the frame, and break the tie of an
    amine with a lone pair). ``plane_reference``: a second-shell atom that fixes
    the plane of a trigonal centre with one heavy neighbour. Returns None if the
    combination is not handled (the hydrogens are then left where they are).
    """
    units = [_unit(np.asarray(p, dtype=float) - centre) for p in heavy]
    if any(not u.any() for u in units):
        return None
    k, h = len(units), n_hydrogens
    current = [np.asarray(p, dtype=float) for p in (current or [])]
    if h == 0:
        return []
    if trigonal:
        if k == 2 and h == 1:
            direction = _unit(-(units[0] + units[1]))
            return [centre + bond_length * direction] if direction.any() else None
        if k == 1 and h == 2:
            axis = units[0]
            if plane_reference is not None:
                inplane = _unit(np.asarray(plane_reference, dtype=float) - centre)
                inplane = _unit(inplane - np.dot(inplane, axis) * axis)
            else:
                inplane = _any_perpendicular(axis)
            if not inplane.any():
                inplane = _any_perpendicular(axis)
            angle = math.radians(120.0)
            return [centre + bond_length * (math.cos(angle) * axis + s * math.sin(angle) * inplane)
                    for s in (1.0, -1.0)]
        if k == 1 and h == 1:  # linear
            return [centre - bond_length * units[0]]
        return None
    # tetrahedral
    if k == 3 and h == 1:
        direction = _unit(-(units[0] + units[1] + units[2]))
        if not direction.any():
            direction = _unit(np.cross(units[1] - units[0], units[2] - units[0]))
        return [centre + bond_length * direction]
    if k == 2 and h in (1, 2):
        bisector = _unit(-(units[0] + units[1]))
        normal = _unit(np.cross(units[0], units[1]))
        if not bisector.any() or not normal.any():
            return None
        half = math.radians(TETRAHEDRAL_DEG) / 2.0
        pair = [centre + bond_length * (math.cos(half) * bisector + s * math.sin(half) * normal)
                for s in (1.0, -1.0)]
        if h == 2:
            return pair
        if current:  # one H and a lone pair: keep the side the H is on
            return [min(pair, key=lambda p: np.linalg.norm(p - current[0]))]
        return [pair[0]]
    if k == 1 and h in (2, 3):
        axis = units[0]
        if current:
            ref = _unit(current[0] - centre)
            ref = _unit(ref - np.dot(ref, axis) * axis)
        else:
            ref = np.zeros(3)
        if not ref.any():
            ref = _any_perpendicular(axis)
        other = np.cross(axis, ref)
        polar = math.radians(TETRAHEDRAL_DEG)
        out = []
        for i in range(3):
            phi = math.radians(120.0 * i)
            radial = math.cos(phi) * ref + math.sin(phi) * other
            out.append(centre + bond_length * (math.cos(polar) * axis + math.sin(polar) * radial))
        return out[:h]
    if k == 1 and h == 1:
        return [centre - bond_length * units[0]]
    return None


def _assign(current: List[np.ndarray], targets: List[np.ndarray]) -> List[int]:
    """Permutation of targets that minimises the total displacement."""
    best, best_cost = None, float("inf")
    for perm in itertools.permutations(range(len(targets))):
        cost = sum(float(np.linalg.norm(current[i] - targets[j])) for i, j in enumerate(perm))
        if cost < best_cost - 1e-12:
            best, best_cost = list(perm), cost
    return best


def reposition_junction_hydrogens(
    xyz: np.ndarray,
    names: Sequence[str],
    bonds: Iterable[Tuple[int, int]],
    junction_bonds: Iterable[Tuple[int, int]],
    types: Optional[Sequence[str]] = None,
    delta: Optional[Delta] = None,
    length_unit: float = 1.0,
    labels: Optional[Sequence[str]] = None,
    max_junction_A: float = MAX_JUNCTION_A,
) -> Tuple[np.ndarray, List[Dict]]:
    """Place the hydrogens of every crosslink-junction heavy atom ideally.

    Args:
        xyz: (n, 3) coordinates; ``length_unit`` is the size of 1 A in their unit
            (1.0 for A, 0.1 for nm).
        names: atom names (element from the name).
        bonds: the full covalent graph (0-based index pairs), crosslink bonds included.
        junction_bonds: the crosslink bonds (0-based pairs); both ends are
            junction atoms.
        types: AMBER atom types (sp2 centres are trigonal). Without types a centre
            with 4 bonds is tetrahedral, with 3 bonds trigonal for C and
            tetrahedral (lone pair) for N.
        delta: minimum-image function for periodic systems (``minimum_image``);
            every neighbour vector of a junction atom goes through it.
        labels: optional atom labels for the report.
        max_junction_A: junctions longer than this (after ``delta``) are skipped.

    Returns:
        (new coordinates, report). The report has one entry per junction atom
        with hydrogens: the moved H, before/after distances to the partner and
        H-X-partner angles, or the reason it was skipped. The coordinates of
        every other atom are returned unchanged; each H is written in the image
        of its own heavy atom.
    """
    xyz = np.asarray(xyz, dtype=float)
    out = xyz.copy()
    labels = list(labels) if labels is not None else [f"{i}:{n}" for i, n in enumerate(names)]
    adjacency: Dict[int, set] = defaultdict(set)
    for a, b in bonds:
        adjacency[a].add(b)
        adjacency[b].add(a)
    partners: Dict[int, set] = defaultdict(set)
    for a, b in junction_bonds:
        partners[a].add(b)
        partners[b].add(a)
        adjacency[a].add(b)
        adjacency[b].add(a)

    def vector(i: int, j: int) -> np.ndarray:
        d = xyz[j] - xyz[i]
        return delta(d) if delta is not None else d

    report = []
    for centre in sorted(partners):
        hydrogens = sorted(j for j in adjacency[centre] if is_hydrogen(names[j]))
        if not hydrogens:
            continue
        heavy = sorted(j for j in adjacency[centre] if not is_hydrogen(names[j]))
        entry = {"atom": labels[centre], "index": centre,
                 "partners": [labels[p] for p in sorted(partners[centre])],
                 "hydrogens": [labels[j] for j in hydrogens]}
        far = [labels[p] for p in partners[centre]
               if np.linalg.norm(vector(centre, p)) > max_junction_A * length_unit]
        if far:
            entry["skipped"] = (f"partner farther than {max_junction_A} A (periodic image "
                                "without a minimum-image function?)")
            LOG.warning(f"    Junction hydrogens of {labels[centre]} not moved: "
                        f"{entry['skipped']} ({far})")
            report.append(entry)
            continue
        x = xyz[centre]
        heavy_xyz = [x + vector(centre, j) for j in heavy]
        current = [x + vector(centre, j) for j in hydrogens]
        total = len(heavy) + len(hydrogens)
        el = element(names[centre])
        if types is not None:
            trigonal = types[centre] in SP2_TYPES
        else:
            trigonal = total == 3 and el != "N" or total == 2
        if total == 2:
            trigonal = True
        plane_reference = None
        if trigonal and len(heavy) == 1:
            second = sorted(j for j in adjacency[heavy[0]]
                            if j != centre and not is_hydrogen(names[j]))
            if second:
                plane_reference = heavy_xyz[0] + vector(heavy[0], second[0])
        bond_length = BOND_LENGTH_A.get(el, 1.0) * length_unit
        targets = ideal_hydrogen_positions(x, heavy_xyz, len(hydrogens), trigonal,
                                           bond_length, current, plane_reference)
        if targets is None or len(targets) != len(hydrogens):
            entry["skipped"] = (f"no ideal construction for {len(heavy)} heavy + "
                                f"{len(hydrogens)} H ({'trigonal' if trigonal else 'tetrahedral'})")
            LOG.warning(f"    Junction hydrogens of {labels[centre]} not moved: {entry['skipped']}")
            report.append(entry)
            continue
        order = _assign(current, targets)
        partner_xyz = [x + vector(centre, p) for p in sorted(partners[centre])]
        entry["geometry"] = "trigonal" if trigonal else "tetrahedral"
        entry["moved"] = []
        for i, h in enumerate(hydrogens):
            new = targets[order[i]]
            moved = {
                "H": labels[h],
                "index": h,
                "displacement_A": round(float(np.linalg.norm(new - current[i])) / length_unit, 3),
                "d_partner_before_A": round(min(float(np.linalg.norm(current[i] - p))
                                                for p in partner_xyz) / length_unit, 3),
                "d_partner_after_A": round(min(float(np.linalg.norm(new - p))
                                               for p in partner_xyz) / length_unit, 3),
                "angle_H_X_partner_before_deg": round(min(_angle(current[i], x, p)
                                                          for p in partner_xyz), 1),
                "angle_H_X_partner_after_deg": round(min(_angle(new, x, p)
                                                         for p in partner_xyz), 1),
            }
            entry["moved"].append(moved)
            out[h] = new  # same image as the heavy atom it is bonded to
        report.append(entry)
    return out, report


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    cosine = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def junction_hydrogen_contacts(
    xyz: np.ndarray,
    names: Sequence[str],
    residue_of: Sequence[int],
    bonds: Iterable[Tuple[int, int]],
    junction_bonds: Iterable[Tuple[int, int]],
    delta: Optional[Delta] = None,
    length_unit: float = 1.0,
    cutoff_A: float = CONTACT_CHECK_A,
    labels: Optional[Sequence[str]] = None,
) -> List[Dict]:
    """Hydrogens of the junction residues closer than ``cutoff_A`` to any heavy
    atom other than the one they are bonded to.

    Every hydrogen of every residue that contains a junction atom is checked
    against all heavy atoms (minimum image if ``delta`` is given). 1-3 heavy
    atoms are NOT excluded: at ideal geometry they sit 2.0-2.2 A from the H, and
    the crosslink partner (1-3 through the junction bond) is exactly the atom a
    misplaced junction hydrogen lands on.
    """
    xyz = np.asarray(xyz, dtype=float)
    labels = list(labels) if labels is not None else [f"{i}:{n}" for i, n in enumerate(names)]
    adjacency: Dict[int, set] = defaultdict(set)
    junction_bonds = list(junction_bonds)
    for a, b in list(bonds) + junction_bonds:
        adjacency[a].add(b)
        adjacency[b].add(a)
    residues = {residue_of[i] for pair in junction_bonds for i in pair}
    heavy = np.array([i for i, n in enumerate(names) if not is_hydrogen(n)])
    hits = []
    for h in (i for i, n in enumerate(names) if is_hydrogen(n) and residue_of[i] in residues):
        excluded = set(adjacency[h])
        d = xyz[heavy] - xyz[h]
        if delta is not None:
            d = delta(d)
        r = np.linalg.norm(d, axis=1) / length_unit
        for k in np.flatnonzero(r < cutoff_A):
            j = int(heavy[k])
            if j not in excluded:
                hits.append({"H": labels[h], "heavy": labels[j], "d_A": round(float(r[k]), 3)})
    return sorted(hits, key=lambda x: x["d_A"])


# ----------------------------------------------------------------------------- files

def read_itp(itp_file: Union[str, Path]) -> Tuple[List[Dict], List[Tuple[int, int]]]:
    """Atoms (index, type, residue number/name, name, residue ordinal) and bonds
    (1-based pairs) of the single moleculetype in an ITP file."""
    from colbuilder.core.topology.crosslink_validation import sections

    atoms, bonds, residue = [], [], -1
    previous, seen = None, set()
    for section, fields, _ in sections(itp_file):
        if section == "atoms":
            key = (fields[2], fields[3])
            if key != previous or fields[4] in seen:
                residue += 1
                previous, seen = key, set()
            seen.add(fields[4])
            atoms.append({"index": int(fields[0]), "type": fields[1], "resnr": int(fields[2]),
                          "resname": fields[3], "name": fields[4], "residue": residue})
        elif section == "bonds" and len(fields) >= 2:
            bonds.append((int(fields[0]), int(fields[1])))
    if [a["index"] for a in atoms] != list(range(1, len(atoms) + 1)):
        raise ValueError(f"{itp_file}: [ atoms ] is not numbered 1..n")
    return atoms, bonds


def junction_bonds_from_itp(atoms: List[Dict], bonds: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Crosslink bonds of an ITP (1-based): bonds between different residues that
    are not a backbone C-N peptide bond (ColBuilder's validators use the same rule)."""
    out = []
    for a, b in bonds:
        x, y = atoms[a - 1], atoms[b - 1]
        if x["residue"] == y["residue"]:
            continue
        if {x["name"], y["name"]} == {"C", "N"} and abs(x["residue"] - y["residue"]) == 1:
            continue
        out.append((min(a, b), max(a, b)))
    return sorted(set(out))


def read_gro(gro_file: Union[str, Path]) -> Tuple[List[str], np.ndarray, str]:
    lines = Path(gro_file).read_text().splitlines()
    n = int(lines[1])
    atom_lines = lines[2:2 + n]
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in atom_lines])
    return lines, xyz, lines[2 + n]


def reposition_junction_hydrogens_in_gro(
    itp_file: Union[str, Path],
    gro_file: Union[str, Path],
    junction_bonds: Optional[Iterable[Tuple[int, int]]] = None,
    periodic: bool = False,
    output_file: Optional[Union[str, Path]] = None,
    report_file: Optional[Union[str, Path]] = None,
) -> Dict:
    """ITP + GRO wrapper of ``reposition_junction_hydrogens`` (GRO in nm).

    Args:
        itp_file: moleculetype whose [ atoms ] order matches the GRO (pdb2gmx output).
        gro_file: coordinates; rewritten in place unless ``output_file`` is given.
        junction_bonds: 1-based crosslink bonds; detected from the ITP if omitted
            (``junction_bonds_from_itp``).
        periodic: use the GRO box for minimum images (crosslinks to periodic images).
        report_file: optional JSON report.

    Returns:
        Summary with the per-atom report and the junction H contacts below
        ``CONTACT_CHECK_A`` before and after.
    """
    import json

    atoms, bonds = read_itp(itp_file)
    lines, xyz, box_line = read_gro(gro_file)
    if len(atoms) != len(xyz):
        raise ValueError(f"{gro_file}: {len(xyz)} atoms, {itp_file}: {len(atoms)}")
    gro_names = [l[10:15].strip() for l in lines[2:2 + len(xyz)]]
    if gro_names != [a["name"] for a in atoms]:
        raise ValueError(f"Atom names of {gro_file} and {itp_file} differ")
    if junction_bonds is None:
        junction_bonds = junction_bonds_from_itp(atoms, bonds)
    pairs0 = [(a - 1, b - 1) for a, b in junction_bonds]
    bonds0 = [(a - 1, b - 1) for a, b in bonds]
    names = [a["name"] for a in atoms]
    types = [a["type"] for a in atoms]
    residue_of = [a["residue"] for a in atoms]
    labels = [f"{a['resname']}{a['resnr']}:{a['name']}#{a['index']}" for a in atoms]
    delta = minimum_image(gro_box_matrix(box_line)) if periodic else None
    before = junction_hydrogen_contacts(xyz, names, residue_of, bonds0, pairs0, delta, 0.1,
                                        labels=labels)
    new, report = reposition_junction_hydrogens(xyz, names, bonds0, pairs0, types, delta, 0.1,
                                                labels=labels)
    after = junction_hydrogen_contacts(new, names, residue_of, bonds0, pairs0, delta, 0.1,
                                       labels=labels)
    changed = np.flatnonzero(np.abs(new - xyz).max(axis=1) > 0)
    for i in changed:
        line = lines[2 + i]
        lines[2 + i] = f"{line[:20]}{new[i, 0]:8.3f}{new[i, 1]:8.3f}{new[i, 2]:8.3f}{line[44:]}"
    target = Path(output_file) if output_file else Path(gro_file)
    target.write_text("\n".join(lines) + "\n")
    summary = {
        "itp": str(itp_file), "gro": str(gro_file), "output": str(target),
        "periodic": periodic, "n_junction_bonds": len(pairs0),
        "n_hydrogens_moved": int(len(changed)),
        "contact_cutoff_A": CONTACT_CHECK_A,
        "contacts_before": before, "contacts_after": after,
        "junction_atoms": report,
    }
    if report_file:
        Path(report_file).write_text(json.dumps(summary, indent=1) + "\n")
    skipped = [e for e in report if "skipped" in e]
    LOG.info(f"    Junction hydrogens: {len(changed)} moved at {len(report) - len(skipped)} "
             f"junction atoms ({len(skipped)} skipped); H contacts < {CONTACT_CHECK_A} A at "
             f"junction residues: {len(before)} -> {len(after)}")
    return summary
