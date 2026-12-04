"""
Post-build stereochemistry and geometry check of sequence-step models.

The crosslink optimizer works on two translated copies of one triple helix. This
module checks the written PDB independently of the optimizer, before anything
downstream uses it:

1. **CA chirality** of every residue with N, CA, C and CB (L only; no near-planar
   centres), including the crosslinked residues.
2. **Side-chain stereocentres**: Hyl C5 (CD carrying OD, e.g. LYX) must be the
   natural 5R; HYP C4 (4R), THR CB (3R) and ILE CB (3S) must be natural; the
   glucosepane ring of AGS (C15, C18, C19) must keep the configuration built by
   the RAGS patch.
3. **Peptide bonds**: C(i)-N(i+1) length within tolerance and no cis peptide
   unless residue i+1 is PRO or HYP.
4. **Crosslink junctions** (optional, needs the crosslink definitions and the
   pair of copies): forming distance, angles at both forming atoms and, for
   aromatic ring atoms (PYD C12/C13), the out-of-plane angle of the substituent
   and the ring planarity.
5. **Overlaps in the crystal lattice**: heavy atoms of the molecule against the
   molecule itself and all its 3HR2 lattice images (the environment of every
   molecule in a fibril or periodic cell): no non-bonded pair closer than
   1.0 A, and no bond through a ring near the crosslinks or the telopeptides.
   Across images only the crosslink junctions are bonded: the declared ones
   (crosslink definitions + copies) and catalog junction atoms within the
   forming-distance window; atoms up to 1-3 across a junction are skipped,
   every other pair (also between two crosslink residues) is checked.
6. **Bond angles at CA** of every residue: N-CA-C (tau), N-CA-CB and CB-CA-C
   (``CA_ANGLES``). A backrub (the optimizer's backbone move) changes all three
   at the flanking CA atoms. Each must lie inside a sane window
   (``tau_window_deg`` / ``ca_angle_window_deg``) and, when the structure before
   the optimizer is given as reference, be changed by at most
   ``tau_max_change_deg`` / ``ca_angle_max_change_deg`` from it. With
   ``allow_preexisting_tau`` (standard workflow, reference = MODELLER model),
   an angle already outside the window in the reference is only reported if
   the optimizer moved it by more than ``tau_preexisting_slack_deg``.

The thresholds are lenient: they target a raw, not yet minimized structure. A
failure raises SequenceGenerationError (SEQ_ERR_005) unless the diagnostic
override ``allow_stereo_qc_failure`` is set. Signed volumes use
V = (a-X).[(b-X)x(c-X)] normalized by the three bond lengths; for CA with
(a, b, c) = (N, C, CB), V > 0 is the L configuration.
"""

# Copyright (c) 2024, ColBuilder Development Team
# Distributed under the terms of the Apache License 2.0

import csv
import json
import math
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from colbuilder.core.utils.exceptions import SequenceGenerationError
from colbuilder.core.utils.logger import setup_logger
from colbuilder.core.utils.ring_geometry import (
    RTP, RingScreen, is_hydrogen, residue_templates, template_rings,
)

LOG = setup_logger(__name__)

#: 3HR2 cell and the copy translations used by chimera_scripts/generate_copies.py.
CELL_3HR2 = (39.970, 26.950, 677.900, 89.24, 94.59, 105.58)
COPY_TRANSLATIONS = {
    "D4": (-4, 0, -4),
    "D3": (-3, 0, -3),
    "D2": (-2, 0, -2),
    "D1": (-1, 0, -1),
    "D0": (0, 0, 0),
    "D5": (-5, 0, -4),
}

#: Lenient thresholds for a raw (pre-minimization) model.
TOLERANCES = {
    "min_ca_volume": 0.35,  # |normalized V| below this is a near-planar CA
    "min_sidechain_volume": 0.30,
    "peptide_cn_A": (1.20, 1.60),
    "cis_omega_deg": 30.0,  # |omega| below this is a cis peptide
    "forming_A": (1.20, 2.60),
    "junction_angle_deg": (80.0, 150.0),
    "substituent_out_of_plane_deg": 35.0,
    "ring_rms_A": 0.10,
    "min_contact_A": 1.0,  # non-bonded heavy atoms closer than this: overlap
    "report_contact_A": 1.6,  # contacts below this are listed (warnings)
    # Backbone N-CA-C angle. Engh & Huber: 111.2 +- 2.8 deg (GLY 112.5, PRO 112.1);
    # the window is +-15 deg around it, for a raw (pre-minimization) model.
    "tau_window_deg": (95.0, 125.0),
    "tau_max_change_deg": 15.0,  # largest change from the pre-optimizer reference
    "tau_preexisting_slack_deg": 2.0,  # tolerated drift of a pre-existing outlier
    # N-CA-CB and CB-CA-C. Engh & Huber: 110.5 +- 1.7 and 110.1 +- 1.9 deg (PRO
    # N-CA-CB 103.0); the same lenient window and change bound as tau. The
    # MODELLER models span 103.3-118.5 deg.
    "ca_angle_window_deg": (95.0, 125.0),
    "ca_angle_max_change_deg": 15.0,
}
#: Bond angles at CA checked by the backbone QC and bounded by the optimizer's
#: backrub guard: name -> (atom, CA, atom). GLY has only N-CA-C.
CA_ANGLES = OrderedDict([("N-CA-C", ("N", "CA", "C")),
                         ("N-CA-CB", ("N", "CA", "CB")),
                         ("CB-CA-C", ("CB", "CA", "C"))])
#: Telopeptide length (residues from each chain end) included in the ring check.
TERMINAL_RESIDUES = 20

# (resname, centre, a, b, c, natural sign, label) for side-chain centres.
# CIP: HYP C4 OD1 > CD > CB (4R: V < 0); THR CB OG1 > CA > CG2 (3R: V < 0);
# ILE CB CA > CG1 > CG2 (3S: V > 0). Verified on the MODELLER template output.
SIDECHAIN_CENTRES = [
    ("HYP", "CG", "OD1", "CD", "CB", -1, "HYP C4 4R"),
    ("THR", "CB", "OG1", "CA", "CG2", -1, "THR C3 3R"),
    ("ILE", "CB", "CA", "CG1", "CG2", +1, "ILE C3 3S"),
]
# Hyl C5 (CD bearing OD): CIP OD > CE > CG > H for every hydroxylysine-derived
# residue, so the natural 5R configuration is V(CD; OD, CE, CG) < 0 (verified
# with RDKit's CIP labeler on LYX built by the RLYX patch).
HYL_C5 = ("CD", "OD", "CE", "CG", -1)
# AGS (glucosepane) ring centres: there is no single natural reference in the
# ColBuilder model, so the configuration built by the RAGS patch is required.
AGS_RING_SIGNATURE = {
    "C15": (("NZ", "NH2", "C16"), +1),
    "C18": (("O18", "C17", "C19"), -1),
    "C19": (("O19", "C18", "C20"), +1),
}
CIS_ALLOWED = {"PRO", "HYP"}
#: AMBER atom types of trigonal (sp2) atoms; a crosslink partner must lie in
#: their plane. Everything else (CT, N3, OH, ...) is tetrahedral.
SP2_TYPES = frozenset({"C", "CA", "CB", "CC", "CK", "CM", "CN", "CQ", "CR", "CV", "CW",
                       "C*", "N", "NA", "NB", "NC", "N2", "N*", "O", "O2"})


def signed_volume(centre, a, b, c) -> float:
    """Normalized signed volume (a-X).[(b-X)x(c-X)]."""
    u, v, w = a - centre, b - centre, c - centre
    norm = np.linalg.norm(u) * np.linalg.norm(v) * np.linalg.norm(w)
    return float(np.dot(u, np.cross(v, w)) / max(norm, 1e-12))


def angle_deg(a, b, c) -> float:
    u, v = a - b, c - b
    cosine = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def dihedral_deg(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def cell_vectors(cell: Sequence[float] = CELL_3HR2) -> np.ndarray:
    """Cell vectors (rows) with the convention of generate_copies.py."""
    a, b, c, alpha, beta, gamma = cell
    alpha, beta, gamma = (math.radians(x) for x in (alpha, beta, gamma))
    cx = c * math.cos(beta)
    cy = c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / math.sin(gamma)
    return np.array([
        [a, 0.0, 0.0],
        [b * math.cos(gamma), b * math.sin(gamma), 0.0],
        [cx, cy, math.sqrt(c * c - cx * cx - cy * cy)],
    ])


def read_residues(pdb_path: Union[str, Path]) -> "OrderedDict[Tuple[str, int], Dict[str, Any]]":
    """Residues keyed by (chain, number), in file order (first model only)."""
    residues: "OrderedDict[Tuple[str, int], Dict[str, Any]]" = OrderedDict()
    with open(pdb_path) as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            key = (line[21], int(line[22:26]))
            entry = residues.setdefault(key, {"name": line[17:20].strip(), "atoms": {}})
            entry["atoms"][line[12:16].strip()] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return residues


def _next_residue(residues, key):
    following = (key[0], key[1] + 1)
    return following if following in residues else None


def check_chirality(residues) -> Dict[str, Any]:
    """CA and side-chain stereocentres of every residue."""
    d_residues, planar, unnatural, ags = [], [], [], {}
    for (chain, number), residue in residues.items():
        atoms, name = residue["atoms"], residue["name"]
        label = f"{name}{number}.{chain}"
        if all(k in atoms for k in ("N", "CA", "C", "CB")):
            volume = signed_volume(atoms["CA"], atoms["N"], atoms["C"], atoms["CB"])
            if volume < 0:
                d_residues.append([label, round(volume, 3)])
            elif volume < TOLERANCES["min_ca_volume"]:
                planar.append([label, round(volume, 3)])
        if name == "HYP" and "CD" not in atoms and "CD2" in atoms:
            atoms = dict(atoms, CD=atoms["CD2"])
        for resname, x, a, b, c, sign, text in SIDECHAIN_CENTRES:
            if name == resname and all(k in atoms for k in (x, a, b, c)):
                volume = signed_volume(atoms[x], atoms[a], atoms[b], atoms[c])
                if volume * sign < TOLERANCES["min_sidechain_volume"]:
                    unnatural.append([label, text, round(volume, 3)])
        x, a, b, c, sign = HYL_C5
        if _is_hydroxylysine(name) and all(k in atoms for k in (x, a, b, c)):
            volume = signed_volume(atoms[x], atoms[a], atoms[b], atoms[c])
            if volume * sign < TOLERANCES["min_sidechain_volume"]:
                unnatural.append([label, "Hyl C5 5R", round(volume, 3)])
        if name == "AGS":
            signature = {}
            for centre, ((a, b, c), sign) in AGS_RING_SIGNATURE.items():
                if all(k in atoms for k in (centre, a, b, c)):
                    volume = signed_volume(atoms[centre], atoms[a], atoms[b], atoms[c])
                    signature[centre] = round(volume, 3)
                    if volume * sign < TOLERANCES["min_sidechain_volume"]:
                        unnatural.append([label, f"AGS {centre} ring signature", round(volume, 3)])
            ags[label] = signature
    return {"D_residues": d_residues, "near_planar_CA": planar,
            "unnatural_sidechain_centres": unnatural, "AGS_ring_volumes": ags}


def _is_hydroxylysine(resname: str) -> bool:
    """True for residues whose template has an sp3 CD bonded to a hydroxyl OD."""
    template = residue_templates(RTP).get(resname)
    if not template or template["atoms"].get("CD") != "CT":
        return False
    return template["atoms"].get("OD", "").startswith("OH") and any(
        {"CD", "OD"} == {a, b} for a, b in template["bonds"]
    )


def check_peptides(residues) -> Dict[str, Any]:
    """Peptide C-N lengths and cis peptides between consecutive residues."""
    low, high = TOLERANCES["peptide_cn_A"]
    broken, cis, lengths = [], [], []
    for key, residue in residues.items():
        following = _next_residue(residues, key)
        if following is None:
            continue
        a, b = residue["atoms"], residues[following]["atoms"]
        if not all(k in a for k in ("CA", "C")) or not all(k in b for k in ("N", "CA")):
            continue
        label = f"{residue['name']}{key[1]}.{key[0]}-{residues[following]['name']}{following[1]}"
        length = float(np.linalg.norm(a["C"] - b["N"]))
        lengths.append(length)
        if not low <= length <= high:
            broken.append([label, round(length, 3)])
            continue
        omega = dihedral_deg(a["CA"], a["C"], b["N"], b["CA"])
        if abs(omega) < TOLERANCES["cis_omega_deg"] and residues[following]["name"] not in CIS_ALLOWED:
            cis.append([label, round(omega, 1)])
    return {"n_peptides": len(lengths), "broken": broken, "cis_non_pro": cis,
            "cn_range_A": [round(min(lengths), 3), round(max(lengths), 3)] if lengths else None}


def backbone_taus(residues) -> Dict[Tuple[str, int], float]:
    """N-CA-C angle (deg) of every residue with N, CA and C, keyed (chain, number)."""
    taus = {}
    for key, residue in residues.items():
        atoms = residue["atoms"]
        if all(k in atoms for k in ("N", "CA", "C")):
            taus[key] = angle_deg(atoms["N"], atoms["CA"], atoms["C"])
    return taus


def ca_angles_of(atoms: Dict[str, np.ndarray]) -> Dict[str, float]:
    """The CA_ANGLES (deg) that one residue's atoms define (GLY: N-CA-C only)."""
    return {name: angle_deg(atoms[a], atoms[b], atoms[c])
            for name, (a, b, c) in CA_ANGLES.items() if all(k in atoms for k in (a, b, c))}


def backbone_angles(residues) -> Dict[Tuple[str, int], Dict[str, float]]:
    """{(chain, number): {"N-CA-C": deg, "N-CA-CB": deg, "CB-CA-C": deg}} of every residue."""
    out = {}
    for key, residue in residues.items():
        angles = ca_angles_of(residue["atoms"])
        if angles:
            out[key] = angles
    return out


def _angle_limits(angle: str) -> Tuple[Tuple[float, float], float]:
    if angle == "N-CA-C":
        return TOLERANCES["tau_window_deg"], TOLERANCES["tau_max_change_deg"]
    return TOLERANCES["ca_angle_window_deg"], TOLERANCES["ca_angle_max_change_deg"]


def classify_ca_angle(value: float, reference: Optional[float] = None,
                      allow_preexisting: bool = False, margin: float = 0.0,
                      angle: str = "N-CA-C") -> str:
    """'ok', 'preexisting', 'changed' or 'outside_window' for one bond angle at CA.

    'changed': moved by more than the change bound from the reference.
    'preexisting': outside the window, but so is the reference, and the angle
    moved by at most tau_preexisting_slack_deg (only with allow_preexisting).
    The crosslink optimizer accepts 'ok' and 'preexisting'; the QC fails on
    'changed' and 'outside_window'. ``margin`` (deg) narrows the window and the
    change bound: the optimizer uses a margin so that its result still passes
    the QC after the coordinates are rounded to the PDB format (0.001 A).
    ``angle`` is a CA_ANGLES name; it selects the tolerances.
    """
    (qc_low, qc_high), max_change = _angle_limits(angle)
    if reference is not None and abs(value - reference) > max_change - margin:
        return "changed"
    if qc_low + margin <= value <= qc_high - margin:
        return "ok"
    if (allow_preexisting and reference is not None and not qc_low <= reference <= qc_high
            and abs(value - reference) <= TOLERANCES["tau_preexisting_slack_deg"] - margin):
        return "preexisting"
    return "outside_window"


def classify_tau(tau: float, reference: Optional[float] = None,
                 allow_preexisting: bool = False, margin: float = 0.0) -> str:
    """classify_ca_angle for the N-CA-C angle (tau)."""
    return classify_ca_angle(tau, reference, allow_preexisting, margin, "N-CA-C")


def _as_angle_reference(reference) -> Optional[Dict[Tuple[str, int], Dict[str, float]]]:
    """Accept {key: {angle: deg}} or the older {key: tau} (N-CA-C only)."""
    if reference is None:
        return None
    return {key: (dict(value) if isinstance(value, dict) else {"N-CA-C": float(value)})
            for key, value in reference.items()}


def check_backbone_angles(residues, reference_taus=None,
                          allow_preexisting: bool = False) -> Dict[str, Any]:
    """N-CA-C, N-CA-CB and CB-CA-C of every residue against the window and the reference.

    ``reference_taus``: the same angles before the optimizer, {key: {angle: deg}}
    (``backbone_angles``) or the older {key: tau}, which then only references N-CA-C
    (N-CA-CB and CB-CA-C are checked against the window only).
    Entries of the failure lists: [residue, value, reference, angle name].
    """
    angles = backbone_angles(residues)
    reference = _as_angle_reference(reference_taus)
    taus = {k: v["N-CA-C"] for k, v in angles.items() if "N-CA-C" in v}
    out = {"n_residues": len(taus), "with_reference": reference is not None,
           "angles_checked": list(CA_ANGLES),
           "outside_window": [], "changed": [], "preexisting_outside_window": []}
    if taus:
        out["tau_range_deg"] = [round(min(taus.values()), 1), round(max(taus.values()), 1)]
    out["angle_range_deg"] = {}
    for name in CA_ANGLES:
        values = [v[name] for v in angles.values() if name in v]
        if values:
            out["angle_range_deg"][name] = [round(min(values), 1), round(max(values), 1)]
    if reference is not None:
        changes = defaultdict(list)
        for key, values in angles.items():
            for name, value in values.items():
                if name in reference.get(key, {}):
                    changes[name].append(abs(value - reference[key][name]))
        out["max_abs_change_deg"] = round(max(changes["N-CA-C"], default=0.0), 1)
        out["max_abs_change_by_angle_deg"] = {name: round(max(changes[name], default=0.0), 1)
                                              for name in CA_ANGLES if name in changes}
    for key, values in angles.items():
        for name, value in values.items():
            ref = reference.get(key, {}).get(name) if reference is not None else None
            status = classify_ca_angle(value, ref, allow_preexisting, angle=name)
            if status == "ok":
                continue
            entry = [f"{residues[key]['name']}{key[1]}.{key[0]}", round(value, 1),
                     None if ref is None else round(ref, 1), name]
            bucket = {"changed": "changed", "outside_window": "outside_window",
                      "preexisting": "preexisting_outside_window"}[status]
            out[bucket].append(entry)
    return out


def _crosslink_roles(pair) -> List[Tuple[str, Tuple[str, int, str]]]:
    """[(role, (chain, number, atom))...] for a CrosslinkPair or an equivalent dict."""
    if isinstance(pair, dict):
        return [(role, tuple(value)) for role, value in pair.items()]
    roles = [("R1", (pair.position1.chain_id, pair.position1.residue_number, pair.position1.atom_name)),
             ("R2", (pair.position2.chain_id, pair.position2.residue_number, pair.position2.atom_name))]
    if pair.position3 is not None:
        p3 = pair.position3
        roles.append(("R3", (p3.chain_id, p3.residue_number, p3.atom_name)))
        roles.append(("R3b", (p3.chain_id, p3.residue_number, p3.atom_name2 or p3.atom_name)))
    return roles


def check_junctions(residues, crosslinks: Iterable, copies: Sequence[str],
                    cell: Sequence[float] = CELL_3HR2) -> Dict[str, Any]:
    """Geometry of every crosslink junction between the two translated copies.

    Divalent: R1 in one copy bonds R2 in the other. Trivalent (PYD-like): R1 and
    R2 in one copy bond R3 (atoms A31, A32) in the other. Both assignments are
    tried; the closer one is the junction the optimizer built.
    """
    vectors = cell_vectors(cell)
    lattice = [np.array(COPY_TRANSLATIONS[c], dtype=int) for c in copies]
    templates = residue_templates(RTP)
    out = []
    for crosslink in crosslinks:
        roles = dict(_crosslink_roles(crosslink))
        if "R3" in roles:
            bonds = [(roles["R1"], roles["R3"]), (roles["R2"], roles["R3b"])]
        else:
            bonds = [(roles["R1"], roles["R2"])]
        best = None
        for n_x, n_y in ((lattice[0], lattice[1]), (lattice[1], lattice[0])):
            def place(key, own, shift_x=n_x @ vectors, shift_y=n_y @ vectors):
                chain, number, atom = key
                return residues[(chain, number)]["atoms"][atom] + (shift_x if own else shift_y)
            try:
                distances = [float(np.linalg.norm(place(x, True) - place(y, False))) for x, y in bonds]
            except KeyError as exc:
                raise SequenceGenerationError(
                    "Crosslink atom missing in the built structure",
                    error_code="SEQ_ERR_005", context={"missing": str(exc)})
            if best is None or sum(distances) < sum(best[0]):
                best = (distances, place, n_y - n_x)
        distances, place, offset = best
        record = {"bonds": [], "ok": True}
        for (x, y), distance in zip(bonds, distances):
            entry = {"atoms": [f"{residues[x[:2]]['name']}{x[1]}.{x[0]}:{x[2]}",
                               f"{residues[y[:2]]['name']}{y[1]}.{y[0]}:{y[2]}"],
                     # (chain, residue, atom) of both atoms and the lattice translation
                     # from the first atom's image to the second's (3HR2 cell units)
                     "keys": [list(x), list(y)], "image_offset": [int(v) for v in offset],
                     "forming_A": round(distance, 3), "angles_deg": {}, "out_of_plane_deg": {}}
            for (key, own), (other, other_own) in (((x, True), (y, False)), ((y, False), (x, True))):
                resname = residues[key[:2]]["name"]
                template = templates.get(resname, {"atoms": {}, "bonds": []})
                neighbours = sorted(
                    (b if a == key[2] else a) for a, b in template["bonds"] if key[2] in (a, b)
                )
                neighbours = [n for n in neighbours if not is_hydrogen(n) and n[0] not in "-+"
                              and n in residues[key[:2]]["atoms"]]
                centre, partner = place(key, own), place(other, other_own)
                for n in neighbours:
                    entry["angles_deg"][f"{n}-{key[2]}-{other[2]}"] = round(
                        angle_deg(place((key[0], key[1], n), own), centre, partner), 1)
                if template["atoms"].get(key[2]) in SP2_TYPES and len(neighbours) == 2:
                    p1, p2 = (place((key[0], key[1], n), own) for n in neighbours)
                    normal = np.cross(p1 - centre, p2 - centre)
                    bond = partner - centre
                    sine = abs(np.dot(normal, bond)) / max(
                        np.linalg.norm(normal) * np.linalg.norm(bond), 1e-12)
                    entry["out_of_plane_deg"][f"{other[2]} on {key[2]}"] = round(
                        math.degrees(math.asin(min(1.0, sine))), 1)
            low, high = TOLERANCES["forming_A"]
            alow, ahigh = TOLERANCES["junction_angle_deg"]
            problems = []
            if not low <= distance <= high:
                problems.append(f"forming distance {distance:.2f} A outside [{low}, {high}]")
            problems += [f"angle {k} = {v} deg outside [{alow}, {ahigh}]"
                         for k, v in entry["angles_deg"].items() if not alow <= v <= ahigh]
            problems += [f"substituent {k} {v} deg out of the ring plane"
                         for k, v in entry["out_of_plane_deg"].items()
                         if v > TOLERANCES["substituent_out_of_plane_deg"]]
            entry["problems"] = problems
            record["ok"] &= not problems
            record["bonds"].append(entry)
        if "R3" in roles:
            chain, number, _ = roles["R3"]
            if residues[(chain, number)]["name"] in ("LYX", "LXX", "LXY", "LYY"):
                ring = [residues[(chain, number)]["atoms"].get(n)
                        for n in ("NZ", "C10", "C11", "C12", "C13", "C14")]
                ring = np.array([p for p in ring if p is not None])
                centred = ring - ring.mean(axis=0)
                rms = float(np.sqrt(np.mean((centred @ np.linalg.svd(centred)[2][2]) ** 2)))
                record["ring_rms_A"] = round(rms, 3)
                if rms > TOLERANCES["ring_rms_A"]:
                    record["ok"] = False
                    record["bonds"][0]["problems"].append(f"pyridinium ring rms {rms:.3f} A")
        out.append(record)
    return {"copies": list(copies), "crosslinks": out}


CROSSLINK_RESIDUES = {"LYX", "LY2", "LY3", "LXX", "LX2", "LX3", "LXY", "LYY", "L2Y", "L3Y",
                      "L2X", "L3X", "AGS", "LGX", "LZS", "LZD", "APD", "LPS", "L4Y", "L5Y",
                      "L4X", "L5X", "LY4", "LY5", "L44", "L5S"}


def _lattice_images(xyz: np.ndarray, vectors: np.ndarray, margin: float):
    """Lattice translations whose image overlaps the molecule's bounding box."""
    low, high = xyz.min(axis=0) - margin, xyz.max(axis=0) + margin
    for n in np.ndindex(17, 9, 13):
        n = np.array(n) - (8, 4, 6)
        if not n.any():
            continue
        shift = n @ vectors
        if np.all(low + shift <= high) and np.all(high + shift >= low):
            yield n, shift


CATALOG = Path(__file__).resolve().parents[2] / "data" / "sequence" / "crosslinks.csv"


@lru_cache(maxsize=4)
def catalog_junction_atoms(catalog: Union[str, Path] = CATALOG) -> frozenset:
    """{(resname, atom)} of every crosslink-forming atom in the crosslink catalog
    (columns R1/A1, R2/A2, R3/A31/A32)."""
    atoms = set()
    try:
        with open(catalog) as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return frozenset()
    for row in rows:
        for residue, columns in (("R1", ("A1",)), ("R2", ("A2",)), ("R3", ("A31", "A32"))):
            name = (row.get(residue) or "").strip()
            for column in columns:
                atom = (row.get(column) or "").strip()
                if name and atom and "NONE" not in (name, atom):
                    atoms.add((name, atom))
    return frozenset(atoms)


def junction_exclusions(residues, keys: List[Tuple[str, int, str]], xyz: np.ndarray,
                        images, junctions: Optional[Iterable] = None,
                        detect: bool = True, vectors: Optional[np.ndarray] = None,
                        ) -> Tuple[set, List[Dict[str, Any]]]:
    """Atom pairs bonded across crosslink junctions, for the lattice-contact check.

    Junctions are the declared ones (``junctions``: ((chain, residue, atom),
    (chain, residue, atom), lattice offset of the second atom's image)) plus,
    with ``detect``, pairs of catalog junction atoms (``catalog_junction_atoms``)
    of crosslink residues in different images within the forming-distance window
    (e.g. the PYD junctions of a template in the mutated-PDB workflow, whose
    crosslinks are not re-declared). Returns ({(key_a, key_b, offset)}: atom a in
    image 0 and atom b in image ``offset`` are 1-2 or 1-3 across a junction; both
    orientations), and the junction list.
    """
    vectors = cell_vectors() if vectors is None else vectors
    index = {k: i for i, k in enumerate(keys)}
    found = {}
    for x, y, offset in junctions or ():
        x, y, offset = tuple(x), tuple(y), tuple(int(v) for v in offset)
        if x in index and y in index:
            found[(x, y, offset)] = "declared"
    if detect:
        # Every catalog junction atom forms one crosslink bond: pair them greedily
        # by distance (closest first, each atom once), so that a ring neighbour of
        # the real partner (e.g. PYD C13 at 2.3-2.6 A from the LY2 CB bonded to C12)
        # is not taken for a second junction.
        names = catalog_junction_atoms()
        candidates = [i for i, k in enumerate(keys)
                      if (residues[k[:2]]["name"], k[2]) in names
                      and residues[k[:2]]["name"] in CROSSLINK_RESIDUES]
        used = {k for x, y, _ in found for k in (x, y)}
        pairs = []
        if candidates:
            tree = cKDTree(xyz[candidates])
            high = TOLERANCES["forming_A"][1]
            for n, shift in images:
                n = tuple(int(v) for v in n)
                for p, hits in enumerate(tree.query_ball_point(xyz[candidates] + shift, high)):
                    for q in hits:
                        a, b = keys[candidates[q]], keys[candidates[p]]  # a in 0, b in n
                        d = float(np.linalg.norm(xyz[candidates[p]] + shift - xyz[candidates[q]]))
                        pairs.append((d, a, b, n))
        for d, a, b, n in sorted(pairs):
            if a in used or b in used or a[:2] == b[:2]:
                continue
            found[(a, b, n)] = "detected"
            used.update((a, b))
    # Heavy-atom neighbours inside each residue (bonds are < 1.9 A in a built model).
    neighbours = {}

    def first_shell(key):
        if key not in neighbours:
            own = [k for k in residues[key[:2]]["atoms"] if not is_hydrogen(k)]
            centre = residues[key[:2]]["atoms"][key[2]]
            neighbours[key] = [key[:2] + (k,) for k in own if k != key[2]
                               and np.linalg.norm(residues[key[:2]]["atoms"][k] - centre) < 1.9]
        return neighbours[key]

    excluded = set()
    for (x, y, offset), _ in found.items():
        back = tuple(-v for v in offset)
        pairs = [(x, y)] + [(n, y) for n in first_shell(x)] + [(x, n) for n in first_shell(y)]
        for a, b in pairs:
            excluded.add((a, b, offset))
            excluded.add((b, a, back))
    listed = [{"atoms": [f"{residues[x[:2]]['name']}{x[1]}.{x[0]}:{x[2]}",
                         f"{residues[y[:2]]['name']}{y[1]}.{y[0]}:{y[2]}"],
               "image_offset": list(offset), "source": source,
               "distance_A": round(float(np.linalg.norm(
                   xyz[index[y]] + np.array(offset) @ vectors - xyz[index[x]])), 3)}
              for (x, y, offset), source in found.items()]
    return excluded, listed


def check_lattice_contacts(residues, cell: Sequence[float] = CELL_3HR2,
                           junctions: Optional[Iterable] = None,
                           detect_junctions: bool = True) -> Dict[str, Any]:
    """Non-bonded heavy-atom overlaps within the molecule and with its lattice
    images, and bonds through rings near crosslinks and telopeptides.

    Bonded pairs (skipped): pairs inside one residue, peptide C-N, and pairs up to
    1-3 across a crosslink junction (``junction_exclusions``; declared
    ``junctions`` plus detected ones). Any other pair, including two crosslink
    residues in different images, is checked.
    """
    keys, xyz = [], []
    for (chain, number), residue in residues.items():
        for name, point in residue["atoms"].items():
            if not is_hydrogen(name):
                keys.append((chain, number, name))
                xyz.append(point)
    xyz = np.array(xyz)
    vectors = cell_vectors(cell)
    tree = cKDTree(xyz)
    limit = TOLERANCES["report_contact_A"]
    crosslinked = np.array([residues[k[:2]]["name"] in CROSSLINK_RESIDUES for k in keys])
    images = list(_lattice_images(xyz, vectors, max(limit, TOLERANCES["forming_A"][1])))
    excluded, junction_list = junction_exclusions(residues, keys, xyz, images, junctions,
                                                  detect=detect_junctions, vectors=vectors)

    def bonded(i, j, offset):
        a, b = keys[i], keys[j]
        if offset == (0, 0, 0) and a[:2] == b[:2]:
            return True  # intra-residue pairs below 1.6 A are bonds
        if (offset == (0, 0, 0) and a[0] == b[0] and abs(a[1] - b[1]) == 1
                and {a[2], b[2]} == {"C", "N"}):
            return True  # peptide bond
        return (a, b, offset) in excluded  # up to 1-3 across a crosslink junction

    contacts = []
    for i, j in tree.query_pairs(limit, output_type="ndarray"):
        if not bonded(int(i), int(j), (0, 0, 0)):
            contacts.append((float(np.linalg.norm(xyz[i] - xyz[j])), i, j, (0, 0, 0)))
    for n, shift in images:
        if tuple(n) < (0, 0, 0):
            continue  # the contact with image -n is the same pair seen from the other side
        # every pair within the limit (atom a in image 0, atom b in image n), not only
        # the nearest one: a skipped junction partner must not hide another contact
        pairs = tree.sparse_distance_matrix(cKDTree(xyz + shift), limit, output_type="ndarray")
        offset = tuple(int(v) for v in n)
        for a, b, d in zip(pairs["i"], pairs["j"], pairs["v"]):
            if not bonded(int(a), int(b), offset):
                contacts.append((float(d), int(a), int(b), offset))
    contacts.sort()

    def label(i):
        chain, number, name = keys[i]
        return f"{residues[(chain, number)]['name']}{number}.{chain}:{name}"

    listed = [[label(i), label(j), list(n), round(d, 2)] for d, i, j, n in contacts]
    overlaps = [c for c in listed if c[3] < TOLERANCES["min_contact_A"]]

    # Bonds through rings, near crosslinks and telopeptides (where the optimizer
    # moves atoms), against every image within reach.
    ends = {}
    for chain, number in residues:
        low, high = ends.get(chain, (number, number))
        ends[chain] = (min(low, number), max(high, number))
    seeds = [i for i, k in enumerate(keys) if crosslinked[i]
             or k[1] - ends[k[0]][0] < TERMINAL_RESIDUES or ends[k[0]][1] - k[1] < TERMINAL_RESIDUES]
    region = cKDTree(xyz[seeds]) if seeds else None
    piercings = []
    if region is not None:
        local_keys, local_xyz = [], []
        for n, shift in [(np.zeros(3, dtype=int), np.zeros(3))] + images:
            distance, _ = region.query(xyz + shift, k=1, distance_upper_bound=8.0)
            for i in np.flatnonzero(np.isfinite(distance)):
                local_keys.append((tuple(int(v) for v in n),) + keys[i])
                local_xyz.append(xyz[i] + shift)
        local_xyz = np.array(local_xyz)
        index = {k: i for i, k in enumerate(local_keys)}
        bonds = []
        for (i, j) in cKDTree(local_xyz).query_pairs(1.9, output_type="ndarray"):
            a, b = local_keys[i], local_keys[j]
            same_residue = a[:3] == b[:3]
            peptide = (a[0] == b[0] and a[1] == b[1] and abs(a[2] - b[2]) == 1
                       and {a[3], b[3]} == {"C", "N"})
            if same_residue or peptide:
                bonds.append((int(i), int(j)))
        rings = []
        seen = set()
        for k in local_keys:
            residue = k[:3]
            if residue in seen:
                continue
            seen.add(residue)
            for names in template_rings(residues[k[1:3]]["name"]):
                members = [index.get(residue + (name,)) for name in names]
                if all(m is not None for m in members):
                    rings.append(tuple(members))
        if rings and bonds:
            labels = [f"{residues[k[1:3]]['name']}{k[2]}.{k[1]}:{k[3]} T={list(k[0])}"
                      for k in local_keys]
            hits = RingScreen(local_xyz, bonds, rings, labels=labels).check(local_xyz)
            piercings = [[h["ring_atoms"][0], h["bond_atoms"]] for h in hits
                         if h["status"] == "penetration"]
    return {"n_images": len(images), "contacts_below_A": limit, "n_contacts": len(listed),
            "contacts": listed[:20], "overlaps": overlaps[:20], "ring_piercings": piercings[:20],
            "junctions_excluded": junction_list}


def analyse(pdb_path: Union[str, Path], crosslinks: Optional[Iterable] = None,
            copies: Optional[Sequence[str]] = None,
            reference_pdb: Optional[Union[str, Path]] = None,
            allow_preexisting_tau: bool = False) -> Dict[str, Any]:
    """Run every check and return the report (``failures`` lists what failed).

    ``reference_pdb``: the same molecule before the crosslink optimizer (its
    bond angles at CA are the reference of the backbone check).
    ``allow_preexisting_tau``: do not fail angles at CA that are already outside
    the window in the reference and were not moved (use it only when the
    reference is the MODELLER model, not a previously built template).
    """
    residues = read_residues(pdb_path)
    report = {"schema": 3, "structure": str(pdb_path), "tolerances": TOLERANCES,
              "n_residues": len(residues),
              "reference": None if reference_pdb is None else str(reference_pdb)}
    report["chirality"] = check_chirality(residues)
    report["peptides"] = check_peptides(residues)
    reference_angles = backbone_angles(read_residues(reference_pdb)) if reference_pdb else None
    report["backbone"] = check_backbone_angles(residues, reference_angles, allow_preexisting_tau)
    crosslinks = list(crosslinks or [])
    declared = []
    if crosslinks and copies:
        report["junctions"] = check_junctions(residues, crosslinks, copies)
        declared = [(bond["keys"][0], bond["keys"][1], bond["image_offset"])
                    for record in report["junctions"]["crosslinks"] for bond in record["bonds"]]
    report["lattice"] = check_lattice_contacts(residues, junctions=declared)
    failures = []
    chirality = report["chirality"]
    if chirality["D_residues"]:
        failures.append(f"{len(chirality['D_residues'])} D residues: "
                        f"{[d[0] for d in chirality['D_residues']][:10]}")
    if chirality["near_planar_CA"]:
        failures.append(f"near-planar CA: {[d[0] for d in chirality['near_planar_CA']][:10]}")
    if chirality["unnatural_sidechain_centres"]:
        failures.append(f"unnatural side-chain centres: {chirality['unnatural_sidechain_centres'][:10]}")
    if report["peptides"]["broken"]:
        failures.append(f"broken peptide bonds: {report['peptides']['broken'][:10]}")
    if report["peptides"]["cis_non_pro"]:
        failures.append(f"cis non-Pro peptides: {report['peptides']['cis_non_pro'][:10]}")
    backbone = report["backbone"]
    warnings = []
    for name in CA_ANGLES:
        (low, high), max_change = _angle_limits(name)
        outside = [e[:3] for e in backbone["outside_window"] if e[3] == name]
        changed = [e[:3] for e in backbone["changed"] if e[3] == name]
        preexisting = [e[:3] for e in backbone["preexisting_outside_window"] if e[3] == name]
        if outside:
            failures.append(f"{name} outside [{low}, {high}] deg (residue, angle, reference): "
                            f"{outside[:10]}")
        if changed:
            failures.append(f"{name} changed by more than {max_change} deg from the structure "
                            f"before the optimizer (residue, angle, reference): {changed[:10]}")
        if preexisting:
            warnings.append(f"{name} outside [{low}, {high}] deg already in the reference "
                            f"(not moved): {preexisting[:10]}")
    if report["lattice"]["overlaps"]:
        failures.append(f"overlapping atoms (< {TOLERANCES['min_contact_A']} A, lattice "
                        f"image in brackets): {report['lattice']['overlaps'][:10]}")
    if report["lattice"]["ring_piercings"]:
        failures.append(f"bonds through rings: {report['lattice']['ring_piercings'][:10]}")
    for record in report.get("junctions", {}).get("crosslinks", []):
        for bond in record["bonds"]:
            if bond["problems"]:
                failures.append(f"junction {bond['atoms']}: {bond['problems']}")
    report["failures"] = failures
    report["warnings"] = warnings
    report["passed"] = not failures
    return report


def run_stereo_qc(pdb_path: Union[str, Path], crosslinks: Optional[Iterable] = None,
                  copies: Optional[Sequence[str]] = None, allow_failure: bool = False,
                  report_path: Optional[Union[str, Path]] = None,
                  reference_pdb: Optional[Union[str, Path]] = None,
                  allow_preexisting_tau: bool = False) -> Dict[str, Any]:
    """Check a built model; write the JSON report; fail closed.

    Raises:
        SequenceGenerationError (SEQ_ERR_005): if any check fails and
            ``allow_failure`` (diagnostics only) is not set.
    """
    report = analyse(pdb_path, crosslinks, copies, reference_pdb=reference_pdb,
                     allow_preexisting_tau=allow_preexisting_tau)
    report_path = Path(report_path) if report_path else Path(str(pdb_path) + ".stereo_qc.json")
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    for warning in report["warnings"]:
        LOG.warning(f"  Stereo/geometry QC: {warning}")
    if report["passed"]:
        LOG.info(f"  Stereo/geometry QC passed ({report['n_residues']} residues); "
                 f"report: {report_path.name}")
        return report
    for failure in report["failures"]:
        LOG.error(f"  Stereo/geometry QC: {failure}")
    if allow_failure:
        LOG.warning("  allow_stereo_qc_failure is set: writing the structure anyway "
                    "(diagnostics only, do not simulate it)")
        return report
    raise SequenceGenerationError(
        "Stereochemistry/geometry QC failed for the built structure",
        error_code="SEQ_ERR_005",
        context={"structure": str(pdb_path), "report": str(report_path),
                 "failures": report["failures"][:20]},
    )
