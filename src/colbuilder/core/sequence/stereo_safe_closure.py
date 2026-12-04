"""
Stereo-safe moves and Monte Carlo closure for crosslink optimization.

The previous crosslink optimizer rotated CB about axes through CA (rotation
relative to the backbone plane and psi moves) and rotated single residues about
phi/psi without moving the rest of the chain. Those moves inverted CA centres
(D amino acids at LY2/LY3/LYX) and broke peptide bonds. Its Phase-1 scan also
accepted its first trial unconditionally (the best distance started at +inf),
and no random generator was seeded.

The model below uses only moves that rigidly rotate a covalently bonded
fragment about one of its own bonds, or a backrub (Davis et al., Structure 2006):

- side-chain torsions of the crosslinked residues and of neighbouring side
  chains (acyclic sp3 bonds, as in the glucosepane closure);
- backrub of each crosslinked residue: residue i, C/O of i-1 and N/H of i+1
  rotate about the CA(i-1)-CA(i+1) axis. This changes the three bond angles at
  the flanking CA atoms i-1 and i+1: N-CA-C (tau) and CB-CA-C at i-1, N-CA-C and
  N-CA-CB at i+1. All three angles at both flanks (stereo_qc.CA_ANGLES) are
  bounded against a reference measured ONCE, on the structure before the
  optimizer (``angle_reference``), so stages and attempts cannot add up their
  changes (round 1 left GLY104.C tau at 80 deg from 103 deg this way; round 2
  bounded tau only and left TYR6.C CB-CA-C at 79 deg in a PYL build). Residues
  up to BACKRUB_NEIGHBOURS away also backrub, so the flanking peptides can
  follow and the change is shared instead of piling up at i-1/i+1. No backrub
  moves the N of a PRO/HYP (its ring CD would stay behind and the N-CD bond
  would stretch);
- pivots about phi/psi of nearby residues that rotate the terminal tail
  carrying the crosslinked residue (telopeptides only, at most MAX_PIVOT_TAIL
  residues; used only if torsions and backrubs cannot close the junction).

Bond lengths and stereocentres are therefore preserved by construction, and bond
angles everywhere except at the backrub flank CA atoms (bounded as above); signed
volumes are still re-checked after every move as a guard. Both translated copies
receive every move, so they stay exact lattice translations of the seed
structure, into which the result is transferred by translation.
"""

# Copyright (c) 2024, ColBuilder Development Team
# Distributed under the terms of the Apache License 2.0

import itertools
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from Bio.PDB.Structure import Structure
from scipy.spatial import cKDTree

from colbuilder.core.utils.logger import setup_logger
from colbuilder.core.utils.ring_geometry import RTP, is_hydrogen, residue_templates
from colbuilder.core.sequence.steric_optimization import (
    SidechainTorsions,
    StericOptimizationError,
)
from colbuilder.core.sequence.stereo_qc import (
    CA_ANGLES, SP2_TYPES, TOLERANCES, cell_vectors, classify_ca_angle,
)

LOG = setup_logger(__name__)

#: Equilibrium length of the bond formed by the crosslink, by element pair.
FORMING_BOND_A = {("C", "C"): 1.51, ("C", "N"): 1.47, ("C", "O"): 1.43}
#: Largest backbone tail (residues) a pivot move may rotate; helix residues are
#: far from a terminus and therefore only receive torsion and backrub moves.
MAX_PIVOT_TAIL = 20
#: Pivot residues considered on each side of a crosslinked residue.
PIVOT_WINDOW = 6
#: Residues on each side of a crosslinked residue that also receive backrub moves
#: (0 = only the crosslinked residue itself, the round-1 move set).
BACKRUB_NEIGHBOURS = 2
#: Largest change of the N-CA-C angle at the residues flanking a backrub, from
#: the pre-optimizer reference; the angle must also stay inside the QC window
#: (stereo_qc.TOLERANCES["tau_window_deg"]). Same bound as the post-build QC.
MAX_TAU_CHANGE_DEG = TOLERANCES["tau_max_change_deg"]
#: The same for N-CA-CB and CB-CA-C at the flanks (QC "ca_angle_*" tolerances).
MAX_CA_ANGLE_CHANGE_DEG = TOLERANCES["ca_angle_max_change_deg"]
#: The optimizer keeps every bond angle at a flank CA this far (deg) inside the QC
#: window and change bound, so that rounding the coordinates to the PDB format
#: cannot push an accepted angle across the QC limit (seed 4 of N1C1 ended at
#: 95.00 -> 94.99 deg).
TAU_MARGIN_DEG = 0.5
ANGLE_MARGIN_DEG = TAU_MARGIN_DEG
#: Residues whose N carries a ring atom besides CA: a backrub may not move their N.
RING_N_RESIDUES = frozenset({"PRO", "HYP"})
#: Smallest |normalised signed volume| accepted at a stereocentre.
MIN_CHIRAL_VOLUME = 0.3
#: Heavy-atom contact distances (A) below which the soft steric penalty acts.
STATIC_CONTACT_A = 3.0
MOBILE_CONTACT_A = 2.6
#: Moving atoms of DIFFERENT residues (and of another lattice image) are scored
#: like a static contact: with backrubs of the flanking residues the neighbouring
#: backbone moves too, and the lenient intra-residue threshold let LYX103.C OD sit
#: 1.95 A from GLY104.C O. Moving atoms of one residue keep MOBILE_CONTACT_A.
MOBILE_INTER_RESIDUE_CONTACT_A = STATIC_CONTACT_A
#: Lattice images of the molecule (3HR2 cell) within this distance (A) of the
#: moving atoms are part of the steric environment, not only the two copies.
LATTICE_REACH_A = 25.0
#: Side chains within this distance (A) of a crosslinked side chain may rotate
#: (torsions only) to make room for the crosslink.
NEIGHBOUR_SHELL_A = 5.0
#: Largest net rotation (degrees) of one pivot over a run: telopeptide tails
#: may adjust, not swing through the neighbouring molecule.
MAX_PIVOT_NET_DEG = 60.0
#: Closure targets that decide whether tail pivots are needed (stricter than
#: the post-build QC tolerances in stereo_qc.TOLERANCES).
JUNCTION_TARGETS = {"forming_A": (1.25, 2.2), "junction_angle_deg": (85.0, 145.0),
                    "out_of_plane_deg": 30.0}
#: Score weights: forming distance (per A^2), junction angles and substituent
#: out-of-plane angles (per deg^2), ideal exocyclic position on aromatic ring
#: atoms (per A^2) and change of each bond angle at the backrub flank CA atoms
#: (N-CA-C, N-CA-CB, CB-CA-C; per deg^2).
W_FORMING, W_ANGLE, W_PLANAR, W_IDEAL, W_TAU = 200.0, 0.05, 0.02, 100.0, 0.05
#: Residues whose side chains are never treated as flexible neighbours.
RIGID_NEIGHBOURS = frozenset({"GLY", "ALA", "PRO", "HYP", "ACE", "NME"})
BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "H", "HA"})


def _rotate(points, origin, axis, angle):
    """Rodrigues rotation of an (n, 3) array about an axis through origin."""
    axis = axis / np.linalg.norm(axis)
    vectors = points - origin
    cosine, sine = math.cos(angle), math.sin(angle)
    return (
        origin
        + vectors * cosine
        + np.cross(axis, vectors) * sine
        + np.outer(vectors @ axis, axis) * (1.0 - cosine)
    )


def _angle_deg(a, b, c):
    u, v = a - b, c - b
    cosine = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _signed_volume(centre, a, b, c):
    """Normalised signed volume (a-X).[(b-X)x(c-X)]; its sign is the handedness."""
    u, v, w = a - centre, b - centre, c - centre
    norm = np.linalg.norm(u) * np.linalg.norm(v) * np.linalg.norm(w)
    return float(np.dot(u, np.cross(v, w)) / max(norm, 1e-12))


def _element(name):
    return name.lstrip("0123456789")[0]


@dataclass
class _Move:
    """One rigid rotation, applied identically to both translated copies."""

    kind: str  # "torsion", "backrub" or "pivot"
    role: str  # R1/R2/R3, or "ENV" for a flexible neighbouring side chain
    label: str
    axis: Tuple[Tuple[str, int, str], Tuple[str, int, str]]
    moving: List[Tuple[str, int, str]]
    residues: List[Tuple[str, int]]  # residues whose stereocentres it can touch
    # residues whose bond angles at CA it changes (backrub flanks i-1, i+1)
    tau: List[Tuple[str, int]] = field(default_factory=list)
    index: Dict[str, Tuple[int, int, np.ndarray]] = field(default_factory=dict)
    net: float = 0.0  # accumulated angle (radians), bounded for pivots
    best_net: float = 0.0


class StereoSafeCrosslinkModel:
    """Two translated copies of one molecule, optimised as one consistent molecule.

    Every move is applied identically to ``copy1`` and ``copy2``, so the copies stay
    exact lattice translations of each other and of the seed (``initial``); the
    optimised coordinates are transferred to the seed by that translation instead
    of replaying the moves.
    """

    COPIES = ("copy1", "copy2")

    def __init__(
        self,
        structures: Dict[str, Structure],
        crosslink: Dict[str, Dict[str, Any]],
        frozen_residues=(),
        rtp_path=RTP,
        allow_pivots: bool = True,
        tau_reference: Optional[Dict[Tuple[str, int], Any]] = None,
        angle_reference: Optional[Dict[Tuple[str, int], Dict[str, float]]] = None,
    ) -> None:
        """
        Args:
            angle_reference: bond angles at CA (deg; {(chain, residue): {"N-CA-C":
                .., "N-CA-CB": .., "CB-CA-C": ..}}, ``optimize_crosslinks.
                backbone_angle_reference``) of the structure before ANY optimizer
                stage or attempt. Backrub moves are bounded against it.
            tau_reference: older form, {(chain, residue): N-CA-C}; also accepts the
                nested form. Used when ``angle_reference`` is omitted. Angles missing
                from the reference (or no reference at all) are taken from this
                model's start structure, which is only correct for a single stage.
        """
        self.structures = structures
        reference = angle_reference if angle_reference is not None else tau_reference
        self._angle_reference_in = None if not reference else {
            key: (dict(value) if isinstance(value, dict) else {"N-CA-C": float(value)})
            for key, value in reference.items()}
        self.crosslink = crosslink
        self.templates = residue_templates(rtp_path)
        self.atoms, self.xyz, self.index = {}, {}, {}
        for sid in ("initial",) + self.COPIES:
            atoms, index = [], {}
            for chain in structures[sid][0]:
                for residue in chain:
                    for atom in residue:
                        index[(chain.id, residue.id[1], atom.get_id())] = len(atoms)
                        atoms.append(atom)
            self.atoms[sid] = atoms
            self.index[sid] = index
            self.xyz[sid] = np.array([a.coord for a in atoms], dtype=float)
        if not (self.index["copy1"].keys() == self.index["copy2"].keys()
                == self.index["initial"].keys()):
            raise StericOptimizationError("Crosslink copies do not contain the same atoms")
        self.shift = {sid: self._translation(sid) for sid in self.COPIES}

        self.residues = defaultdict(list)  # chain -> ordered residue numbers
        self.resname = {}
        self.residue_keys = defaultdict(list)  # (chain, number) -> atom keys
        for key in self.index["copy1"]:
            self.residue_keys[key[:2]].append(key)
        for chain in structures["copy1"][0]:
            for residue in chain:
                self.residues[chain.id].append(residue.id[1])
                self.resname[(chain.id, residue.id[1])] = residue.resname

        is_divalent = crosslink["R3"]["type"] == "NONE"
        self.role_names = ["R1", "R2"] if is_divalent else ["R1", "R2", "R3"]
        self.role_residue = {
            r: (crosslink[r]["chain"], int(crosslink[r]["position"]))
            for r in self.role_names
        }
        if is_divalent:
            pairs = [(("R1", crosslink["R1"]["atom"]), ("R2", crosslink["R2"]["atom"]))]
        else:
            pairs = [
                (("R1", crosslink["R1"]["atom"]), ("R3", crosslink["R3"]["atom31"])),
                (("R2", crosslink["R2"]["atom"]), ("R3", crosslink["R3"]["atom32"])),
            ]
        self.junctions = []
        for (role_x, name_x), (role_y, name_y) in pairs:
            ends = []
            for role, name in ((role_x, name_x), (role_y, name_y)):
                chain, number = self.role_residue[role]
                sid = crosslink[role]["structure_id"]
                key = (chain, number, name)
                if key not in self.index[sid]:
                    raise StericOptimizationError(f"Crosslink atom {key} missing in {sid}")
                ends.append((sid, key, role))
            self.junctions.append(ends)

        frozen = set(frozen_residues)
        self.allow_pivots = allow_pivots
        self.moves: List[_Move] = []
        for role in self.role_names:
            self._add_role_moves(role, frozen)
        if not self.moves:
            raise StericOptimizationError("No stereo-safe moves available for crosslink")
        self._add_neighbour_moves(frozen)
        for move in self.moves:
            for sid in self.COPIES:
                index = self.index[sid]
                move.index[sid] = (
                    index[move.axis[0]],
                    index[move.axis[1]],
                    np.array([index[k] for k in move.moving], dtype=int),
                )

        mobile_keys = sorted({k for m in self.moves for k in m.moving})
        self.mobile = {
            sid: np.array([self.index[sid][k] for k in mobile_keys], dtype=int)
            for sid in self.COPIES
        }
        self._init_chirality()
        self._init_junction_terms()
        self._init_sterics(mobile_keys)

    # -- set-up -------------------------------------------------------------------
    def _translation(self, sid: str) -> np.ndarray:
        """Copies are pure lattice translations of the seed; verify and return it."""
        ca = [i for k, i in self.index[sid].items() if k[2] == "CA"]
        ref = [self.index["initial"][k] for k, i in self.index[sid].items() if k[2] == "CA"]
        delta = self.xyz[sid][ca] - self.xyz["initial"][ref]
        shift = delta.mean(axis=0)
        if np.abs(delta - shift).max() > 0.01:
            raise StericOptimizationError(
                f"{sid} is not a pure translation of the seed structure"
            )
        return shift

    def _neighbour(self, chain: str, number: int, offset: int) -> Optional[int]:
        numbers = self.residues[chain]
        position = numbers.index(number) + offset
        if not 0 <= position < len(numbers) or numbers[position] != number + offset:
            return None
        return numbers[position]

    def _residue_keys(self, chain: str, number: int, names=None) -> List[Tuple[str, int, str]]:
        keys = self.residue_keys[(chain, number)]
        return [k for k in keys if names is None or k[2] in names]

    def _add_role_moves(self, role: str, frozen: set) -> None:
        chain, number = self.role_residue[role]
        sid = self.crosslink[role]["structure_id"]
        residue = next(r for r in self.structures[sid][0][chain] if r.id[1] == number)
        template = self.templates.get(residue.resname)
        if template is None:
            raise StericOptimizationError(f"Missing residue template: {residue.resname}")

        # 1) Side-chain torsions about their own (acyclic, sp3) bonds.
        torsions = SidechainTorsions(residue, template)
        for a, b, moving in torsions.rotations:
            names = torsions.names
            self.moves.append(_Move(
                "torsion", role, f"{residue.resname}{number}.{chain} {names[a]}-{names[b]}",
                ((chain, number, names[a]), (chain, number, names[b])),
                [(chain, number, names[i]) for i in moving],
                [(chain, number)],
            ))

        previous = self._neighbour(chain, number, -1)
        following = self._neighbour(chain, number, +1)
        frozen_here = {(chain, n) for n in (previous, number, following) if n is not None}
        if frozen_here & frozen:
            return

        # 2) Backrub: residue i, C/O of i-1 and N/H of i+1 rotate about CA(i-1)-CA(i+1).
        #    Backrubs of the residues up to BACKRUB_NEIGHBOURS away let the flanking
        #    peptides follow, so the N-CA-C change is shared by several residues
        #    instead of piling up at i-1/i+1 (each one is bounded by the tau guard).
        self._add_backrub(role, chain, number, frozen)
        for offset in range(1, BACKRUB_NEIGHBOURS + 1):
            for centre in (number - offset, number + offset):
                self._add_backrub(role, chain, centre, frozen)

        # 3) Pivots about phi/psi of nearby residues, rotating the terminal tail
        #    that contains the crosslinked residue (never the bulk of the helix).
        if not self.allow_pivots:
            return
        numbers = self.residues[chain]
        for pivot in range(number - PIVOT_WINDOW, number + PIVOT_WINDOW + 1):
            if pivot not in numbers:
                continue
            position = numbers.index(pivot)
            side = "C" if pivot <= number else "N"
            tail = numbers[position + 1:] if side == "C" else numbers[:position]
            if len(tail) > MAX_PIVOT_TAIL or any((chain, n) in frozen for n in tail + [pivot]):
                continue
            for angle_type in ("phi", "psi"):
                if angle_type == "phi" and self.resname[(chain, pivot)] in ("PRO", "HYP"):
                    continue  # phi is locked by the pyrrolidine ring
                if angle_type == "phi":
                    axis = ((chain, pivot, "N"), (chain, pivot, "CA"))
                    own = (set(self._residue_keys(chain, pivot)) - set(
                        self._residue_keys(chain, pivot, {"N", "H", "CA"})
                    ) if side == "C" else set(self._residue_keys(chain, pivot, {"H"})))
                else:
                    axis = ((chain, pivot, "CA"), (chain, pivot, "C"))
                    own = (set(self._residue_keys(chain, pivot, {"O", "OXT"}))
                           if side == "C" else set(self._residue_keys(chain, pivot)) - set(
                               self._residue_keys(chain, pivot, {"CA", "C", "O", "OXT"})))
                moving = sorted(own) + [k for n in tail for k in self._residue_keys(chain, n)]
                if not any(k[1] == number for k in moving):
                    continue  # this pivot does not move the crosslinked residue
                neighbours = [n for n in (self._neighbour(chain, pivot, -1), pivot,
                                          self._neighbour(chain, pivot, +1)) if n is not None]
                self.moves.append(_Move(
                    "pivot", role, f"{angle_type} {pivot}.{chain} ({side}-tail {len(tail)})",
                    axis, moving, [(chain, n) for n in neighbours],
                ))

    def _add_backrub(self, role: str, chain: str, centre: int, frozen: set) -> None:
        """Backrub of residue ``centre``: it, the C/O of centre-1 and the N/H of
        centre+1 rotate rigidly about CA(centre-1)-CA(centre+1).

        Not added if centre+1 is a PRO/HYP: its N is also bonded to the ring CD,
        which does not move, so the rotation would stretch the N-CD bond.
        """
        if (chain, centre) not in self.resname:
            return
        previous = self._neighbour(chain, centre, -1)
        following = self._neighbour(chain, centre, +1)
        if previous is None or following is None:
            return
        if {(chain, previous), (chain, centre), (chain, following)} & frozen:
            return
        if self.resname[(chain, following)] in RING_N_RESIDUES:
            return
        moving = (
            self._residue_keys(chain, centre)
            + self._residue_keys(chain, previous, {"C", "O"})
            + self._residue_keys(chain, following, {"N", "H"})
        )
        self.moves.append(_Move(
            "backrub", role, f"backrub {self.resname[(chain, centre)]}{centre}.{chain}",
            ((chain, previous, "CA"), (chain, following, "CA")), moving,
            [(chain, previous), (chain, centre), (chain, following)],
            tau=[(chain, previous), (chain, following)],
        ))

    def _add_neighbour_moves(self, frozen: set) -> None:
        """Torsions of side chains packed against the crosslinked side chains.

        The patch builds the crosslink side chains without regard to their
        neighbours (e.g. the PYD ring can start inside an arginine); letting
        those neighbouring side chains rotate, like the glucosepane closure's
        flexible neighbours, avoids trapping the crosslink.
        """
        roles = {self.role_residue[r] for r in self.role_names}
        probes = []
        for role in self.role_names:
            sid = self.crosslink[role]["structure_id"]
            chain, number = self.role_residue[role]
            probes += [self.xyz[sid][self.index[sid][k]]
                       for k in self.residue_keys[(chain, number)]
                       if k[2] not in BACKBONE_NAMES and not is_hydrogen(k[2])]
        found = set()
        for sid in self.COPIES:
            keys = list(self.index[sid])
            tree = cKDTree(self.xyz[sid])
            for hits in tree.query_ball_point(np.array(probes), NEIGHBOUR_SHELL_A):
                found.update(keys[i][:2] for i in hits if keys[i][2] not in BACKBONE_NAMES)
        for chain, number in sorted(found - roles - frozen):
            resname = self.resname[(chain, number)]
            template = self.templates.get("HIE" if resname == "HIS" else resname)
            if resname in RIGID_NEIGHBOURS or template is None:
                continue
            residue = next(r for r in self.structures["copy1"][0][chain] if r.id[1] == number)
            try:
                torsions = SidechainTorsions(residue, template)
            except StericOptimizationError:
                continue
            for a, b, moving in torsions.rotations:
                names = torsions.names
                self.moves.append(_Move(
                    "torsion", "ENV", f"{resname}{number}.{chain} {names[a]}-{names[b]}",
                    ((chain, number, names[a]), (chain, number, names[b])),
                    [(chain, number, names[i]) for i in moving], [(chain, number)],
                ))

    def _init_chirality(self) -> None:
        """Reference handedness of every stereocentre a move can touch."""
        self.centres = defaultdict(list)  # (chain, number) -> [(keys, sign, floor)]
        residues = {r for m in self.moves for r in m.residues}
        for chain, number in sorted(residues):
            template = self.templates.get(self.resname[(chain, number)])
            if template is None:
                continue
            graph = defaultdict(set)
            for a, b in template["bonds"]:
                graph[a].add(b)
                graph[b].add(a)
            for centre, kind in template["atoms"].items():
                heavy = sorted(n for n in graph[centre]
                               if not is_hydrogen(n) and n[0] not in "-+")
                key = (chain, number, centre)
                if kind != "CT" or len(heavy) != 3 or key not in self.index["copy1"]:
                    continue
                if not all((chain, number, n) in self.index["copy1"] for n in heavy):
                    continue
                keys = [key] + [(chain, number, n) for n in heavy]
                volume = self._volume("copy1", keys)
                # A move may not flip the sign nor flatten the centre below the
                # floor (relative to the start, for centres that start strained).
                floor = min(MIN_CHIRAL_VOLUME, 0.5 * abs(volume))
                self.centres[(chain, number)].append(
                    (keys, math.copysign(1.0, volume), floor))

    def _volume(self, sid: str, keys) -> float:
        x = self.xyz[sid]
        idx = [self.index[sid][k] for k in keys]
        return _signed_volume(x[idx[0]], x[idx[1]], x[idx[2]], x[idx[3]])

    def _init_junction_terms(self) -> None:
        """Ideal geometry at each forming bond from the residue templates."""
        self.angle_terms, self.planarity_terms, self.bond_targets = [], [], []
        self.junction_shell = set()
        for (sid_x, key_x, _), (sid_y, key_y, _) in self.junctions:
            self.bond_targets.append(FORMING_BOND_A.get(
                tuple(sorted((_element(key_x[2]), _element(key_y[2])))), 1.5))
            for (sid, key), (sid_o, key_o) in (((sid_x, key_x), (sid_y, key_y)),
                                               ((sid_y, key_y), (sid_x, key_x))):
                template = self.templates[self.resname[key[:2]]]
                bonded = [b if a == key[2] else a
                          for a, b in template["bonds"] if key[2] in (a, b)]
                neighbours = sorted(
                    n for n in bonded
                    if not is_hydrogen(n) and n[0] not in "-+"
                    and (key[0], key[1], n) in self.index[sid]
                )
                sp3 = template["atoms"][key[2]] not in SP2_TYPES
                for n in neighbours:
                    self.angle_terms.append(
                        ((sid, (key[0], key[1], n)), (sid, key), (sid_o, key_o),
                         111.0 if sp3 else 120.0)
                    )
                    self.junction_shell.add((sid, (key[0], key[1], n)))
                if not sp3 and len(neighbours) == 2:
                    self.planarity_terms.append(
                        ((sid, key), [(sid, (key[0], key[1], n)) for n in neighbours],
                         (sid_o, key_o), self.bond_targets[-1])
                    )
                self.junction_shell.add((sid, key))
        # Reference bond angles at the backrub flank CA atoms: the caller's
        # (pre-optimizer, shared by every stage and attempt) or, for angles it does
        # not give, this model's start structure.
        self.angle_reference, self.angle_start = {}, {}
        given = self._angle_reference_in or {}
        for move in self.moves:
            for key in move.tau:
                start = self._ca_angles("copy1", *key)
                self.angle_start[key] = start
                self.angle_reference[key] = {
                    name: float(given.get(key, {}).get(name, value))
                    for name, value in start.items()}
        self.tau_reference = {k: v["N-CA-C"] for k, v in self.angle_reference.items()}
        self.tau_start = {k: v["N-CA-C"] for k, v in self.angle_start.items()}

    def qc_junction_problems(self, margin_deg: float = 0.5, margin_A: float = 0.01) -> List[str]:
        """Junction metrics outside the post-build QC tolerances (stereo_qc.TOLERANCES),
        narrowed by a small margin; an empty list means the QC will accept them."""
        m = self.metrics()
        low, high = TOLERANCES["forming_A"]
        alow, ahigh = TOLERANCES["junction_angle_deg"]
        problems = [f"forming {d:.2f} A" for d in m["forming_A"]
                    if not low + margin_A <= d <= high - margin_A]
        problems += [f"angle {name} {v:.1f} deg" for name, v, _ in m["angles"]
                     if not alow + margin_deg <= v <= ahigh - margin_deg]
        problems += [f"substituent {v:.1f} deg out of the ring plane" for v in m["out_of_plane_deg"]
                     if v > TOLERANCES["substituent_out_of_plane_deg"] - margin_deg]
        return problems

    def junction_closed(self) -> bool:
        """Forming distances, junction angles and ring-substituent planarity are
        within the (stricter than QC) closure targets."""
        m = self.metrics()
        low, high = JUNCTION_TARGETS["forming_A"]
        alow, ahigh = JUNCTION_TARGETS["junction_angle_deg"]
        return (all(low <= d <= high for d in m["forming_A"])
                and all(alow <= v <= ahigh for _, v, _ in m["angles"])
                and all(v <= JUNCTION_TARGETS["out_of_plane_deg"] for v in m["out_of_plane_deg"]))

    def _tau(self, sid: str, chain: str, number: int) -> float:
        p = [self.xyz[sid][self.index[sid][(chain, number, n)]] for n in ("N", "CA", "C")]
        return _angle_deg(*p)

    def _ca_angles(self, sid: str, chain: str, number: int) -> Dict[str, float]:
        """The stereo_qc.CA_ANGLES of one residue (GLY: N-CA-C only)."""
        cache = self.__dict__.setdefault("_ca_angle_rows", {})
        rows = cache.get((sid, chain, number))
        if rows is None:
            index = self.index[sid]
            rows = cache[(sid, chain, number)] = [
                (name, tuple(index[(chain, number, a)] for a in atoms))
                for name, atoms in CA_ANGLES.items()
                if all((chain, number, a) in index for a in atoms)]
        x = self.xyz[sid]
        return {name: _angle_deg(x[i], x[j], x[k]) for name, (i, j, k) in rows}

    def _init_sterics(self, mobile_keys) -> None:
        """Heavy-atom contact bookkeeping against every crystal-lattice image.

        The two copies are only the crosslink partners; in a fibril or a periodic
        cell the moving atoms also meet the other lattice neighbours. All images
        of the molecule within LATTICE_REACH_A of the moving region are used, in
        the frame of copy1; the images of the moving atoms move with them.
        Labels are integer arrays (image, chain, residue) for speed.
        """
        x = self.xyz["copy1"]
        keys = {i: k for k, i in self.index["copy1"].items()}
        chains = {c: n for n, c in enumerate(sorted(self.residues))}
        heavy = np.array([i for i, k in keys.items() if not is_hydrogen(k[2])])
        mobile_set = set(mobile_keys)
        self.mobile_rows = np.array([i for i in heavy if keys[i] in mobile_set], dtype=int)
        static_rows = np.array([i for i in heavy if keys[i] not in mobile_set], dtype=int)
        vectors = cell_vectors()
        inverse = np.linalg.inv(vectors)
        offsets = {}
        for sid in self.COPIES:
            n = (self.shift[sid] - self.shift["copy1"]) @ inverse
            if np.abs(n - np.rint(n)).max() > 1e-3:
                raise StericOptimizationError("Crosslink copies are not 3HR2 lattice translations")
            offsets[sid] = tuple(int(v) for v in np.rint(n))

        region = x[self.mobile_rows]
        region_tree, molecule = cKDTree(region), cKDTree(x[heavy])
        images = [(0, 0, 0)]
        for n in itertools.product(range(-8, 9), range(-4, 5), range(-7, 8)):
            if n != (0, 0, 0):
                d, _ = molecule.query(region - np.array(n) @ vectors, k=1,
                                      distance_upper_bound=LATTICE_REACH_A)
                if np.isfinite(d).any():
                    images.append(n)
        self.images = images

        # Junction shells: (a in image 0, b in image k) is a junction pair if a is
        # on side X, b on side Y and k = offset(Y) - offset(X), or vice versa.
        self.shell_pairs = defaultdict(set)  # (key_a, key_b) -> allowed image offsets
        for j, ((sid_x, kx, _), (sid_y, ky, _)) in enumerate(self.junctions):
            side_x = {k for s, k in self.junction_shell if s == sid_x and k[:2] == kx[:2]}
            side_y = {k for s, k in self.junction_shell if s == sid_y and k[:2] == ky[:2]}
            delta = tuple(np.subtract(offsets[sid_y], offsets[sid_x]))
            for a in side_x:
                for b in side_y:
                    self.shell_pairs[(a, b)].add(delta)
                    self.shell_pairs[(b, a)].add(tuple(-v for v in delta))
        self.mobile_keys_heavy = [keys[i] for i in self.mobile_rows]
        # Covalent exclusions (1-2, 1-3, 1-4) from the bond graph: intra-residue
        # heavy-atom bonds (< 1.9 A in the start structure) plus peptide C-N.
        graph = defaultdict(set)
        involved = {(k[0], k[1] + d) for k in self.mobile_keys_heavy for d in range(-2, 3)}
        for chain, number in involved:
            names = [k for k in self.residue_keys.get((chain, number), []) if not is_hydrogen(k[2])]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    if np.linalg.norm(x[self.index["copy1"][a]] - x[self.index["copy1"][b]]) < 1.9:
                        graph[a].add(b)
                        graph[b].add(a)
            following = (chain, number + 1, "N")
            if (chain, number, "C") in self.index["copy1"] and following in self.index["copy1"]:
                graph[(chain, number, "C")].add(following)
                graph[following].add((chain, number, "C"))
        self.excluded = {}
        for key in self.mobile_keys_heavy:
            seen, frontier = {key}, {key}
            for _ in range(3):
                frontier = {n for f in frontier for n in graph[f]} - seen
                seen |= frontier
            self.excluded[key] = seen
        shell_keys = {a for a, _ in self.shell_pairs}
        self.mobile_shell_mask = np.array([k in shell_keys for k in self.mobile_keys_heavy], dtype=bool)
        self.mobile_label = np.array([(0, chains[k[0]], k[1]) for k in self.mobile_keys_heavy], dtype=int)

        static_xyz, static_label, static_keys = [], [], []
        mobile_images = []
        for m, n in enumerate(images):
            shift = np.array(n) @ vectors
            points = x[static_rows] + shift
            d, _ = region_tree.query(points, k=1, distance_upper_bound=LATTICE_REACH_A)
            near = np.isfinite(d)
            static_xyz.append(points[near])
            static_label += [(m, chains[keys[i][0]], keys[i][1]) for i in static_rows[near]]
            static_keys += [keys[i] for i in static_rows[near]]
            if n != (0, 0, 0):
                mobile_images.append((m, shift))
        self.static_tree = cKDTree(np.concatenate(static_xyz))
        self.static_label = np.array(static_label, dtype=int)
        self.static_keys = static_keys
        self.mobile_images = mobile_images
        self.image_offset = images
        self.mobile_image_label = np.concatenate(
            [np.column_stack([np.full(len(self.mobile_rows), m), self.mobile_label[:, 1:]])
             for m, _ in mobile_images]) if mobile_images else np.zeros((0, 3), dtype=int)

    # -- state ----------------------------------------------------------------------
    def snapshot(self) -> Dict[str, np.ndarray]:
        return {sid: self.xyz[sid][self.mobile[sid]].copy() for sid in self.COPIES}

    def restore(self, state: Dict[str, np.ndarray]) -> None:
        for sid in self.COPIES:
            self.xyz[sid][self.mobile[sid]] = state[sid]

    def apply(self, move: _Move, angle: float) -> Dict[str, np.ndarray]:
        """Rotate the move's fragment in both copies; return the undo information.

        The rotation is computed once (in copy1) and copy2 receives the same
        coordinates shifted by the exact lattice translation, so rounding noise in
        the input PDBs cannot make the two copies drift apart over many moves.
        """
        undo = {}
        for sid in self.COPIES:
            moving = move.index[sid][2]
            undo[sid] = (moving, self.xyz[sid][moving].copy())
        a, b, moving = move.index["copy1"]
        x = self.xyz["copy1"]
        x[moving] = _rotate(x[moving], x[a], x[b] - x[a], angle)
        self.xyz["copy2"][move.index["copy2"][2]] = (
            x[moving] - self.shift["copy1"] + self.shift["copy2"]
        )
        return undo

    def undo(self, undo: Dict[str, Any]) -> None:
        for sid, (moving, coords) in undo.items():
            self.xyz[sid][moving] = coords

    def stereo_ok(self, move: _Move) -> bool:
        """Every stereocentre the move can touch keeps its handedness, in both copies."""
        for residue in move.residues:
            for keys, sign, floor in self.centres.get(residue, ()):
                for sid in self.COPIES:
                    if self._volume(sid, keys) * sign < floor:
                        return False
        for key in move.tau:
            if self.flank_angle_problems(key):
                return False
        return True

    def flank_angle_problems(self, key: Tuple[str, int]) -> List[str]:
        """Bond angles at CA of one backrub flank residue that leave the QC window
        or change bound (with ANGLE_MARGIN_DEG) from the shared reference."""
        problems = []
        reference = self.angle_reference[key]
        for name, value in self._ca_angles("copy1", *key).items():
            status = classify_ca_angle(value, reference[name], allow_preexisting=True,
                                       margin=ANGLE_MARGIN_DEG, angle=name)
            if status not in ("ok", "preexisting"):
                problems.append(f"{self.resname[key]}{key[1]}.{key[0]} {name} "
                                f"{value:.1f} deg (reference {reference[name]:.1f}): {status}")
        return problems

    def tau_report(self) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
        """{residue: {angle: (reference, start of this model, current)}} for the
        bond angles at the backrub flank CA atoms."""
        report = {}
        for key, reference in sorted(self.angle_reference.items()):
            current = self._ca_angles("copy1", *key)
            report[f"{self.resname[key]}{key[1]}.{key[0]}"] = {
                name: (round(ref, 1), round(self.angle_start[key][name], 1),
                       round(current[name], 1))
                for name, ref in reference.items()}
        return report

    # -- objective --------------------------------------------------------------------
    def point(self, sid: str, key) -> np.ndarray:
        return self.xyz[sid][self.index[sid][key]]

    def forming_distances(self) -> List[float]:
        return [float(np.linalg.norm(self.point(sx, kx) - self.point(sy, ky)))
                for (sx, kx, _), (sy, ky, _) in self.junctions]

    def metrics(self) -> Dict[str, Any]:
        angles = [
            (f"{a[1][2]}-{b[1][2]}-{c[1][2]}",
             _angle_deg(self.point(*a), self.point(*b), self.point(*c)), ideal)
            for a, b, c, ideal in self.angle_terms
        ]
        out_of_plane = []
        for centre, (n1, n2), partner, _ in self.planarity_terms:
            x = self.point(*centre)
            normal = np.cross(self.point(*n1) - x, self.point(*n2) - x)
            bond = self.point(*partner) - x
            sine = abs(np.dot(normal, bond)) / max(
                np.linalg.norm(normal) * np.linalg.norm(bond), 1e-12)
            out_of_plane.append(math.degrees(math.asin(min(1.0, sine))))
        return {"forming_A": self.forming_distances(), "angles": angles,
                "out_of_plane_deg": out_of_plane}

    def score(self) -> float:
        m = self.metrics()
        s = sum(W_FORMING * (d - t) ** 2 for d, t in zip(m["forming_A"], self.bond_targets))
        s += sum(W_ANGLE * (value - ideal) ** 2 for _, value, ideal in m["angles"])
        s += sum(W_PLANAR * value ** 2 for value in m["out_of_plane_deg"])
        # The partner of an aromatic ring atom (PYD C12/C13) belongs on the
        # in-plane exocyclic bisector; this smooth term couples distance, ring
        # angles and planarity.
        for centre, (n1, n2), partner, target in self.planarity_terms:
            x = self.point(*centre)
            u1, u2 = self.point(*n1) - x, self.point(*n2) - x
            outward = -(u1 / np.linalg.norm(u1) + u2 / np.linalg.norm(u2))
            ideal = x + target * outward / np.linalg.norm(outward)
            s += W_IDEAL * float(np.sum((self.point(*partner) - ideal) ** 2))
        for key, reference in self.angle_reference.items():
            for name, value in self._ca_angles("copy1", *key).items():
                s += W_TAU * (value - reference[name]) ** 2
        return s + self.steric_penalty()

    def _contacts(self, rows, la, lb, other_keys, d, limit) -> float:
        """Soft contact penalty for (reference mobile atom, other atom) pairs,
        skipping atoms within three bonds (same image) and atom pairs bonded
        across, or next to, a forming bond."""
        near = (la[:, 0] == lb[:, 0]) & (la[:, 1] == lb[:, 1]) & (np.abs(la[:, 2] - lb[:, 2]) <= 2)
        keep = np.ones(len(d), dtype=bool)
        for p in np.flatnonzero(near):
            if other_keys[p] in self.excluded[self.mobile_keys_heavy[rows[p]]]:
                keep[p] = False
        for p in np.flatnonzero(keep & self.mobile_shell_mask[rows]):
            allowed = self.shell_pairs.get((self.mobile_keys_heavy[rows[p]], other_keys[p]))
            if allowed and self.image_offset[lb[p, 0]] in allowed:
                keep[p] = False
        return _contact(d[keep], limit)

    def steric_penalty(self) -> float:
        points = self.xyz["copy1"][self.mobile_rows]
        tree = cKDTree(points)
        pairs = tree.sparse_distance_matrix(self.static_tree, STATIC_CONTACT_A,
                                            output_type="ndarray")
        penalty = self._contacts(pairs["i"], self.mobile_label[pairs["i"]],
                                 self.static_label[pairs["j"]],
                                 [self.static_keys[j] for j in pairs["j"]],
                                 pairs["v"], STATIC_CONTACT_A)
        inner = tree.query_pairs(max(MOBILE_CONTACT_A, MOBILE_INTER_RESIDUE_CONTACT_A),
                                 output_type="ndarray")
        if len(inner):
            a, b = inner[:, 0], inner[:, 1]
            d = np.linalg.norm(points[a] - points[b], axis=1)
            la, lb = self.mobile_label[a], self.mobile_label[b]
            same = np.all(la == lb, axis=1)
            for mask, limit in ((same, MOBILE_CONTACT_A), (~same, MOBILE_INTER_RESIDUE_CONTACT_A)):
                keep = mask & (d < limit)
                if keep.any():
                    penalty += self._contacts(a[keep], la[keep], lb[keep],
                                              [self.mobile_keys_heavy[j] for j in b[keep]],
                                              d[keep], limit)
        if self.mobile_images:
            images = np.concatenate([points + shift for _, shift in self.mobile_images])
            pairs = tree.sparse_distance_matrix(cKDTree(images), MOBILE_INTER_RESIDUE_CONTACT_A,
                                                output_type="ndarray")
            if len(pairs):
                n = len(self.mobile_rows)
                penalty += self._contacts(pairs["i"], self.mobile_label[pairs["i"]],
                                          self.mobile_image_label[pairs["j"]],
                                          [self.mobile_keys_heavy[j % n] for j in pairs["j"]],
                                          pairs["v"], MOBILE_INTER_RESIDUE_CONTACT_A)
        return float(penalty)

    # -- output -----------------------------------------------------------------------
    def write_back(self) -> None:
        """Copy the optimised atoms into both copies and, by translation, the seed."""
        x1, x2 = self.xyz["copy1"], self.xyz["copy2"]
        seed = x1[self.mobile["copy1"]] - self.shift["copy1"]
        other = x2[self.mobile["copy2"]] - self.shift["copy2"]
        if np.abs(seed - other).max() > 0.01:
            raise StericOptimizationError("Optimised copies diverged from each other")
        for sid in self.COPIES:
            for i in self.mobile[sid]:
                self.atoms[sid][i].coord = self.xyz[sid][i].astype(np.float32)
        keys = [k for k, i in sorted(self.index["copy1"].items(), key=lambda kv: kv[1])]
        for i, xyz in zip(self.mobile["copy1"], seed):
            self.atoms["initial"][self.index["initial"][keys[i]]].coord = xyz.astype(np.float32)


def _contact(distance: np.ndarray, limit: float) -> float:
    """Soft heavy-atom contact penalty, steep below limit - 0.6 A."""
    soft = np.maximum(limit - distance, 0.0)
    hard = np.maximum(limit - 0.6 - distance, 0.0)
    return float(np.sum(10.0 * soft ** 2 + 500.0 * hard ** 2))


def anneal_crosslink(model: StereoSafeCrosslinkModel, rng: random.Random, max_steps: int,
            counts: Counter) -> Tuple[float, float]:
    """Phase 1 (deterministic scan) and Phase 2 (Monte Carlo) on one model.

    Returns (start score, best score); the model is left in its best state.
    """
    current = start = model.score()

    # Phase 1: deterministic coarse scan of every move. A trial is kept only if it
    # improves on the current structure (the old scan started from +inf and so
    # accepted its first trial, a -90 degree flip of R1, unconditionally).
    LOG.debug("Phase 1: coarse scan of %d stereo-safe moves (start score %.2f)",
              len(model.moves), start)
    for _ in range(2):
        for move in model.moves:
            if move.kind == "torsion":
                trials = [math.radians(a) for a in range(30, 360, 30)]
            else:
                trials = [math.radians(a) for a in (-20, -10, 10, 20)]
            for angle in trials:
                undo = model.apply(move, angle)
                score = model.score() if model.stereo_ok(move) else float("inf")
                if score < current - 1e-9:
                    current = score
                    move.net += angle
                    counts[f"scan_{move.kind}"] += 1
                else:
                    model.undo(undo)
    best, best_state = current, model.snapshot()
    for m in model.moves:
        m.best_net = m.net

    # Phase 2: Metropolis Monte Carlo with simulated annealing. Three exploratory
    # runs start independently from the Phase-1 structure; two refinement runs
    # then restart (reheat, at a lower temperature) from the best one.
    LOG.debug("Phase 2: Monte Carlo (%d steps, start score %.2f)", max_steps, current)
    schedule = [(2.0, "scan")] * 3 + [(0.5, "best")] * 2
    steps_per_cycle = max(max_steps // len(schedule), 1)
    final_temperature = 0.02
    by_role = defaultdict(list)
    for move in model.moves:
        by_role[move.role].append(move)
    max_pivot = math.radians(MAX_PIVOT_NET_DEG)
    scan_state, scan_score = best_state, best
    scan_net = {id(m): m.net for m in model.moves}
    for start_temperature, origin in schedule:
        cooling = (final_temperature / start_temperature) ** (1.0 / steps_per_cycle)
        if origin == "scan":
            model.restore(scan_state)
            current, net = scan_score, dict(scan_net)
        else:
            model.restore(best_state)
            current, net = best, {id(m): m.best_net for m in model.moves}
        temperature, last_improvement = start_temperature, 0
        for step in range(steps_per_cycle):
            distances = model.forming_distances()
            if by_role.get("ENV") and rng.random() < 0.25:
                role = "ENV"
            elif len(model.junctions) == 2 and distances[0] > distances[1]:
                role = rng.choice(["R1", "R3", "R3"])
            elif len(model.junctions) == 2:
                role = rng.choice(["R2", "R3", "R3"])
            else:
                role = rng.choice(model.role_names)
            candidates = by_role.get(role) or model.moves
            move = candidates[rng.randrange(len(candidates))]
            scale = max(0.15, math.sqrt(temperature / 2.0))
            sigma = {"torsion": 40.0, "backrub": 6.0, "pivot": 4.0}[move.kind]
            if move.kind == "torsion" and rng.random() < 0.2:
                angle = rng.uniform(-math.pi, math.pi)  # jump to another rotamer
            else:
                angle = math.radians(rng.gauss(0.0, sigma * scale))
            if move.kind == "pivot" and abs(net[id(move)] + angle) > max_pivot:
                counts["rejected_pivot_bound"] += 1
                continue
            undo = model.apply(move, angle)
            if not model.stereo_ok(move):
                model.undo(undo)
                counts["rejected_stereo"] += 1
                continue
            score = model.score()
            delta = score - current
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current = score
                net[id(move)] += angle
                counts[move.kind] += 1
                if score < best - 1e-9:
                    best, best_state, last_improvement = score, model.snapshot(), step
                    for m in model.moves:
                        m.best_net = net[id(m)]
            else:
                model.undo(undo)
            temperature *= cooling
            if step - last_improvement > 2000 and temperature < 0.2:
                break
            if step % 1000 == 0:
                LOG.debug("Step %d: score %.2f (best %.2f), forming %s, T = %.3f",
                          step, current, best, [round(d, 2) for d in distances],
                          temperature)
    model.restore(best_state)
    return start, best
