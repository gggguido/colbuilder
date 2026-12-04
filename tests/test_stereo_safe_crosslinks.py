"""Regression tests for stereochemically safe crosslink building.

Covers the root causes found in the 02/11/2026 stereo audit: D centres created by
the crosslink optimizer, broken peptide bonds after phi/psi moves, the
unconditional Phase-1 acceptance, the missing seed, Hyl C5 built as 5S by the
RLYX patch, and hydrogens placed on top of heavy atoms by aminoacids.hdb.
No MODELLER, Chimera or GROMACS is needed.
"""

import random
import re
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import PDBParser

from colbuilder.core.sequence import optimize_crosslinks as oc
from colbuilder.core.sequence import stereo_qc
from colbuilder.core.sequence.stereo_safe_closure import (
    StereoSafeCrosslinkModel,
    anneal_crosslink,
)
from colbuilder.core.utils.exceptions import SequenceGenerationError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "colbuilder" / "data"
FRAGMENT = Path(__file__).resolve().parent / "data" / "pyd_N1_site_fragment.pdb"
N1 = dict(residue1_type="LY3", residue1_position="9", atom1="CG",
          residue2_type="LY2", residue2_position="5", atom2="CB",
          residue3_type="LYX", residue3_position="944", atom31="C13", atom32="C12")
N1_QC = {"R1": ("C", 9, "CG"), "R2": ("B", 5, "CB"),
         "R3": ("B", 944, "C13"), "R3b": ("B", 944, "C12")}


def load(path):
    return PDBParser(QUIET=True).get_structure("m", str(path))


def structures(copies=("D0", "D5")):
    """Seed plus two lattice translations, as generate_copies.py builds them."""
    vectors = stereo_qc.cell_vectors()
    out = {"initial": load(FRAGMENT)}
    for sid, name in zip(("copy1", "copy2"), copies):
        s = load(FRAGMENT)
        shift = np.array(stereo_qc.COPY_TRANSLATIONS[name], dtype=float) @ vectors
        for atom in s.get_atoms():
            atom.coord = (atom.coord + shift).astype(np.float32)
        out[sid] = s
    return out


def crosslink(structs):
    (match,) = oc.select_best_matching_crosslinks(structs, [N1])
    return match


def coordinates(structure):
    return {(a.get_parent().get_parent().id, a.get_parent().id[1], a.get_id()): a.coord.astype(float)
            for a in structure.get_atoms()}


def bonded_pairs(xyz):
    """Covalent bonds: atom pairs < 1.9 A within one residue, plus peptide C-N.
    (Inter-residue distance alone is not used: the patched PYD ring starts
    1.5 A from an arginine CD, which is a clash, not a bond.)"""
    keys = sorted(xyz)
    points = np.array([xyz[k] for k in keys])
    from scipy.spatial import cKDTree
    pairs = [(keys[i], keys[j]) for i, j in cKDTree(points).query_pairs(1.9)
             if keys[i][:2] == keys[j][:2]]
    pairs += [((c, n, "C"), (c, n + 1, "N")) for c, n, a in keys
              if a == "C" and (c, n + 1, "N") in xyz]
    return pairs


def ca_volumes(xyz):
    out = {}
    for (chain, number, name) in xyz:
        if name == "CA" and all((chain, number, n) in xyz for n in ("N", "C", "CB")):
            p = lambda n: xyz[(chain, number, n)]
            out[(chain, number)] = stereo_qc.signed_volume(p("CA"), p("N"), p("C"), p("CB"))
    return out


def residue_pdb(tmp_path, records, name="t.pdb"):
    lines = []
    for i, (res, chain, number, atom, xyz) in enumerate(records, 1):
        lines.append(f"ATOM  {i:5d} {atom:^4s} {res:>3s} {chain}{number:4d}    "
                     f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {atom[0]}\n")
    path = tmp_path / name
    path.write_text("".join(lines) + "END\n")
    return path


# ---------------------------------------------------------------- input data / libraries

def test_fragment_starts_all_L_and_natural_5R_hydroxylysine():
    report = stereo_qc.analyse(FRAGMENT)
    assert report["chirality"]["D_residues"] == []
    assert report["chirality"]["unnatural_sidechain_centres"] == []
    assert report["peptides"]["broken"] == []


def test_rlyx_patch_builds_hydroxylysine_5R():
    text = (DATA / "sequence/modeller/top_heav_mod.lib").read_text()
    block = text[text.index("PRES RLYX"):text.index("PRES RLXY")]
    ic = [l.split() for l in block.splitlines() if l.startswith("IC CB   CG     CD    OD")]
    assert len(ic) == 1 and float(ic[0][7]) == pytest.approx(60.0)


def test_hdb_hydroxylysine_and_ring_hydrogens_use_bonded_references():
    hdb = (DATA / "topology/amber99sb-star-ildnp.ff/aminoacids.hdb").read_text().splitlines()

    def entries(residue):
        start = next(i for i, l in enumerate(hdb) if l.split()[:1] == [residue])
        return [l.split() for l in hdb[start + 1:start + 1 + int(hdb[start].split()[1])]]

    for residue in ("LYX", "LXY", "LY4", "L44"):
        (hd1,) = [e for e in entries(residue) if e[2] == "HD1"]
        # One H on a stereocentre: type 5 opposite CG/CE/OD, independent of R/S.
        assert hd1[:2] == ["1", "5"] and sorted(hd1[3:]) == ["CD", "CE", "CG", "OD"]
    lyx = {e[2]: e for e in entries("LYX")}
    assert lyx["H10"][3:] == ["C10", "NZ", "C11"]
    ags = {e[2]: e for e in entries("AGS")}
    assert ags["H15"][1] == "5" and set(ags["H15"][4:]) == {"C16", "NZ", "NH2"}
    assert ags["H17"][3:] == ["C17", "NZ", "C18"]
    assert ags["H18"][1] == "5" and ags["H19"][1] == "5"


def test_error_code_and_config_defaults_are_registered():
    from colbuilder.core.utils.config import ColbuilderConfig
    from colbuilder.core.utils.error_codes import SEQUENCE_ERRORS

    assert "SEQ_ERR_005" in SEQUENCE_ERRORS
    cfg = ColbuilderConfig(species="rattus_norvegicus")
    assert cfg.crosslink_optimizer_seed == oc.DEFAULT_OPTIMIZER_SEED
    assert cfg.allow_stereo_qc_failure is False


def test_copy_translations_match_the_chimera_script():
    text = (ROOT / "src/colbuilder/chimera_scripts/generate_copies.py").read_text()
    for name, vector in stereo_qc.COPY_TRANSLATIONS.items():
        match = re.search(rf'"{name}":\s*\(([-\d]+),\s*([-\d]+),\s*([-\d]+)\)', text)
        assert match and tuple(map(int, match.groups())) == vector
    for key, value in zip("abc", stereo_qc.CELL_3HR2[:3]):
        assert re.search(rf'"{key}":\s*{value:.3f}', text)


# ---------------------------------------------------------------- stereo QC

def test_signed_volume_flags_mirrored_ca():
    n, ca, c, cb = (np.array(v) for v in ([1.458, 0, 0], [0, 0, 0], [-0.551, 1.420, 0], [-0.529, -0.774, 1.207]))
    assert stereo_qc.signed_volume(ca, n, c, cb) > 0.5          # L-alanine
    mirror = cb * np.array([1, 1, -1])
    assert stereo_qc.signed_volume(ca, n, c, mirror) < -0.5     # D-alanine


def test_qc_reports_d_centre_and_broken_peptide(tmp_path):
    n, ca, c, cb, o = ([1.458, 0, 0], [0, 0, 0], [-0.551, 1.420, 0], [-0.529, -0.774, 1.207], [-1.2, 1.5, 1.0])
    d_cb = [cb[0], cb[1], -cb[2]]  # CB mirrored through the N-CA-C plane
    shift = np.array([0.0, 6.0, 0.0])  # residue 2 is 5 A away: C(1)-N(2) broken
    records = [("ALA", "A", 1, a, x) for a, x in (("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb))]
    records += [("ALA", "A", 2, a, list(np.array(x) + shift))
                for a, x in (("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", d_cb))]
    report = stereo_qc.analyse(residue_pdb(tmp_path, records))
    assert [d[0] for d in report["chirality"]["D_residues"]] == ["ALA2.A"]
    assert report["peptides"]["broken"], "a 3+ A C-N gap must be reported"
    assert not report["passed"]


def test_qc_flags_hydroxylysine_5S(tmp_path):
    structure = load(FRAGMENT)
    lyx = structure[0]["B"][944]
    cd, cg, ce = (lyx[n].coord.astype(float) for n in ("CD", "CG", "CE"))
    normal = np.cross(cg - cd, ce - cd)
    normal /= np.linalg.norm(normal)
    od = lyx["OD"].coord.astype(float)
    lyx["OD"].coord = (od - 2 * np.dot(od - cd, normal) * normal).astype(np.float32)  # 5R -> 5S
    from Bio.PDB import PDBIO
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(tmp_path / "s.pdb"))
    report = stereo_qc.analyse(tmp_path / "s.pdb")
    assert [u[:2] for u in report["chirality"]["unnatural_sidechain_centres"]] == [["LYX944.B", "Hyl C5 5R"]]


def test_run_stereo_qc_fails_closed_unless_overridden(tmp_path):
    report_path = tmp_path / "qc.json"
    with pytest.raises(SequenceGenerationError) as error:
        stereo_qc.run_stereo_qc(FRAGMENT, [N1_QC], ["D0", "D5"], report_path=report_path)
    assert error.value.detail.error_code == "SEQ_ERR_005"
    assert report_path.exists()  # the report is written before failing
    report = stereo_qc.run_stereo_qc(FRAGMENT, [N1_QC], ["D0", "D5"], allow_failure=True,
                                     report_path=report_path)
    assert not report["passed"]
    assert any("forming distance" in f for f in report["failures"])  # open junction


# ---------------------------------------------------------------- optimizer

def run_closure(seed, steps=300, allow_pivots=False):
    structs = structures()
    xl = crosslink(structs)
    model = StereoSafeCrosslinkModel(structs, xl, allow_pivots=allow_pivots)
    start = model.score()
    _, best = anneal_crosslink(model, random.Random(seed), steps, __import__("collections").Counter())
    model.write_back()
    return structs, model, start, best


def test_closure_preserves_bonds_chirality_and_translation_consistency(tmp_path):
    before = coordinates(structures()["initial"])
    pairs = bonded_pairs(before)
    structs, model, start, best = run_closure(seed=11, allow_pivots=True)
    after = coordinates(structs["initial"])
    assert best <= start
    moved = [k for k in before if np.linalg.norm(after[k] - before[k]) > 0.01]
    assert moved, "the optimizer must move the crosslink"
    # Every covalent (and peptide) bond length is kept: moves are rigid rotations.
    worst = max(abs(np.linalg.norm(after[a] - after[b]) - np.linalg.norm(before[a] - before[b]))
                for a, b in pairs)
    assert worst < 0.01
    v0, v1 = ca_volumes(before), ca_volumes(after)
    assert all(np.sign(v0[k]) == np.sign(v1[k]) and v1[k] > 0.3 for k in v0)
    from Bio.PDB import PDBIO
    io = PDBIO()
    io.set_structure(structs["initial"])
    io.save(str(tmp_path / "closed.pdb"))
    chirality = stereo_qc.analyse(tmp_path / "closed.pdb")["chirality"]
    assert chirality["D_residues"] == [] and chirality["unnatural_sidechain_centres"] == []
    # Both copies remain exact translations of the seed.
    for sid in ("copy1", "copy2"):
        moved_copy = coordinates(structs[sid])
        delta = np.array([moved_copy[k] - after[k] for k in after])
        assert np.abs(delta - delta.mean(axis=0)).max() < 2e-3


def test_closure_is_reproducible_with_a_seed():
    a = coordinates(run_closure(seed=5)[0]["initial"])
    b = coordinates(run_closure(seed=5)[0]["initial"])
    c = coordinates(run_closure(seed=6)[0]["initial"])
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert any(not np.array_equal(a[k], c[k]) for k in a)


def test_phase_one_never_accepts_a_worse_structure():
    structs = structures()
    model = StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False)
    start = model.score()
    _, best = anneal_crosslink(model, random.Random(1), 0, __import__("collections").Counter())
    assert best <= start  # the old scan accepted its first trial from best = +inf


def test_move_set_has_no_rotation_of_cb_about_ca():
    structs = structures()
    model = StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=True)
    for move in model.moves:
        moving = set(move.moving)
        for chain, number, name in moving:
            if name != "CB" or (chain, number, "CA") in moving:
                continue
            # CB moves while CA stays: the axis must be a bond of CA itself (N-CA
            # or CA-C), i.e. a rigid rotation of CB with its N-CA-C neighbour.
            axis = {move.axis[0], move.axis[1]}
            assert axis in ({(chain, number, "N"), (chain, number, "CA")},
                            {(chain, number, "CA"), (chain, number, "C")}), move.label
            other = (chain, number, "C") if "N" in {a[2] for a in axis} else (chain, number, "N")
            assert other in moving, move.label
    kinds = {m.kind for m in model.moves}
    assert {"torsion", "backrub", "pivot"} <= kinds


def test_legacy_backbone_rotation_keeps_peptide_bonds_and_ca():
    structure = load(FRAGMENT)
    before = coordinates(structure)
    oc.rotate_backbone(structure, "C", 9, np.radians(25.0), "psi")
    oc.rotate_backbone(structure, "C", 9, np.radians(-30.0), "phi")
    after = coordinates(structure)
    for number in range(8, 14):
        a, b = ("C", number, "C"), ("C", number + 1, "N")
        assert np.linalg.norm(after[a] - after[b]) == pytest.approx(
            np.linalg.norm(before[a] - before[b]), abs=0.01)
    assert ca_volumes(after)[("C", 9)] > 0.3


def test_legacy_relative_backbone_move_inverts_ca_and_is_not_used():
    # Root cause of the D centres: the old Phase-1 trial rotated R1's side chain,
    # CB included, by -90 degrees about an axis through CA.
    structure = load(FRAGMENT)
    oc.rotate_relative_to_backbone(structure, "C", 9, -np.pi / 2)
    assert ca_volumes(coordinates(structure))[("C", 9)] < 0
    structs = structures()
    model = StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=True)
    assert {m.kind for m in model.moves} <= {"torsion", "backrub", "pivot"}


def test_qc_detects_overlap_with_a_lattice_image(tmp_path):
    # Two residues of different chains; the second sits 0.3 A from the first
    # residue's CA in the neighbouring cell along a (what a swung tail did).
    n, ca, c, cb, o = ([1.458, 0, 0], [0, 0, 0], [-0.551, 1.420, 0], [-0.529, -0.774, 1.207], [-1.2, 1.5, 1.0])
    a_vector = stereo_qc.cell_vectors()[0]
    records = [("ALA", "A", 1, name, x) for name, x in (("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb))]
    records += [("ALA", "B", 1, name, list(np.array(x) + a_vector + [0.3, 0, 0]))
                for name, x in (("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb))]
    report = stereo_qc.analyse(residue_pdb(tmp_path, records))
    assert report["lattice"]["overlaps"] and not report["passed"]
    assert all(abs(v) in (0, 1) for v in report["lattice"]["overlaps"][0][2])


def test_junction_planarity_only_for_trigonal_atoms():
    # AGS NZ (glucosepane amine, type N3) is tetrahedral; PYD C12/C13 (CA) are trigonal.
    assert "N3" not in stereo_qc.SP2_TYPES and "CT" not in stereo_qc.SP2_TYPES
    assert {"CA", "CM", "N*"} <= stereo_qc.SP2_TYPES
