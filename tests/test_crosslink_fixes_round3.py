"""Regression tests for the third round of crosslink-build fixes (03/11/2026).

- A backrub changes all three bond angles at its flanking CA atoms (N-CA-C,
  N-CA-CB, CB-CA-C), not only N-CA-C (tau): round 2 bounded and checked tau only
  and a PYL build kept TYR6.C CB-CA-C at 79 deg (MODELLER 103 deg). The guard and
  the post-build QC now cover all three, against one pre-optimizer reference.
- No backrub moves the N of a PRO/HYP (the ring CD would stay behind).
- The lattice-contact check skips only atoms up to 1-3 across a crosslink
  junction, not every pair of crosslink residues in different images.
- The glucosepane closure refuses forming distances the QC would reject.
- REMARK 999 stamps survive header rewrites; a configuration error no longer
  raises UnboundLocalError in the CLI.
No MODELLER, Chimera or GROMACS is needed.
"""

import math
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import PDBIO, PDBParser

from colbuilder.core.sequence import optimize_crosslinks as oc
from colbuilder.core.sequence import stereo_qc
from colbuilder.core.sequence import stereo_safe_closure as ssc

FRAGMENT = Path(__file__).resolve().parent / "data" / "pyd_N1_site_fragment.pdb"
N1 = dict(residue1_type="LY3", residue1_position="9", atom1="CG",
          residue2_type="LY2", residue2_position="5", atom2="CB",
          residue3_type="LYX", residue3_position="944", atom31="C13", atom32="C12")


def load(path):
    return PDBParser(QUIET=True).get_structure("m", str(path))


def structures(copies=("D0", "D5")):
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


def save(structure, path):
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return path


def backrub(model, label_part):
    return next(m for m in model.moves if m.kind == "backrub" and label_part in m.label)


# ------------------------------------------------- bond angles at backrub flanks

def test_angle_reference_has_all_three_ca_angles():
    reference = oc.backbone_angle_reference(load(FRAGMENT))
    assert set(reference[("B", 4)]) == {"N-CA-C", "N-CA-CB", "CB-CA-C"}  # ASP
    assert set(reference[("B", 6)]) == {"N-CA-C"}                         # GLY
    from_file = oc.backbone_angle_reference(FRAGMENT)
    for key, angles in reference.items():
        for name, value in angles.items():
            assert from_file[key][name] == pytest.approx(value, abs=0.05)
    taus = oc.backbone_tau_reference(FRAGMENT)
    assert taus[("B", 4)] == pytest.approx(reference[("B", 4)]["N-CA-C"], abs=0.05)


def test_backrub_guard_bounds_n_ca_cb_not_only_tau():
    """Backrub of ASP4.B by +30 deg: at its i+1 flank LY2 5.B, N-CA-C changes by
    ~9 deg (the round-2 guard accepted it) but N-CA-CB by ~21 deg (rejected now).
    Same mechanism as PYL_C1 round 2 (GLU8.C N-CA-CB 112 -> 84 deg)."""
    structs = structures()
    reference = oc.backbone_angle_reference(structs["copy1"])
    model = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False,
                                         angle_reference=reference)
    move = backrub(model, "ASP4.B")
    assert move.tau == [("B", 3), ("B", 5)]
    model.apply(move, math.radians(30.0))
    flank = ("B", 5)
    now = model._ca_angles("copy1", *flank)
    tau_change = now["N-CA-C"] - reference[flank]["N-CA-C"]
    cb_change = now["N-CA-CB"] - reference[flank]["N-CA-CB"]
    assert abs(tau_change) < stereo_qc.TOLERANCES["tau_max_change_deg"] - 1.0
    assert abs(cb_change) > stereo_qc.TOLERANCES["ca_angle_max_change_deg"] + 1.0
    # round-2 behaviour: tau alone is fine
    assert stereo_qc.classify_tau(now["N-CA-C"], reference[flank]["N-CA-C"]) == "ok"
    assert not model.stereo_ok(move)
    problems = model.flank_angle_problems(flank)
    assert len(problems) == 1 and "N-CA-CB" in problems[0] and "changed" in problems[0]


def test_backrub_guard_bounds_cb_ca_c_at_the_preceding_flank():
    """Backrub of LYX944.B by +40 deg: LEU943.B (i-1) CB-CA-C +17 deg, tau -11 deg."""
    structs = structures()
    reference = oc.backbone_angle_reference(structs["copy1"])
    model = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False,
                                         angle_reference=reference)
    move = backrub(model, "LYX944.B")
    for _ in range(40):
        model.apply(move, math.radians(1.0))
    flank = ("B", 943)
    now = model._ca_angles("copy1", *flank)
    assert abs(now["N-CA-C"] - reference[flank]["N-CA-C"]) < 14.0
    assert abs(now["N-CA-CB"] - reference[flank]["N-CA-CB"]) < 1e-3  # unchanged at i-1
    assert now["CB-CA-C"] - reference[flank]["CB-CA-C"] > 15.5
    assert not model.stereo_ok(move)
    assert any("CB-CA-C" in p for p in model.flank_angle_problems(flank))


def test_angle_reference_is_shared_across_stages():
    """A second stage built on the moved structure keeps the pre-optimizer
    reference for CB-CA-C/N-CA-CB as well (round 1 lost it for tau): two backrubs
    of LYX944.B by +20 deg, one per stage, move LEU943.B CB-CA-C by +17 deg."""
    structs = structures()
    reference = oc.backbone_angle_reference(structs["copy1"])
    stage1 = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False,
                                          angle_reference=reference)
    move = backrub(stage1, "LYX944.B")
    for _ in range(20):  # LEU943.B CB-CA-C +~8 deg: inside the bound
        stage1.apply(move, math.radians(1.0))
    assert stage1.stereo_ok(move)
    stage1.write_back()
    flank = ("B", 943)
    shared = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=True,
                                          angle_reference=reference)
    fresh = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=True)
    assert shared.angle_reference[flank]["CB-CA-C"] == pytest.approx(reference[flank]["CB-CA-C"])
    assert abs(fresh.angle_reference[flank]["CB-CA-C"] - reference[flank]["CB-CA-C"]) > 6.0
    for model in (shared, fresh):
        m = backrub(model, "LYX944.B")
        for _ in range(20):
            model.apply(m, math.radians(1.0))
    total = shared._ca_angles("copy1", *flank)["CB-CA-C"] - reference[flank]["CB-CA-C"]
    assert total > 15.5
    assert not shared.stereo_ok(backrub(shared, "LYX944.B"))
    assert fresh.stereo_ok(backrub(fresh, "LYX944.B"))  # what a per-stage reference would allow
    # the older tau-only reference still bounds tau, and N-CA-CB/CB-CA-C from the start
    taus = {k: v["N-CA-C"] for k, v in reference.items()}
    legacy = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False,
                                          tau_reference=taus)
    assert legacy.tau_reference[flank] == pytest.approx(taus[flank])


def test_optimize_crosslink_keeps_every_ca_angle_within_bound_over_two_stages():
    structs = structures()
    xl = crosslink(structs)
    before = oc.backbone_angle_reference(structs["initial"])
    original = ssc.StereoSafeCrosslinkModel.junction_closed
    ssc.StereoSafeCrosslinkModel.junction_closed = lambda self: False  # force stage 2
    try:
        try:
            oc.optimize_crosslink(structs, xl, oc.TransformationTracker(), max_steps=400,
                                  rng=random.Random(3), angle_reference=before)
        except oc.StericOptimizationError as error:
            assert "outside the QC tolerances after stage 2" in str(error)
    finally:
        ssc.StereoSafeCrosslinkModel.junction_closed = original
    after = oc.backbone_angle_reference(structs["initial"])
    moved = 0
    for key, angles in after.items():
        for name, value in angles.items():
            change = abs(value - before[key][name])
            moved += change > 1.0
            assert stereo_qc.classify_ca_angle(value, before[key][name], angle=name) == "ok", (
                key, name, value, before[key][name])
            assert change <= 15.0 - ssc.ANGLE_MARGIN_DEG + 1e-6
    assert moved  # the run did move backbone angles


def test_no_backrub_moves_the_n_of_a_proline_or_hydroxyproline(monkeypatch):
    monkeypatch.setattr(ssc, "BACKRUB_NEIGHBOURS", 4)  # LYX944.B +-4 reaches HYP941.B
    structs = structures()
    model = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False)
    centres = {m.label.split()[-1] for m in model.moves if m.kind == "backrub"}
    assert "LEU940.B" not in centres  # its i+1 is HYP941.B
    assert {"HYP941.B", "GLY942.B", "LEU943.B", "LYX944.B", "GLY945.B"} <= centres
    for move in model.moves:
        if move.kind != "backrub":
            continue
        following = move.tau[1]
        assert model.resname[following] not in ("PRO", "HYP"), move.label
        # every atom bonded to a moving N also moves or lies on the rotation axis
        assert not any(k[:2] == following and k[2] == "CD" for k in move.moving)


# ------------------------------------------------- post-build QC: bond angles at CA

def _bend_side_chain(structure, chain, number, degrees):
    """Rotate the side chain (CB and beyond) of one residue about the normal of
    the CB-CA-C plane through CA: changes N-CA-CB and CB-CA-C, not N-CA-C.
    Positive ``degrees`` close CB-CA-C."""
    residue = structure[0][chain][number]
    ca, c, cb = (residue[n].coord.astype(float) for n in ("CA", "C", "CB"))
    axis = np.cross(cb - ca, c - ca)
    for atom in residue:
        if atom.get_id() not in ("N", "CA", "C", "O", "H", "HA"):
            atom.coord = ssc._rotate(atom.coord.astype(float)[None], ca, axis,
                                     math.radians(degrees))[0].astype(np.float32)
    return residue


def test_qc_fails_changed_n_ca_cb_and_cb_ca_c(tmp_path):
    structure = load(FRAGMENT)
    reference = save(structure, tmp_path / "reference.pdb")
    before = stereo_qc.ca_angles_of({a.get_id(): a.coord.astype(float)
                                     for a in structure[0]["C"][8]})
    residue = _bend_side_chain(structure, "C", 8, 20.0)  # GLU8.C: CB towards C
    after = stereo_qc.ca_angles_of({a.get_id(): a.coord.astype(float) for a in residue})
    assert after["N-CA-C"] == pytest.approx(before["N-CA-C"], abs=1e-3)
    assert after["CB-CA-C"] - before["CB-CA-C"] == pytest.approx(-20.0, abs=0.1)
    bent = save(structure, tmp_path / "bent.pdb")
    report = stereo_qc.analyse(bent, reference_pdb=reference)
    changed = {(r[0], r[3]) for r in report["backbone"]["changed"]}
    assert ("GLU8.C", "CB-CA-C") in changed
    assert not any(r[3] == "N-CA-C" for r in report["backbone"]["changed"])
    assert not report["passed"]
    assert any(f.startswith("CB-CA-C changed by more than 15.0 deg") and "GLU8.C" in f
               for f in report["failures"])
    assert report["backbone"]["max_abs_change_by_angle_deg"]["CB-CA-C"] == pytest.approx(20.0, abs=0.1)
    assert report["backbone"]["max_abs_change_deg"] == 0.0  # the tau field keeps its meaning


def test_qc_window_for_n_ca_cb_without_reference(tmp_path):
    structure = load(FRAGMENT)
    residue = _bend_side_chain(structure, "C", 8, -30.0)  # opens CB-CA-C to ~139 deg
    value = stereo_qc.ca_angles_of({a.get_id(): a.coord.astype(float) for a in residue})["CB-CA-C"]
    assert value > stereo_qc.TOLERANCES["ca_angle_window_deg"][1]
    report = stereo_qc.analyse(save(structure, tmp_path / "open.pdb"))
    assert ("GLU8.C", "CB-CA-C") in {(r[0], r[3]) for r in report["backbone"]["outside_window"]}
    assert any(f.startswith("CB-CA-C outside [95.0, 125.0]") for f in report["failures"])
    # The same angle already in the reference: a warning with allow_preexisting_tau only.
    path = save(structure, tmp_path / "open_ref.pdb")
    report = stereo_qc.analyse(path, reference_pdb=path, allow_preexisting_tau=True)
    assert not report["failures"] and any(w.startswith("CB-CA-C outside") for w in report["warnings"])
    report = stereo_qc.analyse(path, reference_pdb=path, allow_preexisting_tau=False)
    assert any(f.startswith("CB-CA-C outside") for f in report["failures"])


def test_check_backbone_angles_accepts_the_older_tau_reference():
    residues = stereo_qc.read_residues(FRAGMENT)
    taus = stereo_qc.backbone_taus(residues)
    out = stereo_qc.check_backbone_angles(residues, taus)
    assert out["changed"] == [] and out["max_abs_change_deg"] == 0.0
    assert set(out["max_abs_change_by_angle_deg"]) == {"N-CA-C"}
    assert set(out["angle_range_deg"]) == {"N-CA-C", "N-CA-CB", "CB-CA-C"}


# ------------------------------------------------- lattice contacts at junctions

def _junction_toy(overlap):
    """LY2 1.A (image 0) bonded through CB to LYX 2.B C12 (image n, 1.45 A); C13 is
    bonded to C12 (1.40 A). With ``overlap`` C13 sits 0.9 A from LY2 CA (a 1-4 pair
    across the junction), otherwise 3.2 A away. Residue B is stored in image 0."""
    n = np.array([-5, 0, -4])
    shift = n @ stereo_qc.cell_vectors()
    ca, cb = np.zeros(3), np.array([1.53, 0.0, 0.0])
    c12 = np.array([1.53, 1.45, 0.0])
    c13 = np.array([0.26, 0.861, 0.03]) if overlap else c12 + np.array([0.0, 1.40, 0.0])
    residues = OrderedDict()
    residues[("A", 1)] = {"name": "LY2", "atoms": {"N": np.array([-0.5, -1.3, 0.3]), "CA": ca,
                                                   "C": np.array([-0.5, 0.5, -1.3]), "CB": cb}}
    residues[("B", 2)] = {"name": "LYX", "atoms": {"C12": c12 - shift, "C13": c13 - shift}}
    return residues, tuple(int(v) for v in n)


def test_lattice_check_skips_only_atoms_near_a_junction():
    residues, n = _junction_toy(overlap=True)
    declared = [(("A", 1, "CB"), ("B", 2, "C12"), n)]
    report = stereo_qc.check_lattice_contacts(residues, junctions=declared)
    listed = {tuple(sorted(c[:2])) for c in report["contacts"]}
    assert ("LY21.A:CB", "LYX2.B:C12") not in listed  # the junction (1-2)
    assert ("LY21.A:CB", "LYX2.B:C13") not in listed  # 1-3 across it
    # C13-CA is 1-4 across the junction and 0.9 A apart: an overlap, no longer skipped
    # (round 2 skipped every pair of crosslink-residue atoms in different images)
    assert ("LY21.A:CA", "LYX2.B:C13") in {tuple(sorted(c[:2])) for c in report["overlaps"]}
    assert [j["source"] for j in report["junctions_excluded"]] == ["declared"]
    # Without declared crosslinks the junction is detected from the catalog atoms.
    report = stereo_qc.check_lattice_contacts(residues)
    (junction,) = report["junctions_excluded"]
    assert sorted(junction["atoms"]) == ["LY21.A:CB", "LYX2.B:C12"]
    assert junction["source"] == "detected" and junction["distance_A"] == pytest.approx(1.45)
    assert ("LY21.A:CA", "LYX2.B:C13") in {tuple(sorted(c[:2])) for c in report["overlaps"]}
    residues, n = _junction_toy(overlap=False)
    assert stereo_qc.check_lattice_contacts(residues)["contacts"] == []


def test_catalog_junction_atoms_cover_the_package_crosslinks():
    atoms = stereo_qc.catalog_junction_atoms()
    for pair in [("LY2", "CB"), ("LY3", "CG"), ("LYX", "C12"), ("LYX", "C13"), ("AGS", "NZ"),
                 ("LGX", "CE"), ("LZS", "NZ1"), ("LZD", "CE"), ("L4Y", "CE"), ("L5Y", "NZ")]:
        assert pair in atoms


def test_junction_records_carry_keys_and_image_offset():
    structs = structures()
    residues = stereo_qc.read_residues(FRAGMENT)
    roles = {"R1": ("C", 9, "CG"), "R2": ("B", 5, "CB"), "R3": ("B", 944, "C13"),
             "R3b": ("B", 944, "C12")}
    out = stereo_qc.check_junctions(residues, [roles], ["D0", "D5"])
    for bond in out["crosslinks"][0]["bonds"]:
        assert len(bond["keys"]) == 2 and bond["image_offset"] in ([-5, 0, -4], [5, 0, 4])
    assert structs  # (fixture loads)


# ------------------------------------------------- glucosepane forming distance

def test_glucosepane_forming_distance_outside_qc_window_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # optimize_structure writes copies into the cwd
    fake = {"R1": {"type": "AGS", "chain": "B", "position": "5", "atom": "CB",
                   "structure_id": "copy1"},
            "R2": {"type": "LGX", "chain": "C", "position": "9", "atom": "CG",
                   "structure_id": "copy2"},
            "R3": {"type": "NONE", "chain": "NONE", "position": "NONE", "atom31": "NONE",
                   "atom32": "NONE", "structure_id": "copy1"}}

    class Geometry:
        def __init__(self, *args, **kwargs):
            self.dimension = 0

        def evaluate(self, x):
            return {"forming_A": 3.0}

        @staticmethod
        def acceptable(result):
            return True  # the module's own acceptance allows up to 5 A

    monkeypatch.setattr(oc, "select_best_matching_crosslinks", lambda s, info: [fake])
    monkeypatch.setattr(oc, "get_distances", lambda s, c: (3.0, 3.0))
    monkeypatch.setattr(oc, "optimize_glucosepane",
                        lambda s, c, seed=None: {"flexible_neighbors": []})
    monkeypatch.setattr(oc, "GlucosepaneGeometry", Geometry)
    with pytest.raises(oc.StericOptimizationError) as error:
        oc.optimize_structure(str(FRAGMENT), str(FRAGMENT), str(FRAGMENT), [{}],
                              str(tmp_path / "out.pdb"), seed=1)
    assert "post-build QC window" in str(error.value)


# ------------------------------------------------- REMARK 999 stamp and CLI

def test_header_rewrite_keeps_the_failure_stamp(tmp_path):
    from colbuilder.core.sequence.sequence_generator import mark_failed_output
    from colbuilder.core.utils.files import update_pdb_header

    pdb = tmp_path / "x+ADD1_Glucosepane.pdb"
    pdb.write_text("REMARK   1 OLD\nCRYST1   39.970   26.950  677.900  89.24  94.59 105.58 P 1"
                   "           1\nATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00"
                   "  0.00           N\nEND\n")
    target = mark_failed_output(pdb, "STEREO_QC_FAILED", "SEQ_ERR_005 QC failed; override set")
    update_pdb_header(target, "REMARK   0 header line")
    lines = target.read_text().splitlines()
    assert lines[0].startswith("REMARK 999 COLBUILDER: DO NOT USE")
    assert lines[1].startswith("REMARK 999") and "SEQ_ERR_005" in lines[1]
    assert lines[2] == "REMARK   0 header line" and lines[3].startswith("CRYST1")
    assert "REMARK   1 OLD" not in lines
    plain = tmp_path / "plain.pdb"
    plain.write_text("REMARK   1 OLD\nATOM      1  N   GLY A   1       0.000   0.000   0.000"
                     "  1.00  0.00           N\nEND\n")
    update_pdb_header(plain, "")
    assert plain.read_text().splitlines()[0].startswith("ATOM")


def test_mutated_workflow_writes_the_header_before_the_qc():
    source = Path(oc.__file__).with_name("sequence_generator.py").read_text()
    body = source[source.index("async def _finalize_output_mutated"):]
    body = body[:body.index("    @property")]
    optimize = body.index("await optimizer.optimize(")
    header = body.index("update_pdb_header(final_output_path", optimize)
    qc = body.index("self._stereo_qc(", optimize)
    assert header < qc
    assert body.count("update_pdb_header(final_output_path") == 2  # optimizer / no-optimizer branch


def test_cli_configuration_error_has_no_unbound_traceback(tmp_path):
    """run_colbuilder had a local "import traceback" in its last except branch,
    which made the name local to the whole function: the configuration-error
    branch then raised UnboundLocalError while logging (verify_round2)."""
    import ast
    import logging

    from click.testing import CliRunner
    from colbuilder import colbuilder as cli

    tree = ast.parse(Path(cli.__file__).read_text())
    function = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "run_colbuilder")
    local_imports = [a.name for n in ast.walk(function) if isinstance(n, ast.Import)
                     for a in n.names]
    assert "traceback" not in local_imports

    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    bad = tmp_path / "bad.yaml"
    bad.write_text(f"species: rattus_norvegicus\nsequence_generator: true\n"
                   f"crosslink_optimizer_seed: -5\nworking_directory: {tmp_path}\n")
    handler = Keep(level=logging.DEBUG)
    original_init = cli.initialize_logging

    def initialize_logging(*args, **kwargs):  # attach to the logger the CLI creates
        logger = original_init(*args, **kwargs)
        logger.addHandler(handler)
        return logger

    cli.initialize_logging = initialize_logging
    try:
        result = CliRunner().invoke(cli.main, ["--config_file", str(bad),
                                               "--working_directory", str(tmp_path)])
    finally:
        cli.initialize_logging = original_init
        for name in list(logging.Logger.manager.loggerDict):
            logging.getLogger(name).removeHandler(handler)
    assert result.exit_code == 1
    text = "\n".join(records) + result.output
    assert "UnboundLocalError" not in text
    assert "Configuration setup failed" in text and "Exception details" in text
