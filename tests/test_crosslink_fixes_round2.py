"""Regression tests for the second round of crosslink-build fixes (03/11/2026).

- N-CA-C (tau) bound of backrub moves: one reference, measured on the structure
  before the optimizer, shared by every stage and attempt (round 1 re-measured it
  per stage, and GLY104.C ended at 80 deg from 103 deg); global N-CA-C check in
  the post-build QC.
- RLXY patch (PYL): natural 5R hydroxylysine, consistent with RLYX.
- Ideal hydrogen positions at crosslink junctions (topology.junction_hydrogens),
  with and without periodic images.
- LZS HE hydrogen-placement entry; the git-ignored test fixture.
- The colbuilder CLI exit status and the marking of structures left by failed runs.
No MODELLER, Chimera or GROMACS is needed.
"""

import collections
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import PDBIO, PDBParser

from colbuilder.core.sequence import optimize_crosslinks as oc
from colbuilder.core.sequence import stereo_qc
from colbuilder.core.sequence import stereo_safe_closure as ssc
from colbuilder.core.topology import junction_hydrogens as jh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "colbuilder" / "data"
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


# ---------------------------------------------------------------- (a) tau reference

def test_classify_tau_window_change_and_preexisting():
    assert stereo_qc.classify_tau(111.0) == "ok"
    assert stereo_qc.classify_tau(90.0) == "outside_window"
    assert stereo_qc.classify_tau(126.0) == "outside_window"
    assert stereo_qc.classify_tau(98.0, reference=114.0) == "changed"      # 16 deg change
    assert stereo_qc.classify_tau(100.0, reference=110.0) == "ok"
    # Round-1 failure: GLY104.C 103.4 -> 79.8 deg.
    assert stereo_qc.classify_tau(79.8, reference=103.4) == "changed"
    # A residue already outside the window in the MODELLER model, not moved.
    assert stereo_qc.classify_tau(93.5, reference=93.0, allow_preexisting=True) == "preexisting"
    assert stereo_qc.classify_tau(93.5, reference=93.0) == "outside_window"
    assert stereo_qc.classify_tau(90.0, reference=93.0, allow_preexisting=True) == "outside_window"


def test_closure_tau_bound_uses_one_reference_across_stages():
    """A second stage (or attempt) must not re-measure the reference: with the
    shared reference the cumulative change stays bounded, without it a second
    model would accept another full MAX_TAU_CHANGE_DEG (the round-1 bug)."""
    structs = structures()
    xl = crosslink(structs)
    reference = oc.backbone_tau_reference(structs["copy1"])
    stage1 = ssc.StereoSafeCrosslinkModel(structs, xl, allow_pivots=False, tau_reference=reference)
    move = backrub(stage1, "LY25.B")
    flank = ("B", 4)  # ASP 4.B, N-terminal flank of the LY2 5.B backrub

    def change(model):
        return model._tau("copy1", *flank) - reference[flank]

    # Rotate in small steps until the flank has moved ~12 deg (inside the bound),
    # in the direction that opens the angle (107 -> 119 deg, inside the window).
    step = math.radians(1.0)
    probe = stage1.apply(move, step)
    if change(stage1) < 0:
        step = -step
    stage1.undo(probe)
    while abs(change(stage1)) < 12.0:
        stage1.apply(move, step)
    assert stage1.stereo_ok(move)
    stage1.write_back()
    direction = math.copysign(1.0, change(stage1))

    shared = ssc.StereoSafeCrosslinkModel(structs, xl, allow_pivots=True, tau_reference=reference)
    fresh = ssc.StereoSafeCrosslinkModel(structs, xl, allow_pivots=True)  # round-1 behaviour
    assert shared.tau_reference[flank] == pytest.approx(reference[flank])
    assert abs(fresh.tau_reference[flank] - reference[flank]) > 11.0
    for model in (shared, fresh):
        m = backrub(model, "LY25.B")
        while abs(model._tau("copy1", *flank) - reference[flank]) < 16.5:
            model.apply(m, step)
        total = model._tau("copy1", *flank) - reference[flank]
        assert direction * total > 0 and abs(total) < 17.5
    low, high = stereo_qc.TOLERANCES["tau_window_deg"]
    assert low < shared._tau("copy1", *flank) < high      # inside the window, but
    assert not shared.stereo_ok(backrub(shared, "LY25.B"))  # 16.5 deg in total: rejected
    assert fresh.stereo_ok(backrub(fresh, "LY25.B"))         # only 4.5 deg "new": accepted


def test_optimize_crosslink_keeps_every_flank_tau_within_bound_over_two_stages():
    structs = structures()
    xl = crosslink(structs)
    before = oc.backbone_tau_reference(structs["initial"])
    original = ssc.StereoSafeCrosslinkModel.junction_closed
    ssc.StereoSafeCrosslinkModel.junction_closed = lambda self: False  # force stage 2
    try:
        # Both stages write back; a short run may or may not close the junction
        # (if not, the optimizer refuses the result so that CrosslinkOptimizer retries).
        try:
            oc.optimize_crosslink(structs, xl, oc.TransformationTracker(), max_steps=400,
                                  rng=random.Random(3), tau_reference=before)
        except oc.StericOptimizationError as error:
            assert "outside the QC tolerances after stage 2" in str(error)
    finally:
        ssc.StereoSafeCrosslinkModel.junction_closed = original
    after = oc.backbone_tau_reference(structs["initial"])
    low, high = stereo_qc.TOLERANCES["tau_window_deg"]
    for key, tau in after.items():
        assert abs(tau - before[key]) <= stereo_qc.TOLERANCES["tau_max_change_deg"] + 1e-6, key
        assert low <= tau <= high, key


def test_optimize_crosslink_refuses_a_junction_the_qc_would_reject():
    structs = structures()
    xl = crosslink(structs)
    model = ssc.StereoSafeCrosslinkModel(structs, xl, allow_pivots=False)
    assert any("forming" in p for p in model.qc_junction_problems())  # the fixture is open
    original = oc.anneal_crosslink
    oc.anneal_crosslink = lambda model, rng, steps, counts: (model.score(), model.score())
    try:
        with pytest.raises(oc.StericOptimizationError) as error:
            oc.optimize_crosslink(structs, xl, oc.TransformationTracker(), max_steps=10,
                                  rng=random.Random(1))
        assert "outside the QC tolerances" in str(error.value)
    finally:
        oc.anneal_crosslink = original


def test_backrub_moves_cover_the_flanking_residues():
    structs = structures()
    model = ssc.StereoSafeCrosslinkModel(structs, crosslink(structs), allow_pivots=False)
    centres = {m.label.split()[-1] for m in model.moves if m.kind == "backrub"}
    # LYX 944.B and its neighbours up to BACKRUB_NEIGHBOURS residues away
    expected = {f"{model.resname[('B', n)]}{n}.B"
                for n in range(944 - ssc.BACKRUB_NEIGHBOURS, 944 + ssc.BACKRUB_NEIGHBOURS + 1)}
    assert expected <= centres
    for move in model.moves:
        if move.kind == "backrub":
            (chain, centre), = {k[:2] for k in move.moving if k[2] == "CA"}
            assert move.tau == [(chain, centre - 1), (chain, centre + 1)]


def test_qc_backbone_check_fails_changed_and_outside_tau(tmp_path):
    structure = load(FRAGMENT)
    reference = save(structure, tmp_path / "reference.pdb")
    gly = structure[0]["B"][945]
    n, ca, c = (gly[name].coord.astype(float) for name in ("N", "CA", "C"))
    axis = np.cross(n - ca, c - ca)
    axis /= np.linalg.norm(axis)
    tau = stereo_qc.angle_deg(n, ca, c)
    target = 80.0
    for name in ("C", "O"):  # close the angle to 80 deg by rotating C=O about CA
        gly[name].coord = ssc._rotate(gly[name].coord.astype(float)[None], ca, axis,
                                      math.radians(tau - target))[0].astype(np.float32)
    bent = save(structure, tmp_path / "bent.pdb")
    report = stereo_qc.analyse(bent, reference_pdb=reference)
    assert [r[0] for r in report["backbone"]["changed"]] == ["GLY945.B"]
    assert not report["passed"] and any("N-CA-C changed" in f for f in report["failures"])
    report = stereo_qc.analyse(bent)
    assert [r[0] for r in report["backbone"]["outside_window"]] == ["GLY945.B"]
    # The same angle in the reference (pre-existing) is a warning only when allowed.
    # (Rotating C=O also stretches the GLY945-HIS946 peptide: reported separately.)
    report = stereo_qc.analyse(bent, reference_pdb=bent, allow_preexisting_tau=True)
    assert report["backbone"]["preexisting_outside_window"] and report["warnings"]
    assert not any("N-CA-C" in f for f in report["failures"])
    report = stereo_qc.analyse(bent, reference_pdb=bent, allow_preexisting_tau=False)
    assert any("N-CA-C outside" in f and "GLY945.B" in f for f in report["failures"])


def test_fragment_backbone_angles_pass():
    report = stereo_qc.analyse(FRAGMENT, reference_pdb=FRAGMENT)
    backbone = report["backbone"]
    assert backbone["outside_window"] == [] and backbone["changed"] == []
    assert backbone["max_abs_change_deg"] == 0.0


# ---------------------------------------------------------------- (b) RLXY / (d) LZS

def _patch(text, name):
    start = text.index(f"PRES {name}")
    end = text.index("PRES ", start + 5)
    return text[start:end]


def test_rlxy_patch_builds_hydroxylysine_5R_like_rlyx():
    text = (DATA / "sequence/modeller/top_heav_mod.lib").read_text()
    for name in ("RLYX", "RLXY"):
        ics = [line.split() for line in _patch(text, name).splitlines() if line.startswith("IC ")]
        defining = [ic for ic in ics if ic[4] == "OD"]
        assert len(defining) == 1, (name, defining)  # one consistent IC defines OD
        assert defining[0][1:4] == ["CB", "CG", "CD"]
        assert float(defining[0][7]) == pytest.approx(60.0), name
        assert float(defining[0][8]) == pytest.approx(109.3), name


def test_lzs_he_hydrogens_reference_bonded_atoms():
    hdb = (DATA / "topology/amber99sb-star-ildnp.ff/aminoacids.hdb").read_text().splitlines()
    start = next(i for i, l in enumerate(hdb) if l.split()[:1] == ["LZS"])
    entries = {l.split()[2]: l.split() for l in hdb[start + 1:start + 1 + int(hdb[start].split()[1])]}
    assert entries["HE"][:2] == ["2", "6"] and entries["HE"][3:] == ["CE", "CD", "NZ2"]


def test_fixture_is_not_git_ignored():
    try:
        result = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q",
                                 str(FRAGMENT.relative_to(ROOT))], capture_output=True)
    except (OSError, ValueError):
        return  # no git: nothing to check
    if result.returncode == 128:
        return  # not a git checkout
    assert result.returncode == 1, "tests/data/*.pdb must not be ignored by .gitignore"


# ---------------------------------------------------------------- (c) junction hydrogens

def _ch2_with_partner_on_h():
    """X (C) bonded to A (C) and to the crosslink partner P (C); pdb2gmx-like H:
    HE1 0.4 A from P, HE2 on the far side. Returns xyz, names, bonds, junction."""
    a = np.array([-1.53, 0.0, 0.0])
    x = np.zeros(3)
    p = 1.51 * np.array([math.cos(math.radians(70.5)), math.sin(math.radians(70.5)), 0.0])
    h1 = p + np.array([0.0, 0.0, 0.4])
    h2 = np.array([0.3, -0.5, -0.9])
    other = p + np.array([1.4, 0.2, 0.0])  # a heavy neighbour of P
    xyz = np.array([a, x, h1, h2, p, other])
    names = ["CD", "CE", "HE1", "HE2", "NZ", "C15"]
    bonds = [(0, 1), (1, 2), (1, 3), (4, 5)]
    return xyz, names, bonds, [(1, 4)]


def test_ideal_ch2_hydrogens_from_both_heavy_neighbours():
    xyz, names, bonds, junction = _ch2_with_partner_on_h()
    new, report = jh.reposition_junction_hydrogens(xyz, names, bonds, junction,
                                                   types=["CT", "CT", "H1", "H1", "N3", "CT"])
    x, a, p = new[1], new[0], new[4]
    for h in (new[2], new[3]):
        assert np.linalg.norm(h - x) == pytest.approx(1.09, abs=1e-6)
        assert jh._angle(h, x, a) == pytest.approx(jh._angle(h, x, p), abs=1e-6)
        assert 105.0 < jh._angle(h, x, p) < 112.0
        assert np.linalg.norm(h - p) > 2.0
    assert jh._angle(new[2], x, new[3]) == pytest.approx(jh.TETRAHEDRAL_DEG, abs=1e-6)
    assert np.allclose(np.delete(new, [2, 3], axis=0), np.delete(xyz, [2, 3], axis=0))
    (entry,) = report
    assert entry["geometry"] == "tetrahedral" and len(entry["moved"]) == 2
    assert min(m["d_partner_before_A"] for m in entry["moved"]) < 0.5
    contacts = jh.junction_hydrogen_contacts(xyz, names, [0, 0, 0, 0, 1, 1], bonds, junction)
    assert contacts and contacts[0]["heavy"].endswith("NZ")
    assert jh.junction_hydrogen_contacts(new, names, [0, 0, 0, 0, 1, 1], bonds, junction) == []


def test_junction_hydrogens_with_periodic_partner():
    xyz, names, bonds, junction = _ch2_with_partner_on_h()
    reference, _ = jh.reposition_junction_hydrogens(xyz, names, bonds, junction)
    box = np.array([[30.0, 0.0, 0.0], [-8.0, 26.0, 0.0], [5.0, -4.0, 60.0]])
    wrapped = xyz.copy()
    wrapped[4:] += box[0] - box[2]  # partner residue in another periodic image
    new, report = jh.reposition_junction_hydrogens(wrapped, names, bonds, junction)
    assert "skipped" in report[0] and np.array_equal(new, wrapped)  # no image function: untouched
    new, report = jh.reposition_junction_hydrogens(wrapped, names, bonds, junction,
                                                   delta=jh.minimum_image(box))
    assert np.allclose(new[2:4], reference[2:4], atol=1e-9)
    assert jh.junction_hydrogen_contacts(new, names, [0, 0, 0, 0, 1, 1], bonds, junction,
                                         delta=jh.minimum_image(box)) == []


def test_minimum_image_is_exact_in_a_skewed_cell():
    box = np.array([[39.97, 0.0, 0.0], [7.24, 25.96, 0.0], [-14.28, -5.79, 675.7]])
    delta = jh.minimum_image(box)
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = rng.normal(scale=40.0, size=3)
        brute = min((d + (np.array(n) - (9, 9, 1)) @ box for n in np.ndindex(19, 19, 3)),
                    key=np.linalg.norm)
        assert np.linalg.norm(delta(d)) == pytest.approx(np.linalg.norm(brute), abs=1e-9)


def test_other_centre_geometries():
    x = np.zeros(3)
    # CH with three heavy neighbours: H opposite their sum.
    heavy = [np.array(v, dtype=float) for v in ([1.5, 0, 0], [-0.5, 1.4, 0], [-0.5, -0.7, 1.2])]
    (h,) = jh.ideal_hydrogen_positions(x, heavy, 1, False, 1.09)
    assert np.dot(h, sum(heavy)) < 0 and np.linalg.norm(h) == pytest.approx(1.09)
    # Trigonal C with two heavy neighbours: in plane, on the external bisector.
    heavy = [np.array([1.4, 0, 0]), np.array([-0.7, 1.21, 0])]
    (h,) = jh.ideal_hydrogen_positions(x, heavy, 1, True, 1.08)
    assert abs(h[2]) < 1e-9 and jh._angle(h, x, heavy[0]) == pytest.approx(jh._angle(h, x, heavy[1]))
    # Amine N (tetrahedral, lone pair) with one H: the side of the current H is kept.
    heavy = [np.array([1.47, 0, 0]), np.array([-0.49, 1.39, 0])]
    (up,) = jh.ideal_hydrogen_positions(x, heavy, 1, False, 1.01, current=[np.array([0, 0, 1.0])])
    (down,) = jh.ideal_hydrogen_positions(x, heavy, 1, False, 1.01, current=[np.array([0, 0, -1.0])])
    assert up[2] > 0 > down[2]


def test_itp_gro_wrapper_detects_junction_and_rewrites_only_hydrogens(tmp_path):
    xyz, names, bonds, junction = _ch2_with_partner_on_h()
    residues = [(1, "LGX"), (1, "LGX"), (1, "LGX"), (1, "LGX"), (2, "AGS"), (2, "AGS")]
    types = ["CT", "CT", "H1", "H1", "N3", "CT"]
    itp = ["[ moleculetype ]", "t 3", "[ atoms ]"]
    for i, (name, (resnr, resname), kind) in enumerate(zip(names, residues, types), 1):
        itp.append(f"{i:6d} {kind:>4s} {resnr:5d} {resname} {name:>4s} {i:5d}  0.0  12.0")
    itp += ["[ bonds ]"] + [f"{a + 1} {b + 1} 1" for a, b in bonds + junction]
    (tmp_path / "t.itp").write_text("\n".join(itp) + "\n")
    gro = ["test", f"{len(names)}"]
    for i, (name, (resnr, resname), p) in enumerate(zip(names, residues, xyz / 10.0), 1):
        gro.append(f"{resnr:5d}{resname:<5s}{name:>5s}{i:5d}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}")
    gro.append("   5.00000   5.00000   5.00000")
    (tmp_path / "t.gro").write_text("\n".join(gro) + "\n")
    atoms, itp_bonds = jh.read_itp(tmp_path / "t.itp")
    assert jh.junction_bonds_from_itp(atoms, itp_bonds) == [(2, 5)]
    before = (tmp_path / "t.gro").read_text().splitlines()
    summary = jh.reposition_junction_hydrogens_in_gro(tmp_path / "t.itp", tmp_path / "t.gro")
    after = (tmp_path / "t.gro").read_text().splitlines()
    assert summary["contacts_before"] and summary["contacts_after"] == []
    changed = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
    assert changed == [4, 5]  # the two HE lines; everything else byte-identical


# ---------------------------------------------------------------- (e) CLI and failed outputs

def test_cli_exit_status_follows_the_run(tmp_path):
    from click.testing import CliRunner
    from colbuilder import colbuilder as cli

    runner = CliRunner()
    original = cli.run_colbuilder
    try:
        for code in (0, 1):
            cli.run_colbuilder = lambda code=code, **kwargs: code
            assert runner.invoke(cli.main, []).exit_code == code
    finally:
        cli.run_colbuilder = original
    # A real run that fails (invalid configuration). The CLI writes its log to
    # <--working_directory>/.tmp (default: the cwd at import), so point it at tmp_path.
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"species: rattus_norvegicus\nsequence_generator: true\n"
                   f"crosslink_optimizer_seed: -5\nworking_directory: {tmp_path}\n")
    result = runner.invoke(cli.main, ["--config_file", str(bad), "--working_directory", str(tmp_path)])
    assert result.exit_code == 1


def test_failed_structure_is_renamed_and_stamped(tmp_path):
    from colbuilder.core.sequence.sequence_generator import mark_failed_output

    pdb = tmp_path / "rattusnorvegicus_N_PYL_C_PYL.pdb"
    pdb.write_text("ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\nEND\n")
    target = mark_failed_output(pdb, "FAILED", "SEQ_ERR_005: Stereochemistry/geometry QC failed")
    assert not pdb.exists() and target.name == "FAILED_rattusnorvegicus_N_PYL_C_PYL.pdb"
    lines = target.read_text().splitlines()
    assert lines[0].startswith("REMARK 999") and "SEQ_ERR_005" in lines[1]
    assert all(len(l) <= 80 for l in lines) and lines[-2].startswith("ATOM")
    assert list(tmp_path.glob("rattusnorvegicus*.pdb")) == []
    assert mark_failed_output(target, "FAILED", "again") is None  # never stamped twice


# ---------------------------------------------------------------- optimizer acceptance vs QC

def test_glucosepane_acceptance_matches_qc_junction_window():
    from colbuilder.core.sequence.steric_optimization import GlucosepaneGeometry

    good = {"forming_A": 1.50, "joining_angles_deg": [108.0, 111.0, 112.0],
            "minimum_nonbonded_A": 2.5, "minimum_14_A": 2.5, "score": 1.0, "ring_penetrations": 0}
    assert GlucosepaneGeometry.acceptable(good)
    # GCP overlap seed 3 (round 2, before this check): C17-NZ-CE 79.9 deg, rejected by the QC.
    assert not GlucosepaneGeometry.acceptable(dict(good, joining_angles_deg=[79.9, 111.0, 112.0]))
    # The forming distance keeps the module's wider acceptance (compressed candidates
    # up to MAX_FORMING_A are exported with warnings); the post-build QC limits it.
    assert GlucosepaneGeometry.acceptable(dict(good, forming_A=3.0))
    low, high = stereo_qc.TOLERANCES["junction_angle_deg"]
    assert not GlucosepaneGeometry.acceptable(dict(good, joining_angles_deg=[high - 0.1]))
