"""Tests for site-restricted lattice growth (``lattice_growth_sites``, 04/12/2026).

The crystal-contacts optimizer adds lattice copies of the triple helix for every
crosslink marker of the master, so the set of triple helices of a fibril depends
on its crosslink chemistry. With ``lattice_growth_sites`` only the markers at
the listed sites may add models; markers at other sites are crosslinked between
models already present.

A small synthetic lattice is used: an orthogonal P1 cell, a "base" divalent
crosslink (L5Y 10.A - L4Y 900.B) that links a model to the copy at (1, 0, 1), and
an "additional" glucosepane-like crosslink (LGX 500.A - AGS 300.C) that links a
model to a lateral copy. No MODELLER, Chimera, PyMOL session or GROMACS is needed.
"""

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from colbuilder.core.geometry import crosslink_mixer as crosslink_mixer_module
from colbuilder.core.geometry import crystal_builder as crystal_builder_module
from colbuilder.core.geometry.connect import Connect
from colbuilder.core.geometry.crosslink import read_crosslink
from colbuilder.core.geometry.crosslink_mixer import CrosslinkMixer
from colbuilder.core.geometry.crystal import Crystal
from colbuilder.core.geometry.crystal_builder import CrystalBuilder
from colbuilder.core.geometry.crystalcontacts import CrystalContacts
from colbuilder.core.geometry.lattice_growth import (
    REFERENCE_PDB_NAME,
    REPORT_NAME,
    grow_lattice_from_sites,
    lattice_fingerprint,
    normalize_sites,
    write_reference_pdb,
    z_shift_margin,
)
from colbuilder.core.geometry.model import Model
from colbuilder.core.geometry.optimize import Optimizer
from colbuilder.core.geometry.system import System
from colbuilder.core.utils.config import ColbuilderConfig
from colbuilder.core.utils.exceptions import ConfigurationError, GeometryGenerationError
from colbuilder.core.utils.files import FileManager

CELL = np.array([40.0, 30.0, 700.0])
CRYST1 = "CRYST1   40.000   30.000  700.000  90.00  90.00  90.00 P 1           1\n"
RAT_CRYST1 = "CRYST1   39.970   26.950  677.900  89.24  94.59 105.58 P 1           2\n"
BASE_SITES = ["10.A", "900.B"]
AGE_SITES = ["500.A", "300.C"]
BASE_VECTOR = (1, 0, 1)
RAW_CELLS = [(0, 0, 0), (1, 0, 1), (-1, 0, -1), (0, 1, 0)]


def atom(serial, name, resname, chain, resid, xyz):
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d} {name:<4} {resname:>3} {chain}{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name.strip()[0]:>2}\n"
    )


def write_master(path, age_vector=None, dz=0.0):
    """Base crosslink along BASE_VECTOR; optional additional crosslink along age_vector."""
    base = np.array(BASE_VECTOR) * CELL
    shift = np.array([0.0, 0.0, dz])
    lines = [
        CRYST1,
        atom(1, " NZ", "L5Y", "A", 10, shift + (0.0, 0.0, 0.0)),
        atom(2, " CA", "GLY", "A", 11, shift + (3.0, 3.0, 3.0)),
        atom(3, " CE", "L4Y", "B", 900, shift + base + (1.0, 0.0, 0.0)),
    ]
    if age_vector is not None:
        age = np.array(age_vector) * CELL
        lines += [
            atom(4, " CE", "LGX", "A", 500, shift + (5.0, 5.0, 300.0)),
            atom(5, " NZ", "AGS", "C", 300, shift + age + (5.0, 6.0, 300.0)),
        ]
    lines.append("END\n")
    Path(path).write_text("".join(lines))
    return Path(path)


def write_contacts(path, cells=RAW_CELLS):
    """Raw crystal contacts in the layout of Chimera's matrixget."""
    text = ""
    for model_id, cell in enumerate(cells):
        t = np.array(cell) * CELL
        text += f"Model {float(model_id)}\n"
        text += f"\t1 0 0 {t[0]}\n\t0 1 0 {t[1]}\n\t0 0 1 {t[2]}\n"
    Path(path).write_text(text)
    return Path(path)


def unrestricted(master, contacts):
    """The lattice stage exactly as the builders run it without lattice_growth_sites."""
    crystal = Crystal(str(master.with_suffix("")))
    crystalcontacts = CrystalContacts(str(contacts.with_suffix("")))
    system = System(crystal=crystal, crystalcontacts=crystalcontacts)
    transformation = crystalcontacts.read_t_matrix()
    for model_id in transformation:
        system.add_model(
            Model(
                id=model_id,
                transformation=transformation[model_id],
                unit_cell=crystal.get_s_matrix(t_matrix=transformation[model_id]),
                pdb_file=crystal.pdb_file,
            )
        )

    def connect_system():
        connect = Connect(system=system, connect_file=None)
        for model_id, group in connect.run_connect(system=system).items():
            system.get_model(model_id=model_id).add_connect(connect=group)
        return connect

    connect = connect_system()
    Optimizer(system=system, solution_space=(1, 1, 1)).run_optimize(
        system=system, connect=connect
    )
    connect_system()
    return system


def restricted(master, contacts, sites, work_dir):
    crystal = Crystal(str(master.with_suffix("")))
    crystalcontacts = CrystalContacts(str(contacts.with_suffix("")))
    return grow_lattice_from_sites(
        crystal=crystal,
        crystalcontacts=crystalcontacts,
        connect_file=None,
        solution_space=(1, 1, 1),
        sites=sites,
        work_dir=work_dir,
    )


def lattice(system):
    """Model ids in order, with unit cell and translation."""
    return [
        (
            float(model_id),
            tuple(int(round(float(x))) for x in system.get_model(model_id).unit_cell),
            tuple(round(float(x), 3) for x in system.get_model(model_id).transformation),
        )
        for model_id in system.get_models()
    ]


def cells(system):
    return {cell for _, cell, _ in lattice(system)}


@pytest.fixture
def inputs(tmp_path):
    return {
        "base": write_master(tmp_path / "base.pdb"),
        "age": write_master(tmp_path / "age.pdb", age_vector=(0, 1, 0)),
        "age_other": write_master(tmp_path / "age_other.pdb", age_vector=(1, 1, 0)),
        "contacts": write_contacts(tmp_path / "contacts.txt"),
    }


def test_normalize_sites_accepts_lists_and_combination_strings():
    assert normalize_sites(None) is None
    assert normalize_sites("") is None
    assert normalize_sites([]) is None
    assert normalize_sites("9.C - 5.B - 944.B") == ["9.C", "5.B", "944.B"]
    assert normalize_sites(["9.C - 5.B - 944.B", "1046.C, 1046.A; 103.C"]) == [
        "9.C", "5.B", "944.B", "1046.C", "1046.A", "103.C",
    ]
    assert normalize_sites(["009.C", "9.C"]) == ["9.C"]
    for bad in ("9C", "C.9", "9.CC", "9.C-5.B"):
        with pytest.raises(ValueError):
            normalize_sites(bad)
    with pytest.raises(ValueError):
        normalize_sites(944)


def test_config_normalizes_and_validates_sites():
    config = ColbuilderConfig(
        species="rattus_norvegicus", lattice_growth_sites="10.A - 900.B"
    )
    assert config.lattice_growth_sites == ["10.A", "900.B"]
    assert ColbuilderConfig(species="rattus_norvegicus").lattice_growth_sites is None
    with pytest.raises(ConfigurationError):
        ColbuilderConfig(species="rattus_norvegicus", lattice_growth_sites="10A")


def test_reference_pdb_keeps_only_markers_at_the_sites(inputs, tmp_path):
    info = write_reference_pdb(inputs["age"], BASE_SITES, tmp_path / "ref.pdb")
    lines = (tmp_path / "ref.pdb").read_text().splitlines()
    assert lines[0] == CRYST1.rstrip("\n")
    assert [line[17:20] for line in lines[1:-1]] == ["L5Y", "L4Y"]
    assert info["markers_per_site"] == {"10.A": ["L5Y:NZ"], "900.B": ["L4Y:CE"]}
    assert info["markers_not_driving_growth"] == {"500.A": ["LGX:CE"], "300.C": ["AGS:NZ"]}


def test_site_without_marker_is_an_error(inputs, tmp_path):
    with pytest.raises(ValueError, match="11.A"):
        write_reference_pdb(inputs["age"], BASE_SITES + ["11.A"], tmp_path / "ref.pdb")
    with pytest.raises(ValueError, match="500.A"):
        write_reference_pdb(inputs["base"], BASE_SITES + ["500.A"], tmp_path / "ref2.pdb")


def test_all_sites_reproduce_the_unrestricted_optimizer(inputs, tmp_path):
    system, _, _ = restricted(
        inputs["age"], inputs["contacts"], BASE_SITES + AGE_SITES, tmp_path / "w"
    )
    assert lattice(system) == lattice(unrestricted(inputs["age"], inputs["contacts"]))


def test_unrestricted_lattice_depends_on_the_additional_crosslink(inputs):
    base = cells(unrestricted(inputs["base"], inputs["contacts"]))
    age = cells(unrestricted(inputs["age"], inputs["contacts"]))
    assert base < age  # the additional crosslink pulls extra models into the lattice


def test_restricted_lattice_is_independent_of_the_additional_crosslink(inputs, tmp_path):
    reference = lattice(unrestricted(inputs["base"], inputs["contacts"]))
    fingerprints = set()
    for name in ("base", "age", "age_other"):
        system, _, report = restricted(
            inputs[name], inputs["contacts"], BASE_SITES, tmp_path / name
        )
        assert lattice(system) == reference
        fingerprints.add(json.dumps(report["lattice_sha256"], sort_keys=True))
        assert report["raw_contacts_sha256"] == hashlib.sha256(
            inputs["contacts"].read_bytes()
        ).hexdigest()
        assert report["models_raw"] == len(RAW_CELLS)
        assert report["models_after_growth"] == len(reference)
        assert (tmp_path / name / REFERENCE_PDB_NAME).is_file()
        assert json.loads((tmp_path / name / REPORT_NAME).read_text()) == report
    assert len(fingerprints) == 1


def test_restricted_lattice_is_populated_with_the_complete_master(inputs, tmp_path):
    system, connect, report = restricted(
        inputs["age"], inputs["contacts"], BASE_SITES, tmp_path / "w"
    )
    by_cell = {cell: model_id for model_id, cell, _ in lattice(system)}
    for model_id in system.get_models():
        resnames = sorted(c.resname for c in system.get_model(model_id).crosslink)
        assert resnames == ["AGS", "L4Y", "L5Y", "LGX"]
        assert system.get_model(model_id).type == "D"
    # the additional crosslink links models that are already in the lattice ...
    assert by_cell[(0, 1, 0)] in system.get_model(by_cell[(0, 0, 0)]).connect
    assert connect.get_connect(
        ref_model=system.get_model(by_cell[(0, 0, 0)]),
        model=system.get_model(by_cell[(0, 1, 0)]),
    )
    # ... and never adds one: (0, -1, 0) would pair the LGX of (0, 0, 0)
    assert (0, -1, 0) not in by_cell
    assert sorted(report["markers_not_driving_growth"]) == ["300.C", "500.A"]
    assert lattice_fingerprint(system) == report["lattice_sha256"]


def test_z_shift_margin(inputs, tmp_path):
    # Orthogonal cell, c = 700 A: the search centre of a marker changes when its
    # z crosses (k + 1/2) * 700 A. The base markers sit at z = 0 and z = 700.
    def margin(master):
        crystal = Crystal(str(master.with_suffix("")))
        return z_shift_margin(crystal, read_crosslink(master))

    assert margin(inputs["base"]) == pytest.approx(350.0)
    assert margin(write_master(tmp_path / "shifted.pdb", dz=349.0)) == pytest.approx(1.0)
    assert z_shift_margin(Crystal(str(inputs["base"].with_suffix(""))), []) is None

    _, _, report = restricted(inputs["age"], inputs["contacts"], BASE_SITES, tmp_path / "w")
    assert report["z_shift_margin_A"] == pytest.approx(350.0)


def test_z_shift_margin_in_a_triclinic_cell(tmp_path):
    # Rat collagen cell. A shift along z also moves the a and b cell coordinates
    # of a marker. The first marker sits 0.01 cell below a rounding boundary of
    # the a axis and on integer b and c, so the a axis sets the margin.
    master = tmp_path / "triclinic.pdb"
    master.write_text(RAT_CRYST1 + "END\n")
    crystal = Crystal(str(master.with_suffix("")))
    cs_matrix = np.asarray(crystal.read_cs_matrix(), dtype=float)
    near_a_boundary = cs_matrix @ np.array([2.49, 1.0, 5.0])
    master.write_text(
        RAT_CRYST1
        + atom(1, " NZ", "L5Y", "A", 10, near_a_boundary)
        + atom(2, " CE", "L4Y", "B", 900, cs_matrix @ np.array([-3.2, 0.25, 1.3]))
        + "END\n"
    )
    markers = read_crosslink(master)
    margin = z_shift_margin(crystal, markers)
    inverse = np.linalg.inv(cs_matrix)
    assert margin == pytest.approx(0.01 / abs(inverse[0, 2]), abs=0.05)
    assert margin < 0.2 / abs(inverse[2, 2])  # well below what the c axis alone allows

    # Defining property, checked with the rounding the optimizer itself uses
    # (Crystal.get_s_matrix of the absolute marker position): the search
    # centres are the same for every shift below the margin and change just
    # above it in one direction.
    def centres(dz):
        return [
            tuple(int(x) for x in crystal.get_s_matrix(
                t_matrix=(m.position + np.array([0.0, 0.0, dz])).tolist()
            ))
            for m in markers
        ]

    assert centres(margin - 0.02) == centres(0.0) == centres(-(margin - 0.02))
    assert centres(margin + 0.02) != centres(0.0) or centres(-(margin + 0.02)) != centres(0.0)


def test_sites_may_be_given_as_one_string(inputs, tmp_path):
    info = write_reference_pdb(inputs["age"], "10.A - 900.B", tmp_path / "ref.pdb")
    assert list(info["markers_per_site"]) == BASE_SITES
    system, _, report = restricted(inputs["age"], inputs["contacts"], "10.A 900.B", tmp_path / "w")
    assert report["lattice_growth_sites"] == BASE_SITES
    assert lattice(system) == lattice(unrestricted(inputs["base"], inputs["contacts"]))


class FakeChimera:
    """Stands in for Chimera's crystalcontacts/matrixget: copies prepared raw contacts."""

    source = None

    def __init__(self, *args, **kwargs):
        pass

    def matrixget(self, pdb=None, contact_distance=0, crystalcontacts=""):
        target = str(crystalcontacts)
        if target.endswith(".txt"):
            target = target[:-4]
        Path(target + ".txt").write_text(Path(FakeChimera.source).read_text())


def build_with_crystal_builder(master, contacts, work_dir, monkeypatch, sites):
    FakeChimera.source = contacts
    monkeypatch.setattr(crystal_builder_module, "Chimera", FakeChimera)
    work_dir.mkdir(exist_ok=True)
    config = ColbuilderConfig(
        species="rattus_norvegicus",
        geometry_generator=True,
        pdb_file=master,
        contact_distance=50,
        fibril_length=335,
        working_directory=work_dir,
        lattice_growth_sites=sites,
    )
    builder = CrystalBuilder(FileManager(config))
    crystal = Crystal(str(master.with_suffix("")))
    return asyncio.run(builder._build_from_contact_distance(crystal, config)), config


def test_crystal_builder_route(inputs, tmp_path, monkeypatch):
    reference = lattice(unrestricted(inputs["base"], inputs["contacts"]))
    default = lattice(unrestricted(inputs["age"], inputs["contacts"]))

    (system, crystalcontacts, connect), _ = build_with_crystal_builder(
        inputs["age"], inputs["contacts"], tmp_path / "restricted", monkeypatch, BASE_SITES
    )
    assert lattice(system) == reference
    assert str(crystalcontacts.crystalcontacts_file).endswith(
        "crystalcontacts_from_colbuilder_opt"
    )
    assert connect.connect_file.name == "connect_from_colbuilder"
    geometry_dir = tmp_path / "restricted" / ".tmp" / "geometry_gen"
    assert (geometry_dir / REPORT_NAME).is_file()
    assert system.crystal.pdb_file == inputs["age"].with_suffix("")

    (system, crystalcontacts, _), _ = build_with_crystal_builder(
        inputs["age"], inputs["contacts"], tmp_path / "default", monkeypatch, None
    )
    assert lattice(system) == default  # without the key nothing changes
    assert not (tmp_path / "default" / ".tmp" / "geometry_gen" / REPORT_NAME).exists()


def test_crystal_builder_route_reports_a_site_without_marker(inputs, tmp_path, monkeypatch):
    with pytest.raises(GeometryGenerationError):
        build_with_crystal_builder(
            inputs["base"], inputs["contacts"], tmp_path / "w", monkeypatch, AGE_SITES
        )


def test_crystal_contacts_file_route(inputs, tmp_path):
    reference = lattice(unrestricted(inputs["base"], inputs["contacts"]))

    def build(name, optimize):
        work_dir = tmp_path / name
        work_dir.mkdir()
        contacts = work_dir / "contacts.txt"
        contacts.write_text(inputs["contacts"].read_text())
        config = ColbuilderConfig(
            species="rattus_norvegicus",
            geometry_generator=True,
            pdb_file=inputs["age"],
            crystalcontacts_file=contacts,
            crystalcontacts_optimize=optimize,
            fibril_length=335,
            working_directory=work_dir,
            lattice_growth_sites=BASE_SITES,
        )
        builder = CrystalBuilder(FileManager(config))
        crystal = Crystal(str(inputs["age"].with_suffix("")))
        system, _, _ = asyncio.run(builder._build_from_crystal_contacts(crystal, config))
        return system

    # the optimizer is requested: it grows the lattice for the listed sites only
    assert lattice(build("optimize", True)) == reference
    # the lattice is taken from the file as it is: the key has nothing to restrict
    assert cells(build("as_is", False)) == set(RAW_CELLS)


def test_mixer_route(inputs, tmp_path, monkeypatch):
    reference = lattice(unrestricted(inputs["base"], inputs["contacts"]))
    default = lattice(unrestricted(inputs["age"], inputs["contacts"]))
    FakeChimera.source = inputs["contacts"]

    for name, sites, expected in (("restricted", BASE_SITES, reference), ("default", None, default)):
        work_dir = tmp_path / name
        work_dir.mkdir()
        master = work_dir / "age.pdb"
        master.write_text(inputs["age"].read_text())
        monkeypatch.chdir(work_dir)
        system, crystalcontacts, _ = CrosslinkMixer()._build_from_contactdistance(
            work_dir,
            str(master.with_suffix("")),
            50,
            (1, 1, 1),
            None,
            FakeChimera(),
            Crystal(str(master.with_suffix(""))),
            lattice_growth_sites=sites,
        )
        assert lattice(system) == expected
        assert crystalcontacts.crystalcontacts_file == "crystalcontacts_from_colbuilder_opt"
        assert (work_dir / REPORT_NAME).is_file() == bool(sites)


def test_a_run_without_the_key_removes_a_stale_report(inputs, tmp_path, monkeypatch):
    # geometry route, same working directory twice: first with the key, then without
    build_with_crystal_builder(
        inputs["age"], inputs["contacts"], tmp_path / "geometry", monkeypatch, BASE_SITES
    )
    geometry_dir = tmp_path / "geometry" / ".tmp" / "geometry_gen"
    assert (geometry_dir / REPORT_NAME).is_file()
    assert (geometry_dir / REFERENCE_PDB_NAME).is_file()
    build_with_crystal_builder(
        inputs["age"], inputs["contacts"], tmp_path / "geometry", monkeypatch, None
    )
    assert not (geometry_dir / REPORT_NAME).exists()
    assert not (geometry_dir / REFERENCE_PDB_NAME).exists()

    # mix route
    work_dir = tmp_path / "mix"
    work_dir.mkdir()
    master = work_dir / "age.pdb"
    master.write_text(inputs["age"].read_text())
    monkeypatch.chdir(work_dir)
    for sites in (BASE_SITES, None):
        CrosslinkMixer()._build_from_contactdistance(
            work_dir, str(master.with_suffix("")), 50, (1, 1, 1), None, FakeChimera(),
            Crystal(str(master.with_suffix(""))), lattice_growth_sites=sites,
        )
        assert (work_dir / REPORT_NAME).is_file() == bool(sites)
        assert (work_dir / REFERENCE_PDB_NAME).is_file() == bool(sites)


class StopBeforeCut(Exception):
    """Raised by the stand-in for Chimera's matrixset: the tests stop before the cut."""


class FakeChimeraStop(FakeChimera):
    def matrixset(self, *args, **kwargs):
        raise StopBeforeCut()


def cells_in_lattice_file(path):
    """Unit cells, in file order, of a crystal-contacts file written by ColBuilder."""
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    out = []
    for index in range(0, len(lines), 4):
        translation = np.array([float(lines[index + k].split()[-1]) for k in (1, 2, 3)])
        out.append(tuple(int(round(x)) for x in translation / CELL))
    return out


def test_build_passes_the_key_to_the_lattice_stage(inputs, tmp_path, monkeypatch):
    # CrystalBuilder.build() as ColBuilder runs it, stopped at the cut.
    FakeChimera.source = inputs["contacts"]
    monkeypatch.setattr(crystal_builder_module, "Chimera", FakeChimeraStop)
    work_dir = tmp_path / "build"
    work_dir.mkdir()
    master = work_dir / "age.pdb"
    master.write_text(inputs["age"].read_text())
    config = ColbuilderConfig(
        species="rattus_norvegicus",
        geometry_generator=True,
        pdb_file=master,
        contact_distance=50,
        fibril_length=335,
        working_directory=work_dir,
        lattice_growth_sites=BASE_SITES,
    )
    with pytest.raises(GeometryGenerationError) as error:
        asyncio.run(CrystalBuilder(FileManager(config)).build(config))
    assert isinstance(error.value.original_error, StopBeforeCut)

    written = work_dir / ".tmp" / "geometry_gen" / "crystalcontacts_from_colbuilder_opt.txt"
    # build() has translated the master in place: the references use that file
    expected, _, _ = restricted(master, inputs["contacts"], BASE_SITES, tmp_path / "ref")
    assert cells_in_lattice_file(written) == [cell for _, cell, _ in lattice(expected)]
    assert set(cells_in_lattice_file(written)) < cells(unrestricted(master, inputs["contacts"]))


def test_mix_passes_the_key_to_the_lattice_stage(inputs, tmp_path, monkeypatch):
    # CrosslinkMixer.mix() as ColBuilder runs it in mixing-only mode, stopped at the cut.
    FakeChimera.source = inputs["contacts"]
    monkeypatch.setattr(crosslink_mixer_module, "Chimera", FakeChimeraStop)
    work_dir = tmp_path / "mix"
    work_dir.mkdir()
    files = []
    for name in ("first.pdb", "second.pdb"):
        files.append(work_dir / name)
        files[-1].write_text(inputs["age"].read_text())
    config = ColbuilderConfig(
        species="rattus_norvegicus",
        mix_bool=True,
        ratio_mix="A:50 B:50",
        files_mix=files,
        contact_distance=50,
        fibril_length=335,
        working_directory=work_dir,
        lattice_growth_sites=BASE_SITES,
    )
    with pytest.raises(StopBeforeCut):
        asyncio.run(CrosslinkMixer().mix(None, config, work_dir))

    written = work_dir / "crystalcontacts_from_colbuilder_opt.txt"
    # mix() has translated the first master in place: the references use that file
    expected, _, _ = restricted(files[0], inputs["contacts"], BASE_SITES, tmp_path / "ref")
    assert cells_in_lattice_file(written) == [cell for _, cell, _ in lattice(expected)]
    assert set(cells_in_lattice_file(written)) < cells(unrestricted(files[0], inputs["contacts"]))
