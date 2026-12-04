# Copyright (c) 2024, Colbuilder Development Team
# Distributed under the terms of the Apache License 2.0
"""
Site-restricted lattice growth (``lattice_growth_sites``).

Why
---
The crystal-contacts optimizer (``optimize.py``) adds lattice copies of the
triple helix wherever a crosslink marker of the current models has its partner
on a lattice site that is not part of the system yet. Every marker of the
master drives this growth, so the set of triple helices of a fibril depends on
its crosslink chemistry: an additional crosslink that connects two molecules
which the base network does not connect (a new lattice vector) pulls extra
helices into the system. After the fibril is cut to length, some of them
survive as short capped pieces that no longer carry the crosslink they were
added for.

What
----
With ``lattice_growth_sites`` the lattice is grown for the listed crosslink
sites only (``<resid>.<chain>``, e.g. the enzymatic N- and C-terminal sites):

1. a *reference* PDB is written from the (already translated) master. It holds
   the CRYST1 record and the residues at the listed sites, nothing else;
2. the unchanged optimizer runs on a reference system built from that PDB and
   from the same raw crystal contacts. It therefore sees the markers at the
   listed sites only;
3. the resulting lattice (model ids, unit cells, translations, in the same
   order) is populated with the complete master, and connectivity is computed
   with all markers.

Crosslinks at any other site are then formed only between models that are
already part of the lattice. A marker whose partner site is not in the lattice
stays unpaired and is handled by the existing unpaired-marker detection, like
any marker at the fibril boundary.

If the listed sites cover every marker of the master, the result is identical
to the unrestricted optimizer. The optimizer, the connectivity criterion and
the fibril cut are not modified.

What the lattice still depends on
---------------------------------
Three inputs decide the grown lattice: the raw crystal contacts, the markers at
the listed sites, and the position of the master along z.

* The raw contacts are computed by Chimera on the complete master, so an atom
  of an additional crosslink that lies right at ``contact_distance`` could add
  or drop a raw copy.
* The builders place the master at a z that depends on all its atoms, and one
  step of the optimizer uses absolute positions (see ``z_shift_margin``).

Masters that share the backbone and the markers at the listed sites normally
agree on all three, and then they get the same lattice whatever else they
carry. The report written next to the reference PDB records the evidence:
``raw_contacts_sha256``, ``lattice_sha256`` and ``z_shift_margin_A``. Builds
that must share the lattice should be compared on the first two.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from colbuilder.core.geometry import crosslink as crosslink_module
from colbuilder.core.geometry.connect import Connect
from colbuilder.core.geometry.crystal import Crystal
from colbuilder.core.geometry.model import Model
from colbuilder.core.geometry.optimize import Optimizer
from colbuilder.core.geometry.system import System
from colbuilder.core.utils.logger import setup_logger

LOG = setup_logger(__name__)

SiteKey = Tuple[str, str]  # (residue number, chain id)

REFERENCE_PDB_NAME = "lattice_growth_reference.pdb"
REPORT_NAME = "lattice_growth_report.json"
# Warn if a shift of the master along z below this value (Angstrom) could change
# the lattice growth (see z_shift_margin). Masters that differ only by additional
# crosslinks are placed within about 1 A of each other along z.
Z_SHIFT_WARNING = 2.0

_SITE_PATTERN = re.compile(r"^(-?\d+)\.([A-Za-z0-9])$")
_COORD_RECORDS = ("ATOM  ", "HETATM")


def normalize_sites(value: Union[None, str, Sequence[Any]]) -> Optional[List[str]]:
    """
    Normalize a user-supplied site list to unique ``<resid>.<chain>`` strings.

    Accepts a list (``["9.C", "5.B"]``) or one string in which the sites are
    separated by blanks, commas, semicolons or `` - `` (``"9.C - 5.B - 944.B"``,
    the notation of the crosslink combinations). Returns ``None`` for an empty
    value. Raises ``ValueError`` for a malformed site.
    """
    if value is None:
        return None
    if isinstance(value, str):
        tokens = [value]
    elif isinstance(value, (list, tuple)):
        tokens = [str(item) for item in value]
    else:
        raise ValueError(
            f"lattice_growth_sites must be a string or a list, got {type(value).__name__}"
        )

    sites: List[str] = []
    for token in tokens:
        for part in re.split(r"[,;\s]+", token.strip()):
            if not part or part == "-":  # "-" is the separator of "9.C - 5.B"
                continue
            match = _SITE_PATTERN.match(part)
            if not match:
                raise ValueError(
                    f"Invalid lattice growth site {part!r}: expected <resid>.<chain>, e.g. 944.B"
                )
            site = f"{int(match.group(1))}.{match.group(2)}"
            if site not in sites:
                sites.append(site)
    return sites or None


def _site_list(sites: Union[str, Sequence[str]]) -> List[str]:
    """Normalized, non-empty site list from one string or from a sequence."""
    normalized = normalize_sites(sites if isinstance(sites, str) else list(sites))
    if not normalized:
        raise ValueError("lattice_growth_sites is empty")
    return normalized


def _site_keys(sites: Union[str, Sequence[str]]) -> List[SiteKey]:
    return [tuple(site.split(".")) for site in _site_list(sites)]  # type: ignore[misc]


def remove_stale_outputs(work_dir: Union[str, Path]) -> None:
    """
    Remove the reference PDB and the report of an earlier run from ``work_dir``.

    Called before a site-restricted growth and by the builders when the lattice
    is grown without ``lattice_growth_sites``, so that a report left behind by
    an earlier run in the same directory cannot be taken for this run's.
    """
    for name in (REFERENCE_PDB_NAME, REPORT_NAME):
        try:
            (Path(work_dir) / name).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            LOG.warning(f"Could not remove stale {name}: {exc}")


def _file_sha256(path: Union[str, Path]) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _marker_signature(marker: Any) -> Tuple[str, str, str, str, Tuple[float, ...]]:
    return (
        marker.resname,
        str(marker.resid),
        marker.chain,
        getattr(marker, "atom", ""),
        tuple(float(x) for x in marker.position),
    )


def write_reference_pdb(
    master_pdb: Union[str, Path],
    sites: Union[str, Sequence[str]],
    reference_pdb: Union[str, Path],
) -> Dict[str, Any]:
    """
    Write the marker-only reference PDB used to grow the lattice.

    The reference holds the CRYST1 record of the master and the coordinate
    records of the residues at ``sites``. It must be written from the master
    as it is used for the build (after ``Crystal.translate_crystal``) and must
    not be translated again.

    Returns a dictionary with the markers found per site and the markers of
    the master that are not at a listed site. Raises ``ValueError`` if the
    master has no CRYST1 record or if a listed site carries no crosslink
    marker: a silently ignored site would change the lattice.
    """
    master_pdb = Path(master_pdb).with_suffix(".pdb")
    reference_pdb = Path(reference_pdb).with_suffix(".pdb")
    keys = _site_keys(sites)
    wanted = set(keys)

    cryst1: Optional[str] = None
    kept: List[str] = []
    with open(master_pdb, "r") as handle:
        for line in handle:
            if cryst1 is None and line.startswith("CRYST1"):
                cryst1 = line if line.endswith("\n") else line + "\n"
            elif line[:6] in _COORD_RECORDS and len(line) >= 54:
                if (line[22:26].strip(), line[21]) in wanted:
                    kept.append(line if line.endswith("\n") else line + "\n")
    if cryst1 is None:
        raise ValueError(f"No CRYST1 record found in {master_pdb}")

    with open(reference_pdb, "w") as handle:
        handle.write(cryst1)
        handle.writelines(kept)
        handle.write("END\n")

    master_markers = crosslink_module.read_crosslink(pdb_file=master_pdb)
    reference_markers = crosslink_module.read_crosslink(pdb_file=reference_pdb)
    expected = [m for m in master_markers if (str(m.resid), m.chain) in wanted]
    if [_marker_signature(m) for m in reference_markers] != [
        _marker_signature(m) for m in expected
    ]:
        raise RuntimeError(
            f"Reference markers in {reference_pdb} do not match the markers of "
            f"{master_pdb} at the lattice growth sites"
        )

    markers_per_site: Dict[str, List[str]] = {f"{r}.{c}": [] for r, c in keys}
    for marker in reference_markers:
        markers_per_site[f"{marker.resid}.{marker.chain}"].append(
            f"{marker.resname}:{getattr(marker, 'atom', '')}"
        )
    missing = [site for site, found in markers_per_site.items() if not found]
    if missing:
        available = sorted(
            {(m.chain, str(m.resid), m.resname) for m in master_markers},
            key=lambda item: (item[0], int(item[1]) if item[1].lstrip("-").isdigit() else 0),
        )
        raise ValueError(
            "lattice_growth_sites without a crosslink marker in "
            f"{master_pdb.name}: {', '.join(missing)}. Sites with a marker: "
            + (", ".join(f"{r}.{c}({n})" for c, r, n in available) or "none")
        )

    other_markers: Dict[str, List[str]] = {}
    for marker in master_markers:
        if (str(marker.resid), marker.chain) not in wanted:
            other_markers.setdefault(f"{marker.resid}.{marker.chain}", []).append(
                f"{marker.resname}:{getattr(marker, 'atom', '')}"
            )

    return {
        "reference_pdb": str(reference_pdb),
        "markers_per_site": markers_per_site,
        "markers_not_driving_growth": other_markers,
    }


def z_shift_margin(crystal: Crystal, markers: Sequence[Any]) -> Optional[float]:
    """
    Smallest shift of the master along z (Angstrom) that could change the growth.

    The connectivity test of the optimizer depends on relative positions only.
    The one step that uses absolute positions is the search for a missing
    partner (``Optimizer._create_complementary_model``): its candidates are
    centred on the unit cell obtained by rounding the marker position. The
    builders place the master at a z that depends on all its atoms (mean z at
    4000 A), so two masters with different additional crosslinks differ by a
    small shift along z. Shifts below the returned value leave every search
    centre, hence the grown lattice, unchanged.
    """
    if not markers:
        return None
    inverse = np.linalg.inv(np.asarray(crystal.read_cs_matrix(), dtype=float))
    margin: Optional[float] = None
    for marker in markers:
        cell = inverse @ np.asarray(marker.position, dtype=float)
        for axis in range(3):
            sensitivity = abs(inverse[axis, 2])
            if sensitivity < 1e-12:
                continue
            to_boundary = abs(cell[axis] - np.floor(cell[axis]) - 0.5) / sensitivity
            margin = to_boundary if margin is None else min(margin, to_boundary)
    return None if margin is None else float(margin)


def _build_system(crystal: Crystal, crystalcontacts: Any) -> System:
    """Build a system from the raw crystal contacts (same steps as the builders)."""
    system = System(crystal=crystal, crystalcontacts=crystalcontacts)
    transformation = system.crystalcontacts.read_t_matrix()
    for model_id in transformation:
        system.add_model(
            model=Model(
                id=model_id,
                transformation=transformation[model_id],
                unit_cell=system.crystal.get_s_matrix(
                    t_matrix=transformation[model_id]
                ),
                pdb_file=crystal.pdb_file,
            )
        )
    return system


def _connect_system(
    system: System, connect_file: Optional[Union[str, Path]]
) -> Connect:
    """Compute and store the model connectivity (same steps as the builders)."""
    connect = Connect(system=system, connect_file=connect_file)
    system_connect = connect.run_connect(system=system)
    for model_id in system_connect:
        system.get_model(model_id=model_id).add_connect(
            connect=system_connect[model_id]
        )
    return connect


def lattice_fingerprint(system: System) -> Dict[str, str]:
    """
    Fingerprints of a lattice.

    ``sites`` depends on the set of unit cells only; ``ids`` also on the model
    ids and their order. Two builds with the same ``ids`` fingerprint have the
    same models at the same lattice sites.
    """
    cells = [
        (float(model_id), tuple(int(round(float(x))) for x in system.get_model(model_id=model_id).unit_cell))
        for model_id in system.get_models()
    ]
    by_site = "\n".join(" ".join(str(x) for x in cell) for cell in sorted(c for _, c in cells))
    by_id = "\n".join(f"{mid:.1f} " + " ".join(str(x) for x in cell) for mid, cell in cells)
    return {
        "sites": hashlib.sha256(by_site.encode()).hexdigest(),
        "ids": hashlib.sha256(by_id.encode()).hexdigest(),
    }


def grow_lattice_from_sites(
    crystal: Crystal,
    crystalcontacts: Any,
    connect_file: Optional[Union[str, Path]],
    solution_space: Sequence[float],
    sites: Union[str, Sequence[str]],
    work_dir: Union[str, Path],
) -> Tuple[System, Connect, Dict[str, Any]]:
    """
    Grow the lattice for the crosslink markers at ``sites`` only.

    Args:
        crystal: Crystal of the master, already translated.
        crystalcontacts: Raw crystal contacts of the master (Chimera output).
        connect_file: Connect file path stored in the returned ``Connect``.
        solution_space: Solution space of the optimizer.
        sites: Crosslink sites (``<resid>.<chain>``) allowed to add models.
        work_dir: Directory for the reference PDB and the report.

    Returns:
        The system on the grown lattice, populated with the complete master
        and connected with all its markers; its ``Connect`` object; a report.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remove_stale_outputs(work_dir)
    normalized = _site_list(sites)

    master_pdb = Path(crystal.pdb_file).with_suffix(".pdb")
    reference_pdb = work_dir / REFERENCE_PDB_NAME
    report = write_reference_pdb(master_pdb, normalized, reference_pdb)

    # The optimizer only ever sees the markers at the listed sites.
    reference_crystal = Crystal(str(reference_pdb.with_suffix("")))
    margin = z_shift_margin(
        reference_crystal, crosslink_module.read_crosslink(pdb_file=reference_pdb)
    )
    raw_contacts_sha256 = _file_sha256(
        Path(str(crystalcontacts.crystalcontacts_file)).with_suffix(".txt")
    )
    reference_system = _build_system(reference_crystal, crystalcontacts)
    models_raw = reference_system.get_size()
    reference_connect = _connect_system(reference_system, None)
    reference_system = Optimizer(
        system=reference_system, solution_space=solution_space
    ).run_optimize(system=reference_system, connect=reference_connect)

    # Same ids, unit cells and translations, in the same order, with the
    # complete master: every marker takes part in the connectivity.
    system = System(crystal=crystal, crystalcontacts=crystalcontacts)
    for model_id in reference_system.get_models():
        reference_model = reference_system.get_model(model_id=model_id)
        system.add_model(
            model=Model(
                id=model_id,
                transformation=list(reference_model.transformation),
                unit_cell=list(reference_model.unit_cell),
                pdb_file=crystal.pdb_file,
            )
        )
    connect = _connect_system(system, connect_file)

    report.update(
        {
            "lattice_growth_sites": normalized,
            "master_pdb": str(master_pdb),
            "raw_contacts_sha256": raw_contacts_sha256,
            "models_raw": models_raw,
            "models_after_growth": system.get_size(),
            "models_added": system.get_size() - models_raw,
            "lattice_sha256": lattice_fingerprint(system),
            "z_shift_margin_A": None if margin is None else round(margin, 3),
        }
    )
    try:
        with open(work_dir / REPORT_NAME, "w") as handle:
            json.dump(report, handle, indent=1)
            handle.write("\n")
    except OSError as exc:  # the report is informative only
        LOG.warning(f"Could not write {REPORT_NAME}: {exc}")

    LOG.info(
        f"Lattice growth restricted to {len(normalized)} site(s) "
        f"({' '.join(normalized)}): {models_raw} -> {system.get_size()} models"
    )
    if report["markers_not_driving_growth"]:
        LOG.info(
            "Markers that do not add models: "
            + " ".join(sorted(report["markers_not_driving_growth"]))
        )
    if margin is not None and margin < Z_SHIFT_WARNING:
        LOG.warning(
            f"The lattice growth is sensitive to the z position of the master: a shift "
            f"of {margin:.2f} A changes the search for missing partners. Compare "
            f"lattice_sha256 in {REPORT_NAME} between builds that must share the lattice."
        )
    return system, connect, report
