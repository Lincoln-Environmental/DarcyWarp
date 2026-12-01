# SPDX-License-Identifier: AGPL-3.0-or-later
"""Import a supported MF6 GWF simulation and run it using DarcyWarp NPF/STO.

FloPy is the input reader, not the solver. All quantities remain in the
original model's consistent length and time units. This initial adapter is
deliberately strict about unsupported physical options.
"""

from dataclasses import asdict, dataclass, is_dataclass, replace
from contextlib import nullcontext
from pathlib import Path
import json
import math
import struct
from tempfile import TemporaryDirectory
import warnings
from time import perf_counter

import numpy as np


class UnsupportedMF6Model(ValueError):
    """An MF6 input requires physics outside the supported import contract."""


def load_mf6_workspace(*, directory):
    """Load FloPy data while preserving native solution-group option ordering.

    MF6 accepts MXITER after an IMS6 record, but FloPy reads it as a
    package. Move that option in a temporary copy of the name file only.

    :param directory: Original workspace containing mfsim.nam.
    :return: Loaded FloPy simulation with external arrays based at the original workspace.
    """
    import flopy

    directory = Path(directory).resolve()
    name = directory / "mfsim.nam"
    original = name.read_text().splitlines(keepends=True)
    normalized = []
    group_start = None
    solution_seen = False
    for line in original:
        fields = line.partition("#")[0].upper().split()
        if fields[:2] == ["BEGIN", "SOLUTIONGROUP"]:
            group_start = len(normalized)
            solution_seen = False
        elif fields[:2] == ["END", "SOLUTIONGROUP"]:
            group_start = None
        elif group_start is not None and fields:
            if fields[0] == "MXITER" and solution_seen:
                normalized.insert(group_start + 1, line)
                continue
            solution_seen |= fields[0].endswith("6")
        normalized.append(line)
    # The Pandas list backend asks for a fully materialized model grid while
    # constructing each package. DarcyWarp consumes structured NumPy records.
    options = dict(strict=True, verbosity_level=0, use_pandas=False)
    if normalized == original:
        simulation = flopy.mf6.MFSimulation.load(sim_ws=directory, **options)
        _validate_loaded_list_series(simulation=simulation)
        return simulation
    warnings.warn("Reading the MF6 solution group through a temporary name file with MXITER before IMS6.",
                  UserWarning, stacklevel=2)
    with TemporaryDirectory(prefix=".darcywarp-mf6-", dir=directory.parent) as temporary:
        staged = Path(temporary)
        (staged / name.name).write_text("".join(normalized))
        for path in directory.iterdir():
            if path != name:
                (staged / path.name).symlink_to(path, target_is_directory=path.is_dir())
        simulation = flopy.mf6.MFSimulation.load(sim_ws=staged, **options)
        simulation.set_sim_path(path=directory)
    _validate_loaded_list_series(simulation=simulation)
    return simulation


def _validate_loaded_list_series(*, simulation):
    """Reject undeclared names in on-disk TS6 boundary lists before numerical translation.

    :param simulation: Loaded workspace with resolved package paths.
    :return: None.
    """
    from DARCY_WARP_PACKAGE.mf6_timeseries import validate_list_rate_names

    for model_name in simulation.model_names:
        model = simulation.get_model(model_name)
        if model.model_type.lower() != "gwf6" or model.get_package("dis") is None:
            continue
        for package in model.packagelist:
            if package.package_type not in {"wel", "rch", "chd", "drn", "ghb", "riv"}:
                continue
            try:
                validate_list_rate_names(package=package)
            except ValueError as error:
                raise UnsupportedMF6Model(str(error)) from error


def _data(package, name, default=None):
    """Read optional FloPy scalar/record data without inventing a default.

    :param package: FloPy package.
    :param name: MFData attribute name.
    :param default: Value for an absent attribute or absent data.
    """
    field = getattr(package, name, None)
    if field is None:
        return default
    value = field.get_data()
    return default if value is None else value


def _present(value):
    """Determine whether an optional keyword or record was provided.

    :param value: FloPy scalar or record value.
    """
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return np.size(value) > 0


def _reject_options(package, *names):
    """Reject populated unsupported package options.

    :param package: FloPy package.
    :param names: MFData attributes corresponding to unsupported options.
    """
    for name in names:
        if _present(_data(package, name)):
            raise UnsupportedMF6Model(
                f"{package.package_type.upper()}: unsupported option {name}"
            )


def _array(package, name, shape, default=None, dtype=float):
    """Expand a FloPy array, including external files and array multipliers.

    :param package: FloPy package.
    :param name: Array attribute.
    :param shape: Required shape.
    :param default: Default when the array was not supplied.
    :param dtype: Output NumPy dtype.
    """
    field = getattr(package, name, None)
    value = None if field is None else field.get_data(apply_mult=True)
    if value is None:
        if default is None:
            raise UnsupportedMF6Model(f"{package.package_type}: missing {name}")
        value = default
    return np.broadcast_to(np.asarray(value, dtype=dtype), shape).copy()


def _spacing(package, name, count):
    """Read a uniform positive structured-grid spacing.

    :param package: FloPy DIS package.
    :param name: DELR or DELC.
    :param count: Number of cells on the axis.
    """
    values = _array(package, name, (count,))
    if not np.isfinite(values).all() or values[0] <= 0 or not np.all(values == values[0]):
        raise UnsupportedMF6Model(f"DIS: {name.upper()} must be uniform and positive")
    return float(values[0])


def _prepare_interfaces(interfaces, active, *, pass_through=None):
    """Provide valid dummy geometry for excluded DIS cells only.

    The native layered solver currently requires every cell, including
    IDOMAIN=0 placeholders, to have positive thickness. Preserve both
    interfaces of every active cell exactly, and modify only unowned
    interfaces in columns with invalid excluded-cell geometry. Never
    alter hydraulic connectivity or manufacture thickness in active cells.

    :param interfaces: Original MF6 interfaces (nlay+1, nrow, ncol).
    :param active: Boolean active-cell mask (nlay, nrow, ncol).
    :param pass_through: Optional excluded-cell vertical pass-through mask.
    :return: Validated solver geometry; original MF6 arrays are untouched.
    """
    z = np.asarray(interfaces, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        thickness = z[:-1] - z[1:]
    bad = ~(np.isfinite(thickness) & (thickness > 0))
    invalid_active = bad & active
    if np.any(invalid_active):
        k, j, i = np.argwhere(invalid_active)[0]
        raise UnsupportedMF6Model(
            f"DIS: {np.count_nonzero(invalid_active)} active cells have invalid "
            f"thickness; first at zero-based ({k}, {j}, {i}), "
            f"top={z[k, j, i]}, bottom={z[k + 1, j, i]}"
        )
    affected = np.any(bad, axis=0)
    if not np.any(affected):
        return z
    z = z.copy()
    # Entirely inactive columns are common in regional models. Vectorise
    # them rather than walking millions of excluded cells in Python.
    empty = affected & ~np.any(active, axis=0)
    if np.any(empty):
        z[:, empty] = -np.arange(z.shape[0], dtype=float)[:, None]
    for j, i in np.argwhere(affected & ~empty):
        column = z[:, j, i]
        live = active[:, j, i]
        # Interface k is immutable when either adjacent cell is active.
        anchored = np.zeros(column.size, dtype=bool)
        anchored[:-1] |= live
        anchored[1:] |= live
        anchors = np.flatnonzero(anchored)
        first, last = int(anchors[0]), int(anchors[-1])
        # Dummy top and bottom extensions, chosen large enough to remain
        # representable even at unusually large finite vertical datums.
        upper_step = max(1.0, abs(column[first]) * 1e-12)
        lower_step = max(1.0, abs(column[last]) * 1e-12)
        column[:first] = column[first] + upper_step * np.arange(first, 0, -1)
        column[last + 1:] = column[last] - lower_step * np.arange(
            1, column.size - last
        )
        for left, right in zip(anchors[:-1], anchors[1:]):
            # An internal inactive gap must have sufficient space between
            # its immutable active interfaces. A zero-width gap cannot be
            # represented by positive-thickness dummy cells without moving
            # an active interface, so reject rather than change the model.
            if column[left] <= column[right]:
                if pass_through is not None:
                    column[left + 1:right] = np.linspace(
                        column[left], column[right], int(right - left + 1))[1:-1]
                    continue
                raise UnsupportedMF6Model(
                    f"DIS: inactive internal gap at row {j}, column {i} "
                    f"between interfaces {left} and {right} cannot be "
                    "represented without moving active-cell elevations"
                )
            if right - left <= 1:
                continue
            column[left + 1:right] = np.linspace(
                column[left], column[right], int(right - left + 1)
            )[1:-1]
    with np.errstate(over="ignore", invalid="ignore"):
        thickness = z[:-1] - z[1:]
    checked = thickness if pass_through is None else thickness[active]
    if not np.isfinite(z).all() or not np.all(np.isfinite(checked) & (checked > 0)):
        raise UnsupportedMF6Model("DIS: excluded-cell dummy geometry is not representable")
    # This invariant is checked explicitly because active elevations define
    # NPF saturation, face conductances and STO volumes.
    if (not np.array_equal(z[:-1][active], interfaces[:-1][active]) or
            not np.array_equal(z[1:][active], interfaces[1:][active])):
        raise RuntimeError("DIS: active-cell geometry changed during import")
    return z


def timestep_lengths(perlen, nstp, tsmult):
    """Reproduce the geometric MF6 TDIS timestep sequence.

    :param perlen: Stress period duration in model time units.
    :param nstp: Number of time steps.
    :param tsmult: Ratio of successive step lengths.
    :return: Positive step lengths summing to the period duration.
    """
    perlen, tsmult = float(perlen), float(tsmult)
    if (not np.isfinite(perlen) or perlen <= 0 or
            not np.isfinite(tsmult) or tsmult <= 0 or int(nstp) != nstp or nstp < 1):
        raise UnsupportedMF6Model("TDIS requires positive PERLEN, NSTP and TSMULT")
    nstp = int(nstp)
    exponent = np.arange(nstp, dtype=float) * math.log(tsmult)
    weights = np.exp(exponent - np.max(exponent))
    lengths = (weights / weights.sum()) * perlen
    lengths[-1] += perlen - math.fsum(lengths)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise UnsupportedMF6Model("TDIS timestep sequence is not representable")
    return lengths


@dataclass
class ImportedModel:
    """Static input fields and FloPy stress-period packages for one GWF model."""

    name: str
    shape: tuple
    dx: float
    dy: float
    interfaces: np.ndarray
    active: np.ndarray
    initial: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    kz: np.ndarray
    cell_type: np.ndarray
    ss: np.ndarray
    sy: np.ndarray
    periods: tuple
    packages: tuple
    length_units: str
    time_units: str
    newton_under_relaxation: bool = False
    time_series: dict | None = None
    pass_through: np.ndarray | None = None


def import_simulation(simulation):
    """Validate and translate a loaded single-model MF6 simulation.

    :param simulation: FloPy MFSimulation.
    :return: ImportedModel with MF6 layer/row/column array ordering unchanged.
    """
    if len(simulation.model_names) != 1:
        raise UnsupportedMF6Model("Exactly one GWF model is supported")
    gwf = simulation.get_model(simulation.model_names[0])
    if not gwf.model_type.lower().startswith("gwf"):
        raise UnsupportedMF6Model("Only groundwater flow (GWF) is supported")
    supported = {"nam", "dis", "ic", "npf", "sto", "chd", "ghb", "wel", "hfb",
                 "rch", "rcha", "drn", "riv", "evt", "evta", "sfr", "sfrtab", "oc", "obs", "ts"}
    packages = tuple(gwf.packagelist)
    unsupported = sorted({p.package_type.lower() for p in packages} - supported)
    if unsupported:
        raise UnsupportedMF6Model(f"Unsupported GWF packages: {', '.join(unsupported)}")
    dis, ic, npf = gwf.get_package("dis"), gwf.get_package("ic"), gwf.get_package("npf")
    if dis is None or ic is None or npf is None:
        raise UnsupportedMF6Model("DIS, IC and NPF are required")
    tdis = simulation.get_package("tdis")
    _reject_options(tdis, "_ats_filerecord")
    _reject_options(npf, "alternative_cell_averaging", "thickstrt", "cvoptions",
                    "perched", "rewet_record", "xt3doptions", "highest_cell_saturation",
                    "dev_no_newton", "dev_omega", "_tvk_filerecord")
    shape = tuple(int(_data(dis, field)) for field in ("nlay", "nrow", "ncol"))
    nz, ny, nx = shape
    dx, dy = _spacing(dis, "delr", nx), _spacing(dis, "delc", ny)
    domain = _array(dis, "idomain", shape, default=1, dtype=int)
    pass_through = domain < 0 if np.any(domain < 0) else None
    active = domain > 0
    if not active.any():
        raise UnsupportedMF6Model("DIS has no active cells")
    top = _array(dis, "top", (ny, nx))
    bottom = _array(dis, "botm", shape)
    interfaces = np.concatenate((top[None], bottom), axis=0)
    interfaces = _prepare_interfaces(interfaces, active, pass_through=pass_through)

    initial = _array(ic, "strt", shape)
    raw_types = _array(npf, "icelltype", shape, dtype=int)
    if np.any(raw_types[active] < 0):
        raise UnsupportedMF6Model("NPF: negative ICELLTYPE is unsupported")
    cell_type = np.where(active & (raw_types > 0), 1, 0)
    newton_options = _data(gwf.name_file, "newtonoptions", default=())
    if cell_type.any() and not _present(newton_options):
        raise UnsupportedMF6Model("Convertible NPF cells require the MF6 NEWTON option")
    newton_under_relaxation = any(
        str(keyword).upper() == "UNDER_RELAXATION" for record in newton_options for keyword in record)
    for name in ("angle1", "angle2", "angle3"):
        if np.any(_array(npf, name, shape, default=0)[active] != 0):
            raise UnsupportedMF6Model(f"NPF: rotated anisotropy ({name}) is unsupported")
    kx = _array(npf, "k", shape)
    ky_ratio = _present(_data(npf, "k22overk"))
    kz_ratio = _present(_data(npf, "k33overk"))
    ky = _array(npf, "k22", shape, default=None if ky_ratio else kx)
    kz = _array(npf, "k33", shape, default=None if kz_ratio else kx)
    if ky_ratio:
        ky *= kx
    if kz_ratio:
        kz *= kx
    for field in (kx, ky, kz):
        if not np.all(np.isfinite(field[active]) & (field[active] > 0)):
            raise UnsupportedMF6Model("NPF requires positive finite active conductivity")
        field[~active] = 1.0
    if not np.all(np.isfinite(initial[active]) & (np.abs(initial[active]) < 1e20)):
        raise UnsupportedMF6Model("IC: active initial heads must be finite physical values")
    initial[~active] = 0.0

    sto = gwf.get_package("sto")
    ss = np.zeros(shape)
    sy = np.zeros(shape)
    if sto is not None:
        _reject_options(sto, "ss_confined_only",
                        "dev_original_specific_storage", "dev_oldstorageformulation",
                        "_tvs_filerecord")
        iconvert = _array(sto, "iconvert", shape, dtype=int)
        if np.any(iconvert[active] < 0) or np.any((iconvert[active] > 0) != cell_type[active]):
            raise UnsupportedMF6Model("STO ICONVERT must match NPF ICELLTYPE")
        ss = _array(sto, "ss", shape)
        if _present(_data(sto, 'storagecoefficient')):
            # MF6 SsCapacity uses area times the supplied storage coefficient.
            ss[active] /= (interfaces[:-1] - interfaces[1:])[active]
        sy = _array(sto, "sy", shape, default=0)
        for field in (ss, sy):
            if not np.all(np.isfinite(field[active]) & (field[active] >= 0)):
                raise UnsupportedMF6Model("STO requires finite nonnegative Ss and Sy")
            field[~active] = 0.0

    periods = []
    transient = sto is not None  # MF6 STO defaults to transient.
    for kper, record in enumerate(tdis.perioddata.get_data()):
        if sto is not None:
            steady_flag = bool(sto.steady_state.get_data(key=kper))
            transient_flag = bool(sto.transient.get_data(key=kper))
            if steady_flag and transient_flag:
                raise UnsupportedMF6Model(f"STO: conflicting flags in period {kper + 1}")
            if steady_flag:
                transient = False
            if transient_flag:
                transient = True
        if record[0] == 0.0 and not transient:
            # MF6 permits a zero-duration initialization period in steady flow.
            if record[1] != 1 or not np.isfinite(record[2]) or record[2] <= 0.0:
                raise UnsupportedMF6Model('Zero-duration steady TDIS periods require NSTP=1 and positive TSMULT')
            lengths = np.zeros(1)
        else:
            lengths = timestep_lengths(record[0], record[1], record[2])
        periods.append((transient, lengths))
    if not periods:
        raise UnsupportedMF6Model("TDIS contains no stress periods")

    boundaries = tuple(p for p in packages if p.package_type.lower() in
                       {"chd", "ghb", "wel", "rch", "rcha", "drn", "riv", "evt", "evta", "sfr", "hfb"})
    from DARCY_WARP_PACKAGE.mf6_timeseries import scalar_series
    time_series = {}
    for package in boundaries:
        if package.package_type == 'sfr':
            _reject_options(package, "auxiliary")
            # MOVER only enables registration. An actual MVR package was
            # already rejected above, so no transfers can be requested here.
        else:
            _reject_options(package, "mover")
        _reject_options(package, "auxdepthname",
                        "auto_flow_reduce_auxname",
                        "flow_reduction_length", "dev_cubic_scaling",
                        "_tas_filerecord")
        try:
            named = scalar_series(package=package)
        except ValueError as error:
            raise UnsupportedMF6Model(str(error)) from error
        if named:
            time_series[package.package_name] = named
    return ImportedModel(gwf.name, shape, dx, dy, interfaces, active, initial,
                         kx, ky, kz, cell_type, ss, sy, tuple(periods), boundaries,
                         str(_data(dis, "length_units", "UNSPECIFIED")),
                         str(_data(tdis, "time_units", "UNSPECIFIED")),
                         newton_under_relaxation=newton_under_relaxation,
                         time_series=time_series or None,
                         pass_through=pass_through)


def _list_schedule(package, nper):
    """Resolve omitted list periods and explicit empty blocks independently.

    :param package: FloPy list stress package.
    :param nper: Total number of stress periods.
    :return: Per-period lists, preserving FloPy's reuse/empty semantics.
    """
    data = package.stress_period_data
    explicit = data.get_data(apply_mult=True) or {}
    empty = getattr(data, "empty_keys", {})
    # Match FloPy's array=True expansion without rereading external lists
    # or searching every block header for each omitted stress period.
    block = getattr(data, "_block", None)
    headers = getattr(block, "block_headers", None)
    expanded = data.get_data(array=True, apply_mult=True) if headers is None else None
    header_keys = set()
    all_headers = False
    if headers is not None and explicit:
        for header in headers:
            key = header.get_transient_key()
            if key is True:
                all_headers = True
            elif key is not None:
                header_keys.add(key)
    current = ()
    result = []
    for period in range(nper):
        if period in explicit:
            current = explicit[period]
        elif empty.get(period, False) or all_headers or period in header_keys:
            current = ()
        elif expanded is not None and expanded[period] is None:
            current = ()
        if current is None:
            current = ()
        result.append(current)
    return result


def _sfr_cross_section(*, package, filename, tables):
    """Load dimensionless SFR TAB6 data without changing the model files.

    :param package: FloPy SFR package owning the table reference.
    :param filename: Table name relative to the groundwater model.
    :param tables: Cache of parsed cross-section tables.
    :return: Station fraction, bed height and roughness per cross-section point.
    :raises ValueError: If the table cannot be loaded or has invalid dimensions.
    """
    from flopy.mf6 import ModflowUtlsfrtab

    file = Path(str(filename)).as_posix()
    if file not in tables:
        table = next((entry for entry in package.parent.packagelist
                      if entry.package_type == 'sfrtab' and Path(entry.filename).as_posix() == file), None)
        if table is None:
            table = ModflowUtlsfrtab(model=package.parent, loading_package=True, filename=file)
            try:
                table.load(strict=True)
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f'Could not load SFR TAB6 file {file}') from error
        points = _data(table, 'table')
        columns = _data(table, 'ncol')
        if columns not in (2, 3) or points is None or len(points) != _data(table, 'nrow') or not len(points):
            raise ValueError(f'Invalid SFR TAB6 dimensions in {file}')
        roughness = points['manfraction'] if columns == 3 else np.ones(len(points))
        tables[file] = tuple(zip(points['xfraction'], points['height'], roughness, strict=True))
    return tables[file]


def _sfr_schedule(*, package, shape, nper):
    """Translate an SFR network and its cumulative period settings.

    :param package: FloPy SFR package.
    :param shape: Structured groundwater grid dimensions.
    :param nper: Number of stress periods.
    :return: Period settings and common reach network and numerical controls.
    :raises UnsupportedMF6Model: If geometry, settings or connectivity are unsupported.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork

    count = int(_data(package, 'nreaches'))
    reaches = [None] * count
    fractions = np.zeros(count)
    nominal_width = np.zeros(count)
    links = np.zeros(count, dtype=int)
    diversion_counts = np.zeros(count, dtype=int)
    try:
        tables = {}
        cross_sections = {}
        for record in _data(package, 'crosssections', ()):
            index = int(record['ifno'])
            file = record['tab6_filename']
            if not 0 <= index < count or index in cross_sections:
                raise ValueError(f'invalid SFR TAB6 file {file} for reach {index + 1}')
            cross_sections[index] = _sfr_cross_section(package=package, filename=file, tables=tables)
        for record in _data(package, 'packagedata'):
            idx = int(record['ifno'])
            if idx < 0 or idx >= count or reaches[idx] is not None:
                raise ValueError(f'duplicate or invalid reach {idx + 1}')
            cellid = record['cellid']
            external = (cellid is None or (isinstance(cellid, str) and cellid.lower() == 'none')
                        or (isinstance(cellid, (tuple, list)) and tuple(cellid) == (-1, -1, -1)))
            cell = None if external else _cell(cellid, shape)
            width = record['rwid']
            nominal_width[idx] = width
            points = tuple((x * width, z, roughness) for x, z, roughness in cross_sections.get(idx, ()))
            if len(points) == 1:
                width = points[0][0]
                points = ()
            reaches[idx] = Reach(length=record['rlen'], width=width, bed_top=record['rtp'],
                bed_thickness=record['rbth'], bed_k=record['rhk'], slope=record['rgrd'],
                manning_n=_number(record['man'], 'SFR Manning roughness'), cell=cell, cross_section=points)
            fractions[idx] = record['ustrf']
            links[idx] = record['ncon']
            diversion_counts[idx] = record['ndv']
        if not np.all(np.isfinite(fractions) & (fractions >= 0.0) & (fractions <= 1.0)):
            raise ValueError('invalid USTRF data')
        downstream = set()
        upstream = set()
        numbered = set()
        for record in _data(package, 'connectiondata', ()):
            reach = int(record['ifno'])
            if reach in numbered or not 0 <= reach < count:
                raise ValueError(f'invalid CONNECTIONDATA reach {reach + 1}')
            numbered.add(reach)
            neighbors = [entry for entry in tuple(record)[1:] if entry is not None and not np.isnan(entry)]
            if len(neighbors) != links[reach]:
                raise ValueError(f'CONNECTIONDATA count differs from NCON for reach {reach + 1}')
            for entry in neighbors:
                neighbor = abs(int(entry))
                if not 0 <= neighbor < count or neighbor == reach or entry != int(entry):
                    raise ValueError(f'invalid reach connection {entry}')
                if np.signbit(entry):
                    edge, collection = (reach, neighbor), downstream
                else:
                    edge, collection = (neighbor, reach), upstream
                if edge in collection:
                    raise ValueError(f'duplicate reach connection {edge}')
                collection.add(edge)
        if downstream != upstream or not set(np.flatnonzero(links)) <= numbered:
            raise ValueError('SFR connections must be reciprocal')
        diversion_edges = {}
        diversion_ids = {}
        for record in _data(package, 'diversions', ()):
            origin, target = int(record['ifno']), int(record['iconr'])
            edge = (origin, target)
            number = int(record['idv'])
            key = (origin, number)
            if (edge not in downstream or key in diversion_ids or edge in diversion_edges
                    or not 0 <= number < diversion_counts[origin]):
                raise ValueError('invalid or duplicate diversion edge or diversion number')
            diversion_ids[key] = edge
            diversion_edges[edge] = str(record['cprior']).upper()
        if len(diversion_ids) != diversion_counts.sum():
            raise ValueError('DIVERSIONS records differ from NDV')
        total = np.bincount([origin for origin, target in downstream],
                             weights=[fractions[target] for origin, target in downstream], minlength=count)
        ordinary = sorted(downstream - diversion_edges.keys())
        ordinary_total = np.bincount([origin for origin, target in ordinary],
                                     weights=[fractions[target] for origin, target in ordinary], minlength=count)
        if any(abs(total[origin] - 1.0) > 1.0e-6 for origin, target in downstream):
            raise ValueError('USTRF must sum to one over downstream connections')
        if any(ordinary_total[origin] <= 0.0 for origin, target in ordinary):
            raise ValueError('ordinary downstream connections require a nonzero USTRF total')
        network = SFRNetwork(reaches=reaches,
            connections=[(origin, target, fractions[target] / ordinary_total[origin]) for origin, target in ordinary],
            diversions=[(origin, target, priority) for (origin, target), priority in diversion_edges.items()])
        diversion_index = {(origin, target): index for index, (origin, target, priority) in enumerate(network.diversions)}
        conversion = float(_data(package, 'unit_conversion', 1.0))
        length = float(_data(package, 'length_conversion', 1.0))
        time = float(_data(package, 'time_conversion', 1.0))
        if (conversion != 1.0 and (_present(_data(package, 'length_conversion'))
                                   or _present(_data(package, 'time_conversion')))):
            raise ValueError('UNIT_CONVERSION cannot be combined with LENGTH_CONVERSION or TIME_CONVERSION')
        if length <= 0.0 or time <= 0.0:
            raise ValueError('LENGTH_CONVERSION and TIME_CONVERSION must be positive')
        conversion *= length ** (1.0 / 3.0) * time
        storage = bool(_data(package, 'storage', False))
        initial_stages = package.initialstages.get_data()
        stage = None
        if initial_stages is not None or package.blocks['initialstages'].loaded:
            if not storage:
                raise ValueError('INITIALSTAGES requires STORAGE')
            stage = network.geometry[:, 2].copy()
            specified = set()
            for record in () if initial_stages is None else initial_stages:
                idx = int(record['ifno'])
                if not 0 <= idx < count or idx in specified:
                    raise ValueError('duplicate or invalid reach in INITIALSTAGES')
                specified.add(idx)
                stage[idx] = float(record['initialstage'])
            if len(specified) != count:
                raise ValueError('INITIALSTAGES must specify every reach when the block is present')
        controls = dict(network=network, unit_conversion=conversion,
                        depth_tolerance=float(_data(package, 'maximum_depth_change', 1.0e-5)),
                        max_iterations=int(_data(package, 'maximum_iterations', 100)),
                        max_picard=int(_data(package, 'maximum_picard_iterations', 100)),
                        storage_weight=float(_data(package, 'dev_storage_weight', 1.0)) if storage else None,
                        initial_stage=stage, upstream_fraction=fractions)
        dtype = [('ifno', 'i8'), ('sfrsetting', 'O'), ('sfrsetting_data', 'O'), ('diversion_index', 'i8')]
        records = _data(package, 'perioddata', {})
        inherited = {}
        schedules = []
        for period in range(nper):
            entries = records.get(period)
            if entries is not None:
                for entry in entries:
                    reach = int(entry['ifno'])
                    keyword = str(entry['sfrsetting']).upper()
                    value = entry['sfrsetting_data']
                    if not 0 <= reach < count:
                        raise ValueError(f'invalid reach {reach + 1} in period {period + 1}')
                    index = -1
                    if keyword == 'DIVERSION':
                        key = (reach, int(value))
                        if key not in diversion_ids:
                            raise ValueError(f'unknown DIVERSION {key}')
                        index = diversion_index[diversion_ids[key]]
                        value = entry['sfrsetting_data_1']
                    elif keyword == 'CROSS_SECTION':
                        points = _sfr_cross_section(package=package, filename=value, tables=tables)
                        value = tuple((x * nominal_width[reach], z, roughness) for x, z, roughness in points)
                    elif keyword not in {'INFLOW', 'RAINFALL', 'EVAPORATION', 'RUNOFF', 'STATUS', 'STAGE',
                                         'UPSTREAM_FRACTION', 'MANNING', 'BEDK'}:
                        raise ValueError(f'unsupported period setting {keyword} {value}')
                    inherited[reach, keyword, index] = (reach, keyword, value, index)
            schedules.append(np.array(list(inherited.values()), dtype=dtype)
                             if inherited and entries is not None else
                             (schedules[-1] if schedules else ()))
    except (TypeError, ValueError, IndexError) as error:
        raise UnsupportedMF6Model(f'SFR {package.package_name}: {error}') from error
    return schedules, controls


def _sfr_forcing(*, records, controls, series_values):
    """Resolve inherited reach forcings over one timestep.

    :param records: Inherited period settings.
    :param controls: Network and its numerical controls.
    :param series_values: Package TS6 names resolved over this timestep.
    :return: SFR package ready for coupled simulation.
    :raises UnsupportedMF6Model: If a rate or control is invalid or unsupported.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage

    network = controls['network']
    inflow = np.zeros(len(network.reaches))
    lateral = np.zeros_like(inflow)
    rainfall = np.zeros_like(inflow)
    evaporation = np.zeros_like(inflow)
    diversion_values = np.zeros(len(network.diversions))
    status = np.ones(len(inflow), dtype=np.int32)
    stage = network.geometry[:, 2].copy()
    fractions = controls['upstream_fraction'].copy()
    manning = None
    bed_k = None
    cross_sections = None
    status_codes = {'INACTIVE': 0, 'ACTIVE': 1, 'SIMPLE': -1}
    for record in records:
        index = int(record['ifno'])
        keyword = str(record['sfrsetting']).upper()
        if keyword == 'STATUS':
            setting = str(record['sfrsetting_data']).upper()
            if setting not in status_codes:
                raise UnsupportedMF6Model(f'SFR: unsupported reach status {setting}')
            status[index] = status_codes[setting]
            continue
        if keyword == 'CROSS_SECTION':
            if cross_sections is None:
                cross_sections = [None] * len(inflow)
            cross_sections[index] = record['sfrsetting_data']
            continue
        value = _number(record['sfrsetting_data'], f'SFR {keyword}', series_values=series_values)
        if value < 0.0 and keyword not in {'RUNOFF', 'STAGE'}:
            raise UnsupportedMF6Model(f'SFR: negative {keyword} is unsupported')
        if keyword == 'INFLOW':
            inflow[index] = value
        elif keyword == 'DIVERSION':
            diversion_values[record['diversion_index']] = value
        elif keyword == 'RUNOFF':
            lateral[index] = value
        elif keyword == 'EVAPORATION':
            evaporation[index] = value
        elif keyword == 'STAGE':
            stage[index] = value
        elif keyword == 'UPSTREAM_FRACTION':
            fractions[index] = value
        elif keyword == 'MANNING':
            if manning is None:
                manning = network.geometry[:, 6].copy()
            manning[index] = value
        elif keyword == 'BEDK':
            if bed_k is None:
                bed_k = network.geometry[:, 4].copy()
            bed_k[index] = value
        else:
            rainfall[index] = value
    try:
        for index in np.flatnonzero(rainfall):
            reach = network.reaches[index]
            table = None if cross_sections is None else cross_sections[index]
            points = reach.cross_section if table is None else table
            width = reach.width
            if len(points) == 1:
                width = points[0][0]
            elif points:
                width = points[-1][0] - points[0][0]
            rainfall[index] *= reach.length * width
        return SFRPackage(inflow=inflow, lateral=lateral, diversion_values=diversion_values,
            rainfall=rainfall, evaporation=evaporation, cross_sections=cross_sections,
            reach_status=status, constant_stage=stage, manning_values=manning, bed_k_values=bed_k,
            **dict(controls, upstream_fraction=fractions))
    except ValueError as error:
        raise UnsupportedMF6Model(str(error)) from error


def _array_schedule(field, nper, default):
    """Resolve inherited FloPy transient arrays.

    :param field: FloPy transient array.
    :param nper: Number of stress periods.
    :param default: Array value before the first explicit input.
    """
    explicit = field.get_data(apply_mult=True) or {}
    current = default
    result = []
    for period in range(nper):
        if explicit.get(period) is not None:
            current = explicit[period]
        result.append(current)
    return result


def _cell(value, shape):
    """Validate a zero-based MF6 DIS cell identifier.

    :param value: FloPy cellid.
    :param shape: Structured grid shape.
    """
    cell = tuple(value)
    if len(cell) != 3 or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= n
                             for i, n in zip(cell, shape)):
        raise UnsupportedMF6Model(f"Invalid DIS cellid {value!r}")
    return tuple(int(i) for i in cell)


def _number(value, label, *, series_values=None):
    """Resolve a numeric boundary value or an evaluated TS6 name.

    :param value: FloPy stress-package value.
    :param label: Diagnostic label.
    :param series_values: TS6 name-to-value map for the current timestep.
    """
    if isinstance(value, str) and series_values is not None and value.lower() in series_values:
        return series_values[value.lower()]
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise UnsupportedMF6Model(f"{label}: expected a numeric value, got {value!r}") from error
    if not np.isfinite(number):
        raise UnsupportedMF6Model(f"{label}: nonfinite value")
    return number


def _add_recharge(rhs, model, cell, rate, fixed):
    """Convert list recharge on an existing MF6 node to volumetric forcing.

    :param rhs: Dense volumetric source, updated in place.
    :param model: Imported static geometry.
    :param cell: Requested recharge cell.
    :param rate: Signed recharge depth per model time.
    :param fixed: Current CHD mask.
    """
    if not model.active[cell]:
        raise UnsupportedMF6Model(f"RCH: list entry on an excluded IDOMAIN cell {cell}")
    if not fixed[cell]:
        rhs[cell] += rate * model.dx * model.dy


def _add_array_recharge(rhs, model, rate, layers, fixed):
    """Apply RCHA directly to the specified reduced-grid nodes.

    MF6 6.6.2 maps IRCH to reduced node numbers before formulating
    recharge. IDOMAIN-excluded nodes have no equation and receive no
    recharge, even without FIXED_CELL. Dynamic dry-cell reassignment is
    outside this adapter's native NEWTON-only convertible contract.

    :param rhs: Dense volumetric source, updated in place.
    :param model: Imported static geometry.
    :param rate: Horizontal recharge field in length per time.
    :param layers: Zero-based FloPy IRCH values (default zero).
    :param fixed: Current CHD mask.
    :return: Original gross recharge inflow and outflow.
    """
    horizontal = model.shape[1:]
    rate = np.broadcast_to(np.asarray(rate, dtype=float), horizontal)
    irch = np.broadcast_to(np.asarray(layers, dtype=int), horizontal)
    if np.any((irch < 0) | (irch >= model.shape[0])):
        raise UnsupportedMF6Model("RCHA: IRCH outside the structured grid")
    j, i = np.indices(horizontal)
    receiving = model.active[irch, j, i] & ~fixed[irch, j, i]
    if not np.isfinite(rate[receiving]).all():
        raise UnsupportedMF6Model("RCHA: nonfinite recharge on receiving cells")
    k, j, i = irch[receiving], j[receiving], i[receiving]
    volumes = rate[receiving] * model.dx * model.dy
    rhs[k, j, i] += volumes
    return np.maximum(volumes, 0.).sum(), -np.minimum(volumes, 0.).sum()


def _record_ignored_boundary(diagnostics, kind, reason, cell):
    """Count excluded stress entries and retain one example cell.

    :param diagnostics: Mutable dictionary for the current stress period.
    :param kind: MF6 package type.
    :param reason: Either prescribed-head suppression or inactive exclusion.
    :param cell: Zero-based DIS cell identifier.
    """
    package = diagnostics.setdefault(kind.upper(), {})
    entry = package.setdefault(reason, {"count": 0, "first_cell": list(cell)})
    entry["count"] += 1


def _evt_array_entries(*, model, fields, fixed):
    """Resolve EVTA layer selection and convert its mapped areal rates.

    :param model: Imported structured geometry and active mask.
    :param fields: Current surface, rate, depth, layer index and multiplier fields.
    :param fixed: Prescribed-head mask for the current forcing.
    :return: Conventional EVT records on the free receiving nodes.
    """
    surface, rate, depth, layer, multiplier = (
        np.broadcast_to(np.asarray(field), model.shape[1:]) for field in fields)
    layer = np.asarray(layer, dtype=np.int64)
    if np.any((layer < 0) | (layer >= model.shape[0])):
        raise UnsupportedMF6Model('EVTA: IEVT outside the structured grid')
    row, column = np.indices(model.shape[1:])
    receiving = model.active[layer, row, column] & ~fixed[layer, row, column]
    selected = receiving & (rate != 0.) & (multiplier != 0.)
    volume = rate[selected] * multiplier[selected] * model.dx * model.dy
    cells = zip(layer[selected], row[selected], column[selected], strict=True)
    return [(cell, flow, elevation, extinction, (), (), 1.)
            for cell, flow, elevation, extinction in zip(
                cells, volume, surface[selected], depth[selected], strict=True)]


def _array_auxiliary_index(*, package, auxiliary_name):
    """Map a multiplier name to its FloPy array position.

    :param package: FloPy array boundary package.
    :param auxiliary_name: Name of the multiplier auxiliary field.
    """
    declared = _data(package, 'auxiliary')
    names = [] if declared is None else [str(name).lower() for name in tuple(declared[0])[1:]]
    try:
        return names.index(auxiliary_name)
    except ValueError as error:
        raise UnsupportedMF6Model(f'{package.package_type.upper()}: unknown AUXMULTNAME {auxiliary_name}') from error


def _array_multiplier_schedule(*, package, nper):
    """Apply the MF6 6.6.2 array-loader auxiliary reset at explicit PERIOD blocks.

    MF6's BoundGridInputType resets AUXVAR to zero before reading a new
    block. A stress period without a block retains the previous values.

    :param package: FloPy RCHA or EVTA package.
    :param nper: Number of stress periods.
    :return: Per-period multiplier fields or scalar defaults.
    :raises UnsupportedMF6Model: If the selected auxiliary name is invalid.
    """
    name = _data(package, 'auxmultname')
    if name is None:
        return [1.] * nper
    index = _array_auxiliary_index(package=package, auxiliary_name=str(name).lower())
    explicit = package.aux.get_data(apply_mult=True) or {}
    periods = {period for period, value in explicit.items() if value is not None}
    # Every explicitly supplied field has a PERIOD header on a loaded
    # package. The header also retains an empty block's AUXVAR reset.
    periods.update(header.get_transient_key() for header in package.blocks['period'].block_headers)
    current = 0.
    result = []
    for period in range(nper):
        if period in periods:
            values = explicit.get(period)
            current = values[index] if values is not None else 0.
        result.append(current)
    return result


def _referenced_series(*, records, series):
    """Find TS6 values used by one inherited or explicit package list.

    :param records: Structured FloPy period records.
    :param series: Named series defined by the owning package.
    """
    if not series or not len(records):
        return ()
    names = set()
    for field in records.dtype.names:
        if field in {'cellid', 'boundname'} or records.dtype[field].kind not in {'O', 'U'}:
            continue
        names.update(value.lower() for value in records[field]
                     if isinstance(value, str) and value.lower() in series)
    return tuple(sorted(names))


def _timestep_series_values(*, model, schedules, kper, time_window):
    """Evaluate each used TS6 name once per package and timestep.

    :param model: Imported model with package-scoped named TS6 data.
    :param schedules: Original period records with inheritance resolved.
    :param kper: Zero-based stress period.
    :param time_window: Absolute start and end of the timestep.
    """
    if not model.time_series:
        return {}
    if time_window is None:
        start = sum(float(dt) for unused, lengths in model.periods[:kper] for dt in lengths)
        time_window = (start, start + float(model.periods[kper][1][0]))
    start, end = time_window
    result = {}
    for package, rows, unused in schedules:
        series = model.time_series.get(package.package_name)
        if series:
            names = _referenced_series(records=rows[kper], series=series)
            try:
                result[package.package_name] = {name: series[name].value(start=start, end=end) for name in names}
            except ValueError as error:
                raise UnsupportedMF6Model(str(error)) from error
    return result


def _has_timestep_forcing(*, model, schedules, kper):
    """Check whether this period needs forcing translated at every timestep.

    :param model: Imported model and its package-scoped time series.
    :param schedules: Resolved stress period inputs.
    :param kper: Zero-based stress period.
    :return: Whether more than one translated forcing record may be needed.
    """
    return bool(len(model.periods[kper][1]) > 1 and model.time_series and any(
        _referenced_series(records=rows[kper], series=model.time_series[package.package_name])
        for package, rows, unused in schedules if package.package_name in model.time_series))


def _entry_multiplier(*, record, name, series_values):
    """Apply the package's auxiliary multiplier after evaluating its TS6 value.

    :param record: One original stress entry.
    :param name: Auxiliary field name, or None for an unscaled entry.
    :param series_values: TS6 values at the current timestep.
    """
    return 1. if name is None else _number(record[str(name).lower()], 'AUXMULTNAME',
                                           series_values=series_values)


def _evt_segment_fractions(*, record, segments, series_values):
    """Read corresponding EVT interior knots from supported FloPy record layouts.

    :param record: Structured FloPy EVT period record.
    :param segments: Number of segments from the EVT dimensions block.
    :param series_values: Current package-scoped TS6 values.
    :return: Ordered interior extinction-depth and rate fractions.
    :raises UnsupportedMF6Model: If fields are missing, unmatched or invalid.
    """
    if segments < 1:
        raise UnsupportedMF6Model('EVT: NSEG must be positive')
    count = segments - 1
    if count == 0:
        return (), ()
    names = set(record.dtype.names)
    indexed = {name for name in names if any(
        name.startswith(prefix) and name[len(prefix):].removeprefix('_').isdecimal()
        for prefix in ('pxdp', 'petm'))}
    indexed.discard('petm0')  # Optional PETM at the land surface is a separate parameter.
    for separator, first in (('_', 0), ('', 1)):
        depth_names = tuple(f'pxdp{separator}{index}' for index in range(first, first + count))
        rate_names = tuple(f'petm{separator}{index}' for index in range(first, first + count))
        if indexed != set(depth_names + rate_names):
            continue
        depths = tuple(_number(record[name], 'EVT PXDP', series_values=series_values) for name in depth_names)
        rates = tuple(_number(record[name], 'EVT PETM', series_values=series_values) for name in rate_names)
        if not all(0. < value < 1. for value in depths) or np.any(np.diff(depths) <= 0.):
            raise UnsupportedMF6Model('EVT: interior PXDP fractions must increase strictly between zero and one')
        return depths, rates
    raise UnsupportedMF6Model(
        f'EVT: NSEG={segments} requires {count} paired PXDP and PETM fields, found {sorted(indexed)}')


class _ListRateColumn:
    """A numeric FloPy field with optional package-scoped time-series references."""

    def __init__(self, *, records, name, label, series_values):
        """Separate constant values from TS6 slots on a validated free-cell list.

        :param records: Current list data shared by inherited stress periods.
        :param name: FloPy field name.
        :param label: Original per-entry validation label.
        :param series_values: Values of series referenced in this timestep.
        :return: None.
        """
        self.values = np.zeros(len(records))
        slots = []
        names = []
        for index, raw in enumerate(records[name]):
            if isinstance(raw, str) and series_values is not None and raw.lower() in series_values:
                slots.append(index)
                names.append(raw.lower())
            else:
                self.values[index] = _number(value=raw, label=label)
        self.slots = np.asarray(slots, dtype=np.intp)
        self.names = names

    def read(self, *, series_values):
        """Fill the changing slots in their original entry order.

        :param series_values: Package-local values for the current time interval.
        :return: Reusable column valid until the next read.
        """
        if self.names:
            self.values[self.slots] = [series_values[key] for key in self.names]
        return self.values


class _ListRateSchedule:
    """Reuse free-cell indices and numeric fields of one inherited boundary list."""

    def __init__(self):
        """Start with an empty per-package cache.

        :return: None.
        """
        self.records = None

    def apply(self, *, records, kind, model, fixed, multiplier_name, series_values,
              reduction, wells, reducing_wells, drains, rhs, recharge_gross):
        """Accumulate WEL, RCH or DRN using the original order and multipliers.

        :param records: Raw FloPy list for the period.
        :param kind: Boundary package type.
        :param model: Imported geometry and convertible cell flags.
        :param fixed: Current prescribed-head mask.
        :param multiplier_name: Optional auxiliary rate multiplier field.
        :param series_values: Evaluated package-local TS6 names.
        :param reduction: Validated WEL automatic reduction fraction, when present.
        :param wells: Destination for ordinary well entries.
        :param reducing_wells: Destination for convertible extraction wells.
        :param drains: Destination for drain conductances and elevations.
        :param rhs: Volumetric recharge accumulator.
        :param recharge_gross: Sum of individual inflow and outflow magnitudes.
        :return: True when translated. Excluded or fixed cells use per-entry diagnostics.
        """
        if not len(records):
            return True
        if not isinstance(records, np.ndarray) or not records.dtype.names:
            return False
        if records is not self.records:
            self.cells = [_cell(value=cell, shape=model.shape) for cell in records['cellid']]
            self.indices = tuple(np.asarray(self.cells, dtype=np.intp).T)
            self.active = bool(np.all(model.active[self.indices]))
            self.records = records
            self.rate = None
        if not self.active or np.any(fixed[self.indices]):
            return False
        if self.rate is None:
            field, label = {'wel': ('q', 'WEL rate'), 'rch': ('recharge', 'RCH'),
                            'drn': ('cond', 'DRN conductance')}[kind]
            rate_column = _ListRateColumn(records=records, name=field, label=label, series_values=series_values)
            self.multiplier = None if multiplier_name is None else _ListRateColumn(
                records=records, name=str(multiplier_name).lower(), label='AUXMULTNAME', series_values=series_values)
            if kind == 'drn':
                self.elevation = _ListRateColumn(records=records, name='elev', label='DRN elevation', series_values=series_values)
            if kind == 'wel' and reduction is not None:
                layers, rows, columns = self.indices
                self.convertible = model.cell_type[self.indices] != 0
                self.bottom = model.interfaces[layers + 1, rows, columns]
                self.upper = self.bottom + reduction * (model.interfaces[self.indices] - self.bottom)
            self.rate = rate_column
        rate = self.rate.read(series_values=series_values)
        if self.multiplier is not None:
            rate = rate * self.multiplier.read(series_values=series_values)
        if kind == 'rch':
            volumes = rate * model.dx * model.dy
            np.add.at(rhs, self.indices, volumes)
            recharge_gross += (np.maximum(volumes, 0.).sum(), -np.minimum(volumes, 0.).sum())
        elif kind == 'drn':
            if np.any(rate < 0.):
                raise UnsupportedMF6Model('DRN: negative conductance')
            elevations = self.elevation.read(series_values=series_values)
            drains.extend(zip(self.cells, rate.tolist(), elevations.tolist(), strict=True))
        elif reduction is None:
            wells.extend(zip(self.cells, rate.tolist(), strict=True))
        else:
            reduce = self.convertible & (rate < 0.)
            wells.extend((self.cells[i], rate[i]) for i in np.flatnonzero(~reduce))
            reducing_wells.extend((self.cells[i], -rate[i], self.upper[i], self.bottom[i])
                                  for i in np.flatnonzero(reduce))
        return True


def _numeric_list_entries(*, records, kind, active, fixed):
    """Translate numeric free-cell lists in bulk while preserving entry order.

    :param records: FloPy period records without auxiliary multipliers or TS6.
    :param kind: WEL, DRN or RIV package type.
    :param active: Active cell mask.
    :param fixed: Prescribed-head cell mask.
    :return: Translated records, or None to use per-entry diagnostics.
    """
    if not len(records):
        return []
    columns = {'wel': ('q',), 'drn': ('cond', 'elev'), 'riv': ('cond', 'stage', 'rbot')}[kind]
    try:
        cells = np.asarray(records['cellid'].tolist())
        values = np.column_stack([np.asarray(records[name], dtype=np.float64) for name in columns])
    except (TypeError, ValueError):
        return None
    if (cells.shape != (len(records), 3) or cells.dtype.kind not in 'iu'
            or np.any(cells < 0) or np.any(cells >= active.shape)
            or not np.isfinite(values).all() or (kind != 'wel' and np.any(values[:, 0] < 0.))):
        return None
    indices = tuple(cells.T)
    if not np.all(active[indices]) or np.any(fixed[indices]):
        return None
    return [(tuple(cell), *row) for cell, row in zip(cells.tolist(), values.tolist(), strict=True)]


def _stress_period(model, schedules, kper, *, ignore_inactive_boundaries=False,
                   diagnostics=None, time_window=None):
    """Translate all packages for one stress period.

    :param model: Imported static geometry.
    :param schedules: List of package and resolved data tuples.
    :param kper: Zero-based stress period.
    :param ignore_inactive_boundaries: Explicitly allow list stresses on
        IDOMAIN=0 cells to be omitted. Native MF6 rejects such list input.
    :param diagnostics: Optional dictionary populated with excluded-entry counts.
    :param time_window: Absolute timestep start and end for TS6 evaluation.
    :return: Keyword arguments for the native layered model builder.
    """
    ignored = {} if diagnostics is None else diagnostics
    time_values = _timestep_series_values(model=model, schedules=schedules, kper=kper, time_window=time_window)
    fixed = np.zeros(model.shape, dtype=bool)
    values = np.zeros(model.shape)
    for package, rows, unused in schedules:
        if package.package_type != "chd":
            continue
        series_values = time_values.get(package.package_name)
        multiplier_name = _data(package, 'auxmultname')
        for record in rows[kper]:
            cell = _cell(record["cellid"], model.shape)
            if not model.active[cell] or fixed[cell]:
                raise UnsupportedMF6Model(f"CHD: inactive or duplicate cell {cell}")
            fixed[cell] = True
            values[cell] = (_number(record["head"], "CHD head", series_values=series_values) *
                            _entry_multiplier(record=record, name=multiplier_name, series_values=series_values))

    rhs = np.zeros(model.shape)
    ghb_cond = ghb_weighted = None
    overlapping_ghb = {}
    recharge_gross = np.zeros(2)
    wel, reducing_wel, drn, riv, evt, sfr = [], [], [], [], [], []
    hfb = []
    hfb_present = False
    for package, rows, layers in schedules:
        kind = package.package_type
        if kind == "chd":
            continue
        if kind == 'hfb':
            hfb_present = True
            records = rows[kper]
            if len(records) > int(_data(package, 'maxhfb')):
                raise UnsupportedMF6Model('HFB: number of barriers exceeds MAXHFB')
            for record in records:
                first = _cell(record['cellid1'], model.shape)
                second = _cell(record['cellid2'], model.shape)
                hfb.append((first, second, _number(record['hydchr'], 'HFB HYDCHR')))
            continue
        if kind == 'sfr':
            sfr.append(_sfr_forcing(records=rows[kper], controls=layers,
                                    series_values=time_values.get(package.package_name)))
            continue
        if kind == "rcha":
            recharge_gross += _add_array_recharge(rhs, model, rows[kper], layers[kper], fixed)
            continue
        if kind == "evta":
            evt.extend(_evt_array_entries(model=model, fields=rows[kper], fixed=fixed))
            continue
        segments = int(_data(package, 'nseg', 1)) if kind == 'evt' else 1
        surface_rate = bool(_data(package, 'surf_rate_specified', False)) if kind == 'evt' else False
        multiplier_name = _data(package, 'auxmultname')
        series_values = time_values.get(package.package_name)
        reduction = _data(package, "auto_flow_reduce") if kind == "wel" else None
        if (layers is None and kind in ('wel', 'drn', 'riv') and reduction is None and multiplier_name is None
                and series_values is None):
            entries = _numeric_list_entries(records=rows[kper], kind=kind, active=model.active, fixed=fixed)
            if entries is not None:
                {'wel': wel, 'drn': drn, 'riv': riv}[kind].extend(entries)
                continue
        if reduction is not None:
            reduction = _number(reduction, "WEL AUTO_FLOW_REDUCE")
            # MF6 6.6.2 wel_source_options defaults/clamps an explicit fraction.
            reduction = 0.1 if reduction <= 0. else min(reduction, 1.)
        if isinstance(layers, _ListRateSchedule) and layers.apply(
                records=rows[kper], kind=kind, model=model, fixed=fixed, multiplier_name=multiplier_name,
                series_values=series_values, reduction=reduction, wells=wel, reducing_wells=reducing_wel,
                drains=drn, rhs=rhs, recharge_gross=recharge_gross):
            continue
        for record in rows[kper]:
            cell = _cell(record["cellid"], model.shape)
            if not model.active[cell]:
                if not ignore_inactive_boundaries:
                    raise UnsupportedMF6Model(
                        f"{kind.upper()}: list entry on IDOMAIN=0 cell {cell} "
                        f"(stress period {kper + 1}; zero-based indices). "
                        "MF6 rejects excluded list cells. To explicitly omit "
                        "these records, pass ignore_inactive_boundaries=True."
                    )
                _record_ignored_boundary(ignored, kind, "inactive", cell)
                continue
            # Native MF6 formulations set HCOF/RHS (and reported package
            # exchange) to zero on prescribed-head cells, irrespective of
            # package ordering. Preserve the CHD equation and suppress only
            # the other stress entry, not the cell itself.
            if fixed[cell]:
                _record_ignored_boundary(ignored, kind, "chd", cell)
                continue
            multiplier = _entry_multiplier(record=record, name=multiplier_name, series_values=series_values)
            if kind == "rch":
                rate = _number(record["recharge"], "RCH", series_values=series_values) * multiplier
                _add_recharge(rhs, model, cell, rate, fixed)
                volume = rate * model.dx * model.dy
                recharge_gross += (max(volume, 0.), max(-volume, 0.))
                continue
            if kind == "wel":
                rate = _number(record["q"], "WEL rate", series_values=series_values) * multiplier
                if reduction is not None and rate < 0. and model.cell_type[cell] != 0:
                    layer, row, column = cell
                    bottom = model.interfaces[layer + 1, row, column]
                    top = model.interfaces[cell]
                    upper = bottom + reduction * (top - bottom)
                    reducing_wel.append((cell, -rate, upper, bottom))
                else:
                    wel.append((cell, rate))
                continue
            if kind == 'evt':
                rate = _number(record['rate'], 'EVT rate', series_values=series_values) * model.dx * model.dy * multiplier
                pxdp, petm = _evt_segment_fractions(record=record, segments=segments, series_values=series_values)
                surface_fraction = (_number(record['petm0'], 'EVT PETM0', series_values=series_values)
                                    if surface_rate else 1.)
                surface = _number(record['surface'], 'EVT surface', series_values=series_values)
                depth = _number(record['depth'], 'EVT depth', series_values=series_values)
                evt.append((cell, rate, surface, depth, pxdp, petm, surface_fraction))
                continue
            cond = _number(record["cond"], f"{kind.upper()} conductance", series_values=series_values) * multiplier
            if cond < 0:
                raise UnsupportedMF6Model(f"{kind.upper()}: negative conductance")
            if kind == "ghb":
                if ghb_cond is None:
                    ghb_cond = np.zeros(model.shape)
                    ghb_weighted = np.zeros(model.shape)
                boundary_head = _number(record["bhead"], "GHB head", series_values=series_values)
                if cond and ghb_cond[cell] > 0:
                    if cell not in overlapping_ghb:
                        overlapping_ghb[cell] = [(ghb_cond[cell], ghb_weighted[cell] / ghb_cond[cell])]
                    overlapping_ghb[cell].append((cond, boundary_head))
                ghb_cond[cell] += cond
                ghb_weighted[cell] += cond * boundary_head
            elif kind == "drn":
                drn.append((cell, cond, _number(record["elev"], "DRN elevation", series_values=series_values)))
            elif kind == "riv":
                riv.append((cell, cond, _number(record["stage"], "RIV stage", series_values=series_values),
                            _number(record["rbot"], "RIV bottom", series_values=series_values)))
    inactive_counts = {kind: reasons["inactive"]["count"]
                       for kind, reasons in ignored.items() if "inactive" in reasons}
    if inactive_counts:
        warnings.warn(
            f"MF6 import period {kper + 1}: explicitly omitting list entries "
            f"on excluded IDOMAIN=0 cells: {inactive_counts}. "
            "This is a repair of invalid native MF6 list input, not exact input parity.",
            UserWarning, stacklevel=2,
        )
    # Parallel GHB entries are algebraically equivalent to one conductance-
    # weighted boundary per cell. Keep individual terms for gross reporting.
    has_ghb = ghb_cond is not None and np.any(ghb_cond > 0)
    ghb_head = (np.divide(ghb_weighted, ghb_cond, out=np.zeros(model.shape), where=ghb_cond > 0)
                if has_ghb else None)
    forcing = dict(bc_mask=fixed, bc_values=values, rhs=rhs,
                ghb_conductance=ghb_cond if has_ghb else None,
                ghb_head=ghb_head if has_ghb else None,
                wel_entries=wel or None, drn_entries=drn or None,
                riv_entries=riv or None, reducing_wel_entries=reducing_wel or None,
                evt_entries=evt or None, sfr_packages=tuple(sfr))
    if overlapping_ghb:
        forcing["gross_ghb_entries"] = [(int(np.ravel_multi_index(cell, model.shape)), cond, stage)
                                        for cell, group in overlapping_ghb.items() for cond, stage in group]
    if np.all(recharge_gross > 0.):
        forcing["gross_recharge"] = recharge_gross.tolist()
    if hfb_present:
        from DARCY_WARP_PACKAGE.physics.hfb_3d import validate_hfb_entries

        try:
            forcing['hfb_entries'] = validate_hfb_entries(entries=hfb, active=model.active)
        except ValueError as error:
            raise UnsupportedMF6Model(str(error)) from error
    return forcing


def _schedules(model):
    """Extract numeric stress period schedules from all supported packages.

    :param model: ImportedModel.
    """
    result = []
    nper = len(model.periods)
    for package in model.packages:
        if package.package_type == 'sfr':
            rows, controls = _sfr_schedule(package=package, shape=model.shape, nper=nper)
            result.append((package, rows, controls))
        elif package.package_type == "rcha":
            recharge = _array_schedule(package.recharge, nper, 0.0)
            layers = _array_schedule(package.irch, nper, 0)
            multiplier = _array_multiplier_schedule(package=package, nper=nper)
            recharge = [rate * values for rate, values in zip(recharge, multiplier, strict=True)]
            result.append((package, recharge, layers))
        elif package.package_type == 'evta':
            field_names = ('surface', 'rate', 'depth', 'ievt')
            multipliers = _array_multiplier_schedule(package=package, nper=nper)
            fields = [_array_schedule(getattr(package, name), nper, 0.)
                      for name in field_names]
            result.append((package, list(zip(*fields, multipliers, strict=True)), None))
        else:
            rate_schedule = _ListRateSchedule() if package.package_type in ('wel', 'rch', 'drn') else None
            result.append((package, _list_schedule(package, nper), rate_schedule))
    return result


def _update_forcing(*, solver, forcing, previous, previous_ghb):
    """Update stresses in place when the prescribed-head mask stays fixed.

    :param solver: Built layered groundwater model.
    :param forcing: Current timestep or stress-period boundary inputs.
    :param previous: Last translated inputs applied to this solver.
    :param previous_ghb: Whether the previous forcing enabled any GHB entries.
    :return: Whether the new forcing enables any GHB entries.
    """
    if (forcing['bc_values'] is not previous['bc_values'] and forcing['bc_mask'].any()
            and not np.array_equal(forcing['bc_values'], previous['bc_values'])):
        solver.update_boundary_values(bc_values=forcing['bc_values'])
    if forcing['rhs'] is not previous['rhs'] or forcing['wel_entries'] != previous['wel_entries']:
        solver._update_rhs_and_wel(rhs=forcing['rhs'], entries=forcing['wel_entries'])
    if forcing['reducing_wel_entries'] != previous['reducing_wel_entries']:
        solver.update_reducing_wel_entries(entries=forcing['reducing_wel_entries'])
    has_ghb = forcing['ghb_conductance'] is not None
    if has_ghb and (forcing['ghb_conductance'] is not previous['ghb_conductance']
                    or forcing['ghb_head'] is not previous['ghb_head']):
        solver.update_ghb(ghb_conductance=forcing['ghb_conductance'], ghb_head=forcing['ghb_head'])
    elif previous_ghb and not has_ghb:
        solver.update_ghb(ghb_conductance=0., ghb_head=0.)
    if forcing['drn_entries'] != previous['drn_entries']:
        solver.update_drn_entries(entries=forcing['drn_entries'])
    if forcing['riv_entries'] != previous['riv_entries']:
        solver.update_riv_entries(entries=forcing['riv_entries'])
    if forcing['evt_entries'] != previous['evt_entries']:
        solver.update_evt_entries(entries=forcing['evt_entries'])
    if 'hfb_entries' in forcing and forcing['hfb_entries'] != previous.get('hfb_entries'):
        solver.update_hfb_entries(entries=forcing['hfb_entries'])
    solver.update_sfr_packages(packages=forcing['sfr_packages'])
    return has_ghb


def _report_gross_inputs(*, row, forcing, head):
    """Restore opposing entries cancelled in the assembled groundwater equation.

    :param row: Accepted step diagnostics.
    :param forcing: Translated original package entries.
    :param head: Accepted NumPy or device groundwater head.
    :return: None.
    """
    if "gross_recharge" in forcing:
        inflow, outflow = forcing["gross_recharge"]
        row["sources"]["volumetric"].update(inflow=inflow, outflow=outflow, net=inflow-outflow)
    if "gross_ghb_entries" not in forcing:
        return
    entries = np.asarray(forcing["gross_ghb_entries"])
    cells, inverse = np.unique(entries[:, 0].astype(np.int32), return_inverse=True)
    if isinstance(head, np.ndarray):
        local = head.ravel()[cells]
    else:
        import warp as wp
        indices = wp.array(cells, dtype=wp.int32, device=head.device)
        local = head.flatten()[indices].contiguous().numpy()
    flows = entries[:, 1] * (entries[:, 2] - local[inverse])
    net = np.bincount(inverse, weights=flows)
    cancelled = np.maximum(flows, 0.).sum() - np.maximum(net, 0.).sum()
    for direction in ("inflow", "outflow"):
        key = "ghb_" + direction
        row["physical_acceptance"][key] += float(cancelled)


def _write_heads(stream, head, active, kstp, kper, pertim, totim):
    """Write a double-precision MF6 binary HEAD record for each layer.

    :param stream: Open binary output stream.
    :param head: Accepted DarcyWarp head array in MF6 ordering.
    :param active: Active-cell mask.
    :param kstp: One-based time step number.
    :param kper: One-based stress period number.
    :param pertim: Time elapsed in the period.
    :param totim: Cumulative simulation time.
    """
    nz, ny, nx = head.shape
    for k in range(nz):
        stream.write(struct.pack("<iidd16siii", kstp, kper, pertim, totim,
                                 b"HEAD            ", nx, ny, k + 1))
        values = np.where(active[k], head[k], 1e30)
        stream.write(np.asarray(values, dtype="<f8", order="C").tobytes())


class _CudaHeadHistory:
    """Stage selected accepted heads using two bounded CUDA and pinned host buffers."""

    def __init__(self, *, capacity, active, device, stream):
        import warp as wp

        self.active = active
        self.stream = stream
        self.capacity = capacity
        shape = (capacity, active.size)
        self.values = [wp.empty(shape=shape, dtype=wp.float64, device=device) for _ in range(2)]
        self.host = [wp.empty(shape=shape, dtype=wp.float64, device='cpu', pinned=True) for _ in self.values]
        self.records = [[], []]
        self.pending = None
        self.current = 0
        self.transfer_stream = wp.Stream(device=device)
        self.ready = wp.Event(device=device)
        self.copied = wp.Event(device=device)
        self.unsaved = wp.empty(shape=active.size, dtype=wp.float64, device=device)
        self.latest = None
        self.accepted = 0
        self.output_count = 0
        self.downloads = 0
        self.download_seconds = 0.
        self.output_seconds = 0.

    @property
    def allocated_bytes(self):
        return sum(buffer.capacity for buffer in self.values) + self.unsaved.capacity

    def capture(self, *, head, kstp, kper, pertim, totim, output):
        """Save one physically accepted endpoint before the workspace is reused.

        :param head: Accepted FP64 device head in flat grid order.
        :param kstp: One-based timestep.
        :param kper: One-based stress period.
        :param pertim: Time elapsed within the period.
        :param totim: Time elapsed since the start of the simulation.
        :param output: Whether to write this step to the MF6 head file.
        :return: None.
        """
        import warp as wp

        self.accepted += 1
        if not output:
            self.latest = self.unsaved
            wp.copy(dest=self.latest, src=head)
            return
        records = self.records[self.current]
        self.latest = self.values[self.current][len(records)]
        wp.copy(dest=self.latest, src=head)
        records.append((kstp, kper, pertim, totim))
        self.output_count += 1
        if len(records) == self.capacity:
            self._submit()

    def _submit(self):
        import warp as wp

        self._drain()
        count = len(self.records[self.current])
        if count:
            wp.record_event(event=self.ready)
            self.transfer_stream.wait_event(self.ready)
            wp.copy(dest=self.host[self.current], src=self.values[self.current],
                    count=count * self.active.size, stream=self.transfer_stream)
            self.transfer_stream.record_event(self.copied)
            self.pending = self.current
            self.current = 1 - self.current
            self.downloads += 1

    def _drain(self):
        import warp as wp

        if self.pending is None:
            return
        started = perf_counter()
        wp.synchronize_event(event=self.copied)
        self.download_seconds += perf_counter() - started
        records = self.records[self.pending]
        accepted = self.host[self.pending].numpy()[:len(records)]
        for head, (kstp, kper, pertim, totim) in zip(accepted, records, strict=True):
            _write_heads(stream=self.stream, head=head.reshape(self.active.shape), active=self.active,
                         kstp=kstp, kper=kper, pertim=pertim, totim=totim)
        records.clear()
        self.pending = None
        self.output_seconds += perf_counter() - started

    def flush(self):
        """Write all staged MF6 head records in chronological order."""
        self._submit()
        self._drain()


class _CudaStreamHistory:
    """Keep checked reach output on CUDA until publishing the final MF6 report."""

    def __init__(self, *, capacity, schedules):
        self.capacity = capacity
        self.names = [package.package_name for package, _, _ in schedules if package.package_type == 'sfr']
        self.indices = []
        self.total_steps = 0
        self.bed_tops = None
        self.values = None
        self.downloads = 0

    def capture(self, *, step, routers, packages):
        """Copy one accepted channel endpoint into device history.

        :param step: Index of the corresponding public step report.
        :param routers: Checked production routers, in package order.
        :param packages: Current SFR package settings owning the network geometry.
        :return: None.
        """
        import warp as wp

        fields = [router.report_arrays() for router in routers]
        if self.values is None:
            self.bed_tops = [package.network.geometry[:, 2] for package in packages]
            self.values = [dict((name, wp.empty(shape=(self.capacity, source.size), dtype=source.dtype,
                                               device=source.device)) for name, source in group.items())
                           for group in fields]
        row = len(self.indices)
        for buffers, group in zip(self.values, fields, strict=True):
            for name, source in group.items():
                if source.size:
                    wp.copy(dest=buffers[name][row], src=source)
        self.indices.append(step)
        self.total_steps += 1

    def publish(self, *, steps):
        """Download the accepted reach history and add it to the public report.

        :param steps: Accepted step report mappings, including any restored prefix.
        :return: None.
        """
        if not self.indices:
            return
        for name, bed_top, buffers in zip(self.names, self.bed_tops, self.values, strict=True):
            data = {field: array[:len(self.indices)].numpy() if array.size else np.empty((len(self.indices), 0))
                    for field, array in buffers.items()}
            self.downloads += sum(array.size > 0 for array in buffers.values())
            status = data.pop('status')
            surface = data.pop('surface')
            diagnostics = data.pop('diagnostics')
            data['stage'] = np.where(status != 0, bed_top + data['depth'], 1.e30)
            data['rainfall'], data['runoff'], data['evaporation'] = np.moveaxis(surface, -1, 0)
            data['lateral'] = data['rainfall'] + data['runoff'] - data['evaporation']
            data['storage'] = diagnostics[..., 0]
            data['kinematic_residual'] = diagnostics[..., 1]
            for row, index in enumerate(self.indices):
                steps[index].setdefault('sfr_reaches', {})[name] = {field: array[row].tolist() for field, array in data.items()}
        self.indices.clear()


def _numeric_summary(values):
    """Retain scalar numerical diagnostics without copying full-grid histories.

    :param values: Solver diagnostic dictionary.
    :return: Bounded scalar diagnostics and the selected policy or failure reason.
    """
    result = {}
    if isinstance(values, dict):
        for key, value in values.items():
            if isinstance(value, (bool, np.bool_)):
                result[key] = bool(value)
            elif isinstance(value, (int, float, np.integer, np.floating)):
                result[key] = float(value) if np.isfinite(value) else None
            elif key in ("stopping_policy", "sfr_convergence_error") and isinstance(value, str):
                result[key] = value
            elif isinstance(value, dict):
                result[key] = _numeric_summary(value)
    return result


def _sfr_step_output(*, schedules, results):
    """Build serializable reach budgets in original SFR package and reach order.

    :param schedules: Original MF6 package schedules.
    :param results: Routed package outputs at accepted groundwater heads.
    :return: Reach stage, depth, discharge and exchange per original package.
    """
    packages = [package for package, unused_rows, unused_controls in schedules
                if package.package_type == 'sfr']
    fields = ('stage', 'depth', 'upstream', 'outflow', 'exchange', 'outlet', 'lateral', 'diversion',
              'storage', 'storage_volume', 'kinematic_residual', 'connection_flows', 'rainfall', 'runoff', 'evaporation')
    return {package.package_name: {name: getattr(result, name).tolist() for name in fields}
            for package, result in zip(packages, results, strict=True)}


def _sfr_output_topology(*, schedules):
    """Describe the zero-based edge order shared by all accepted stream budgets.

    :param schedules: FloPy package schedule records and static geometry.
    :return: Per-package ordinary and diversion edge coordinates.
    """
    topology = {}
    for package, unused_records, controls in schedules:
        if package.package_type == 'sfr':
            network = controls['network']
            topology[package.package_name] = dict(connection_sources=network.connection_sources.tolist(),
                connection_targets=network.connection_targets.tolist(), diversion_edges=network.diversions)
    return topology


def _regional_anchored_cell_head_tolerance(*, model):
    """Return the regional local head allowance for steady convertible imports in metres."""
    if model.length_units.lower() == 'meters' and model.cell_type.any() and all(
            not transient for transient, _ in model.periods):
        return 10.e-6
    return None


def _steady_continuation_scale(*, model):
    """Compute the regional steady shift and length scales.

    :param model: Imported DIS model with convertible active cells.
    :return: Initial numerical shift and median convertible thickness.
    """
    selected = model.active & (model.cell_type != 0)
    thickness = (model.interfaces[:-1] - model.interfaces[1:])[selected]
    # Vertical stiffness is handled by the line smoother. The horizontal
    # scale uses thickness and both face width-to-distance ratios.
    cx = model.kx[selected] * thickness * (model.dy / model.dx)
    cy = model.ky[selected] * thickness * (model.dx / model.dy)
    typical_conductance = float(np.median(0.5 * cx + 0.5 * cy))
    return 0.08 * typical_conductance, float(np.median(thickness))


def _import_solver_options(*, model, device, precision, solver_options):
    """Read the same checked-in controls as the production qualification.

    :param model: Imported model, including cell types and packages.
    :param device: Requested Warp device.
    :param precision: Mixed-fast or full FP64 preconditioner.
    :param solver_options: Explicit overrides for the native solve API.
    :return: Benchmark profile filename and resolved solver options.
    """
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    if precision not in ("mixed_fast", "float64"):
        raise ValueError("precision must be 'mixed_fast' or 'float64'")
    convertible = bool(model.cell_type.any())
    steady_convertible = convertible and all(not transient for transient, _ in model.periods)
    kinds = {package.package_type for package in model.packages}
    if steady_convertible or kinds.intersection({"ghb", "drn", "riv"}) or ("wel" in kinds and not convertible):
        profile = "npf_ghb_five_level_controls.json"
    elif convertible:
        profile = "npf_runtime_controls.json"
    else:
        profile = "npf_confined_runtime_controls.json"
    from DARCY_WARP_PACKAGE.solver_profiles import load_controls

    saved = load_controls(name=profile)
    overrides = dict(solver_options or {})
    override_cudss_order = "sfr_cudss_first" in overrides
    sfr_cudss_first = overrides.pop("sfr_cudss_first", False)
    graph_override = overrides.pop("npf_use_cuda_graph", None)
    if graph_override is not None and not isinstance(graph_override, bool):
        raise ValueError("npf_use_cuda_graph must be True or False")
    override_cycle = "npf_cycle_kind" in overrides
    cycle_kind = overrides.pop("npf_cycle_kind", None)
    options = dict(saved["solve"], npf_preconditioner="kcycle", npf_krylov_method="fgmres")
    if steady_convertible:
        # The qualified regional steady profile is a numerical starting
        # point for every convertible steady DIS model, not a size-, device-
        # or package-specific exception. Explicit controls still take precedence.
        options.update(krylov_restart=16, max_cycles=500)
    # The saved runtime profiles use device-resident transient storage on
    # CUDA. Endpoint verification is selected independently.
    options["npf_device_native"] = bool(
        options["npf_device_native"] and str(device).startswith("cuda")
    )
    if "final_budget_relative_tol" in overrides and "npf_final_relative_tolerance" not in overrides:
        options.pop("npf_final_relative_tolerance", None)
    options.update(overrides)
    if options.get("npf_preconditioner") in (None, "kcycle"):
        if options.get("npf_kcycle_controls") is None:
            multigrid = dict(saved["multigrid"],
                preconditioner_precision="float32" if precision == "mixed_fast" else "float64",
                use_cuda_graph=True)
            if (multigrid.get("cached_line_factors") and model.pass_through is not None
                    and np.any(model.pass_through)):
                multigrid.setdefault("pass_through_line_factors", True)
            options["npf_kcycle_controls"] = NPF662KCycleControls(**multigrid)
    if override_cycle:
        if not isinstance(cycle_kind, str) or cycle_kind not in ("k", "v"):
            raise ValueError("npf_cycle_kind must be 'k' or 'v'")
        if options.get("npf_preconditioner") not in (None, "kcycle"):
            raise ValueError("npf_cycle_kind requires the multigrid preconditioner")
        options["npf_kcycle_controls"] = replace(options["npf_kcycle_controls"], cycle_kind=cycle_kind)
    if graph_override is not None:
        if options.get("npf_preconditioner") not in (None, "kcycle"):
            raise ValueError("npf_use_cuda_graph requires the multigrid preconditioner")
        options["npf_kcycle_controls"] = replace(options["npf_kcycle_controls"], use_cuda_graph=graph_override)
    if options.get("npf_newton_controls") is None:
        newton = NPF662NewtonControls(**saved["newton"])
        if steady_convertible:
            shift, thickness = _steady_continuation_scale(model=model)
            newton = replace(newton, steady_initial_shift=shift,
                             max_head_change_m=5. * thickness, inner_forcing=0.01)
        options["npf_newton_controls"] = newton
    if override_cudss_order:
        options["npf_newton_controls"] = replace(options["npf_newton_controls"], sfr_cudss_first=sfr_cudss_first)
    return profile, options


def _serialisable_controls(value):
    """Convert resolved controls and small scalar diagnostic records to JSON.

    :param value: Native solver options or effective solver settings.
    """
    if is_dataclass(value):
        return _serialisable_controls(asdict(value))
    if isinstance(value, dict):
        return {key: _serialisable_controls(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialisable_controls(item) for item in value]
    if isinstance(value, np.generic):
        return _serialisable_controls(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class _ImportProgress:
    """Flushed, concise wall-time progress without additional GPU readbacks."""

    def __init__(self, *, enabled):
        self.enabled = enabled
        self.started = perf_counter()

    def __call__(self, event, **details):
        if not self.enabled:
            return
        suffix = " ".join(f"{key}={value:.6g}" if isinstance(value, float)
                          else f"{key}={value}" for key, value in details.items())
        print(f"[DarcyWarp MF6 +{perf_counter() - self.started:8.2f}s] "
              f"{event}{': ' + suffix if suffix else ''}", flush=True)


def _prepare_run_outputs(output, *, overwrite, resume=False, existing_heads=None, reference_head_file=None, setup_file=None):
    """Prepare the files owned by the import driver.

    :param output: Resolved output directory.
    :param setup_file: Prepared input to protect from output aliasing.
    :param overwrite: Replace existing run files when explicitly enabled.
    :param resume: Reopen the checkpoint and partial outputs in this directory.
    :param existing_heads: Optional accepted prefix to copy into a fresh run.
    :param reference_head_file: Optional external MF6 reference, never replaced.
    :return: Final and partial heads, report, rejected state, checkpoint and journal paths.
    """
    paths = tuple(output / name for name in
                  ("darcywarp.hds", "darcywarp.hds.partial", "darcywarp_report.json",
                   "darcywarp_rejected.npz", "darcywarp_checkpoint.npz", "darcywarp_steps.jsonl"))
    from DARCY_WARP_PACKAGE.file_identity import distinct_paths
    distinct_paths(setup=setup_file, **{"Reference head file": reference_head_file, "Existing head prefix": existing_heads},
                   **{path.name: path for path in paths})
    if resume:
        if overwrite or existing_heads is not None:
            raise ValueError("Resume cannot be combined with overwrite or existing_heads")
        if paths[0].exists():
            raise FileExistsError(f"Completed DarcyWarp head file already exists: {paths[0]}")
        for path in (paths[1], paths[4], paths[5]):
            if not path.is_file():
                raise FileNotFoundError(path)
        return paths
    output.mkdir(parents=True, exist_ok=True)
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Run files already exist in {output}; pass overwrite=True to replace them"
        )
    for path in existing:
        if path.is_dir() and not path.is_symlink():
            raise IsADirectoryError(path)
    for path in existing:
        path.unlink()
    return paths


def _recover_head_prefix(*, path, model, channel_count, stream, journal, checkpoint):
    """Import complete records produced before accepted checkpoints were available.

    :param path: Earlier DarcyWarp head history with channel storage disabled.
    :param model: Current unmodified imported simulation.
    :param channel_count: Number of SFR packages without channel storage.
    :param stream: New binary head output.
    :param journal: New accepted-step diagnostics stream.
    :param checkpoint: Output checkpoint writer.
    :return: Reconstructed prefix diagnostics and groundwater/channel states.
    """
    from DARCY_WARP_PACKAGE.mf6_checkpoint import read_accepted_head

    elapsed = 0.
    steps = []
    states = (None,) * channel_count
    with Path(path).expanduser().open("rb") as source:
        for kper, (transient, lengths) in enumerate(model.periods, start=1):
            pertim = 0.
            for kstp, dt in enumerate(lengths, start=1):
                dt = float(dt)
                pertim += dt
                elapsed += dt
                head = read_accepted_head(stream=source, model=model, kstp=kstp, kper=kper,
                                          pertim=pertim, totim=elapsed)
                if head is None:
                    if not steps:
                        raise ValueError("Existing head file contains no complete timestep")
                    return checkpoint.load(stream=stream, journal=journal)
                record = dict(kper=kper, kstp=kstp, dt=dt, totim=elapsed, transient=transient,
                              converged=True, recovered_from_heads=True)
                _write_heads(stream, head, model.active, kstp, kper, pertim, elapsed)
                checkpoint.save(stream=stream, journal=journal, record=record, head=head,
                                channel_states=states)
                steps.append(record)
        if source.read(1):
            raise ValueError("Existing head file extends past the imported model timeline")
    return steps, head, states


def _checkpoint_position(*, model, steps):
    """Validate the accepted prefix against the imported timestep sequence.

    :param model: Imported simulation with the original time discretization.
    :param steps: Accepted journal records in chronological order.
    :return: Zero-based period and step at which to continue.
    """
    index = 0
    elapsed = 0.
    for kper, (transient, lengths) in enumerate(model.periods):
        for kstp, dt in enumerate(lengths):
            if index == len(steps):
                return kper, kstp
            elapsed += float(dt)
            expected = (kper + 1, kstp + 1, float(dt), elapsed, transient)
            record = steps[index]
            actual = tuple(record[key] for key in ("kper", "kstp", "dt", "totim", "transient"))
            if actual != expected:
                raise ValueError("Checkpoint timeline does not match the original MF6 simulation")
            index += 1
    if index != len(steps):
        raise ValueError("Checkpoint extends past the imported model timeline")
    return len(model.periods), 0


def _mf6_outer_dvclose(*, simulation):
    """Read the IMS outer limit in native model length units.

    :param simulation: Loaded single-solution MF6 simulation.
    :return: Authored head-change threshold or the MF6 complexity default.
    """
    ims = simulation.get_package("ims")
    if ims is None:
        return None
    complexity = str(_data(ims, "complexity", "SIMPLE")).upper()
    defaults = {"SIMPLE": .001, "MODERATE": .01, "COMPLEX": .1}
    authored = _data(ims, "outer_dvclose", _data(ims, "outer_hclose"))
    if authored is None:
        # FloPy can omit the deprecated OUTER_HCLOSE record when loading an archive.
        source = Path(simulation.sim_path) / ims.filename
        if source.is_file():
            for line in source.read_text().splitlines():
                fields = line.split("#", 1)[0].split()
                if fields and fields[0].upper() in {"OUTER_HCLOSE", "OUTER_DVCLOSE"}:
                    return float(fields[1].replace("D", "E").replace("d", "e"))
    return float(defaults[complexity] if authored is None else authored)


def _mf6_backtracking(*, simulation):
    """Resolve native-backed Newton controls from the input solution package.

    :param simulation: Loaded MF6 simulation.
    :return: Backtracking controls or None for the DarcyWarp defaults.
    """
    ims = simulation.get_package("ims")
    if (str(_data(ims, "complexity", "")).upper() == "COMPLEX"
            and str(_data(ims, "under_relaxation", "DBD")).upper() != "NONE"):
        return (int(_data(ims, "backtracking_number", 20)),
                float(_data(ims, "backtracking_tolerance", 1.05)),
                float(_data(ims, "backtracking_reduction_factor", 0.1)),
                _mf6_outer_dvclose(simulation=simulation))
    return None


def run_mf6_model(model_directory, output_directory, *, device="cuda:0",
                  precision="mixed_fast", solver_options=None, reference_head_file=None,
                  overwrite=False, ignore_inactive_boundaries=None, verbose=True,
                  acceptance_mode='device', acceptance_interval=None, sfr_routing_backend='device',
                  resume=False, existing_heads=None, resident_history=None,
                  head_output_interval=1, output_buffer_steps=4,
                  checkpoint_interval=None, detailed_diagnostics=None, closure="qualified",
                  outer_head_change_limit=None, use_cuda_graphs=True):
    """Run an existing MF6 workspace without invoking or modifying MF6.

    :param model_directory: Directory containing mfsim.nam, or a prepared .dw file.
    :param output_directory: Separate directory for DarcyWarp outputs.
    :param device: Warp CPU or CUDA device.
    :param precision: 'mixed_fast' (FP32 K-cycle, FP64 physical state) or
        'float64' (FP64 K-cycle and physical state). Explicit solver options
        override the corresponding profile controls.
    :param use_cuda_graphs: Permit CUDA graph capture and replay for this run, including
        linear solves, Newton commits and stream routing. False takes precedence over package options.
    :param solver_options: Optional native NPF solver controls. Set
        ``sfr_cudss_first=True`` to try the checked routed SFR sparse direction
        first on CUDA, or ``npf_cycle_kind='v'`` to select V-cycle. These settings
        preserve the other controls from the selected profile.
    :param acceptance_mode: Device, independent or periodic physical acceptance.
    :param acceptance_interval: Positive timestep interval for periodic verification.
    :param sfr_routing_backend: Use the groundwater device or Warp CPU for routing.
    :param reference_head_file: Optional existing MF6 binary head file for
        comparison at common (kstp, kper) records.
    :param overwrite: Replace the previous run's head, partial head, report and
        rejected-state files, including the checkpoint and journal.
    :param resume: Continue from the output checkpoint using the original workspace.
    :param existing_heads: Import complete accepted DarcyWarp head records from an
        older run of the same inputs. Supported when SFR channel storage is disabled.
    :param resident_history: Keep accepted groundwater heads, storage state,
        and SFR endpoints on CUDA with bounded head-output staging. Defaults
        to enabled on CUDA with device routing.
    :param head_output_interval: Write every Nth accepted head and the final head.
    :param output_buffer_steps: Selected heads per resident staging buffer.
    :param outer_head_change_limit: Optional override of the outer stopping threshold
        in the model's length units when closure is mf6.
    :param closure: 'qualified' uses the tight physical criteria. 'mf6' also
        accepts a complete unshifted groundwater Newton correction within
        OUTER_DVCLOSE. SFR continues to use the coupled physical checks.
    :param checkpoint_interval: Resident checkpoint interval in accepted steps.
        None disables resident checkpoints. The direct path checkpoints each step.
    :param detailed_diagnostics: Include per-reach output. Defaults to compact
        reporting with resident history and detailed reporting with direct output.
    :param ignore_inactive_boundaries: Explicitly omit non-CHD list stress
        entries on excluded IDOMAIN cells; default is strict MF6 validation.
        Counts are reported by period and package. A .dw file uses the choice
        made during compilation.
    :param verbose: Print flushed import, setup, iteration and acceptance progress.
        False disables progress without changing numerical controls.
    :return: Report containing run metadata and accepted-step diagnostics.
    """
    started = perf_counter()
    progress = _ImportProgress(enabled=verbose)
    progress("Initialising Warp", device=device)
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    source = Path(model_directory).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()
    if source == output:
        raise ValueError("Use a separate output directory")
    use_setup = source.is_file() or source.suffix.lower() == '.dw' and not source.is_dir()
    if use_setup and not source.is_file():
        raise FileNotFoundError(source)
    if not use_setup and not (source / "mfsim.nam").is_file():
        raise FileNotFoundError(source / "mfsim.nam")
    if closure not in ("qualified", "mf6"):
        raise ValueError("closure must be qualified or mf6")
    if outer_head_change_limit is not None:
        if (closure != "mf6" or not np.isfinite(outer_head_change_limit)
                or outer_head_change_limit <= 0.):
            raise ValueError("An outer head-change override requires MF6 closure and a positive finite limit")
    if not isinstance(use_cuda_graphs, bool):
        raise ValueError("use_cuda_graphs must be True or False")
    options = dict(solver_options or {})
    from DARCY_WARP_PACKAGE.solvers.acceptance import verification_due
    from DARCY_WARP_PACKAGE.physics.inputs_3d import positive_integer

    verification_due(mode=acceptance_mode, interval=acceptance_interval, step=1)
    if resident_history is None:
        resident_history = str(device).startswith('cuda') and sfr_routing_backend == 'device'
    head_output_interval = positive_integer(value=head_output_interval, name="head_output_interval")
    output_buffer_steps = positive_integer(value=output_buffer_steps, name="output_buffer_steps")
    if checkpoint_interval is not None:
        checkpoint_interval = positive_integer(value=checkpoint_interval, name="checkpoint_interval")
        if not resident_history:
            raise ValueError("checkpoint_interval applies to resident history")
    nonlinear_diagnostics = detailed_diagnostics is True
    if detailed_diagnostics is None:
        detailed_diagnostics = not resident_history
    if sfr_routing_backend not in ('device', 'cpu'):
        raise ValueError('sfr_routing_backend must be device or cpu')
    if resident_history and not str(device).startswith('cuda'):
        raise ValueError('Resident history requires CUDA groundwater')
    reserved = {"unconfined", "npf_cell_type", "transient", "dt", "head_prev",
                "ss", "sy", "return_info", "top_elevation", "progress_callback",
                "acceptance_mode", "acceptance_interval", "acceptance_step", "_resident_head", "_initial_head_device"}
    if reserved.intersection(options):
        raise ValueError("Physical solver controls belong to the imported MF6 model")
    prepared = None
    if use_setup:
        from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup

        progress("Opening DarcyWarp setup", path=source)
        prepared = PreparedSetup(path=source)
        model, backtracking = prepared.model, prepared.backtracking
        outer_dvclose = prepared.outer_dvclose
        if ignore_inactive_boundaries is not None and ignore_inactive_boundaries != prepared.ignore_inactive_boundaries:
            raise ValueError('Recompile the DarcyWarp setup to change ignore_inactive_boundaries')
        ignore_inactive_boundaries = prepared.ignore_inactive_boundaries
    else:
        progress("Reading MF6 workspace", path=source)
        simulation = load_mf6_workspace(directory=source)
        progress("Translating static grid and properties")
        model = import_simulation(simulation)
        backtracking = _mf6_backtracking(simulation=simulation)
        outer_dvclose = _mf6_outer_dvclose(simulation=simulation) if closure == "mf6" else None
        ignore_inactive_boundaries = bool(ignore_inactive_boundaries)
    total_steps = sum(len(lengths) for transient, lengths in model.periods)
    has_transient = any(transient for transient, lengths in model.periods)
    progress("Imported model", name=model.name, shape=model.shape,
             cells=int(np.prod(model.shape)), active=int(model.active.sum()),
             convertible=int(model.cell_type.sum()), spacing=(model.dx, model.dy),
             periods=len(model.periods), steps=total_steps,
             units=f"{model.length_units}/{model.time_units}",
             packages=",".join(sorted({p.package_type.upper() for p in model.packages})))
    # Keep the native initial condition; report the state before any numerical
    # active-set recovery. Do not use reference output as an initial guess.
    active_head = model.initial[model.active]
    convertible = model.active & (model.cell_type != 0)
    thickness = (model.interfaces[:-1] - model.interfaces[1:])[model.active]
    initial_diagnostics = dict(
        head_min=float(active_head.min()), head_max=float(active_head.max()),
        thickness_min=float(thickness.min()), thickness_max=float(thickness.max()),
        conductivity_min=float(model.kx[model.active].min()),
        conductivity_max=float(model.kx[model.active].max()),
        initially_dry=int(np.count_nonzero(convertible & (model.initial <= model.interfaces[1:]))),
        initially_saturated=int(np.count_nonzero(convertible & (model.initial >= model.interfaces[:-1]))),
    )
    progress("Initial hydraulic state", **initial_diagnostics)
    explicit_newton = options.get("npf_newton_controls") is not None
    profile, options = _import_solver_options(model=model, device=device,
                                              precision=precision, solver_options=options)
    if not use_cuda_graphs and options.get("npf_kcycle_controls") is not None:
        options["npf_kcycle_controls"] = replace(options["npf_kcycle_controls"], use_cuda_graph=False)
    leading_steady = next((kper for kper, (transient, _) in enumerate(model.periods)
                           if transient), 0)
    from DARCY_WARP_PACKAGE.solver_profiles import profile_family

    family = profile_family(convertible=bool(convertible.any()),
                            steady=all(not transient for transient, _ in model.periods),
                            packages={package.package_type for package in model.packages})
    if closure == "qualified" and options["npf_newton_controls"].ims_outer_dvclose is not None:
        raise ValueError("Use closure='mf6' and outer_head_change_limit to select IMS stopping")
    authored_outer_dvclose = outer_dvclose
    if closure == "mf6":
        if outer_head_change_limit is not None:
            outer_dvclose = float(outer_head_change_limit)
        if outer_dvclose is None:
            raise ValueError("This prepared model has no IMS head-change limit. Supply outer_head_change_limit in model units or recompile from the MF6 workspace.")
        options["npf_newton_controls"] = replace(options["npf_newton_controls"], ims_outer_dvclose=outer_dvclose)
    steady_newton = options["npf_newton_controls"]
    if leading_steady and convertible.any() and not explicit_newton:
        shift, _ = _steady_continuation_scale(model=model)
        # A leading steady period poses the same unconfined equilibrium
        # problem as a standalone steady run. The subsequent STO solve
        # retains its own initial head, shift and nonlinear controls.
        steady_newton = replace(steady_newton, steady_initial_shift=shift)
    resolved = _serialisable_controls(options)
    resolved["closure"] = closure
    if closure == "mf6":
        resolved["authored_outer_dvclose"] = authored_outer_dvclose
    resolved["mf6_newton_under_relaxation"] = model.newton_under_relaxation
    progress("Benchmark profile", file=profile, precision=precision)
    progress("Resolved solver controls", krylov=options.get("npf_krylov_method"),
             preconditioner=options.get("npf_preconditioner"),
             restart=options.get("krylov_restart"),
             krylov_per_outer=options.get("max_cycles"), max_outer=options.get("max_outer"),
             sfr_cudss_first=options["npf_newton_controls"].sfr_cudss_first,
             initial_linear_shift=options["npf_newton_controls"].steady_initial_shift)
    progress("Reading stress-period schedules")
    schedules = _schedules(model=model) if prepared is None else prepared.schedules
    for package, unused_records, controls in schedules:
        if package.package_type == 'sfr':
            controls['routing_backend'] = sfr_routing_backend
    progress("Stress-period schedules ready")
    stream_settings = [controls for package, unused_records, controls in schedules
                       if package.package_type == "sfr"]
    if existing_heads is not None and any(controls["storage_weight"] is not None
                                         for controls in stream_settings):
        raise ValueError("An accepted SFR channel state is required when storage is enabled")
    from DARCY_WARP_PACKAGE.mf6_setup import workspace_physical_id
    physical_id = prepared.physical_id if prepared is not None else workspace_physical_id(
        model=model, schedules=schedules, ignore_inactive_boundaries=ignore_inactive_boundaries)
    prefix_scope = None
    if existing_heads is not None:
        from DARCY_WARP_PACKAGE.file_identity import verify_history
        prefix = Path(existing_heads).expanduser().resolve()
        original_report = prefix.parent / "darcywarp_report.json"
        origin = json.loads(original_report.read_bytes()) if original_report.is_file() else {}
        if origin.get("physical_model_id", physical_id) != physical_id:
            raise ValueError("Existing head history belongs to a different physical model")
        prefix_scope = verify_history(path=prefix, report=origin)
    head_path, partial_path, report_path, rejected_path, _, _ = _prepare_run_outputs(
        output, overwrite=overwrite, resume=resume, existing_heads=existing_heads,
        reference_head_file=reference_head_file, setup_file=source if prepared is not None else None)
    checkpoint = RunCheckpoint(output=output, model=model, physical_id=physical_id,
                               stream_settings=stream_settings, head_interval=head_output_interval)

    nz, ny, nx = model.shape
    previous = model.initial.copy()
    current_mask = None
    previous_forcing = None
    previous_ghb = False
    elapsed = 0.0
    import_seconds = perf_counter() - started
    model_assignment_seconds = 0.
    output_seconds = 0.
    steps = []
    excluded_boundaries = []
    recovered_step_count = 0
    history = None
    stream_history = None
    resident_storage_steps = 0
    mode = "r+b" if resume else "x+b"
    input_steps = nullcontext() if prepared is None else prepared.for_run(routing_backend=sfr_routing_backend)
    if closure == "mf6":
        checkpoint.identity.update(closure=closure, outer_dvclose=outer_dvclose)
    with input_steps as prepared_steps, partial_path.open(mode) as stream, checkpoint.journal.open(mode) as journal:
        restored_states = None
        start_period = start_step = 0
        if resume:
            steps, previous, restored_states = checkpoint.load(stream=stream, journal=journal)
        elif existing_heads is not None:
            steps, previous, restored_states = _recover_head_prefix(
                path=existing_heads, model=model, channel_count=len(stream_settings),
                stream=stream, journal=journal, checkpoint=checkpoint)
        if steps:
            recovered_step_count = len(steps)
            start_period, start_step = _checkpoint_position(model=model, steps=steps)
            elapsed = steps[-1]["totim"]
            progress("Recovered accepted state", accepted_steps=len(steps), totim=elapsed,
                     next_period=start_period + 1, next_step=start_step + 1)
        if resident_history:
            history = _CudaHeadHistory(capacity=output_buffer_steps, active=model.active,
                                       device=device, stream=stream)
            if detailed_diagnostics:
                stream_history = _CudaStreamHistory(capacity=output_buffer_steps, schedules=schedules)
        checkpointed_steps = len(steps)
        model_started = perf_counter()
        with WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=model.dx, dy=model.dy,
                               device=device, formulation="mf6_6_6_2_npf",
                               implementation="fast", solver="kcycle") as solver:
            solver._use_cuda_graphs = use_cuda_graphs
            solver._mf6_newton_under_relaxation = model.newton_under_relaxation
            solver._anchored_cell_head_tolerance_m = _regional_anchored_cell_head_tolerance(model=model)
            if closure == "mf6":
                solver._mf6_unshifted_trial_limit = authored_outer_dvclose
            if backtracking is not None:
                solver._mf6_backtracking = backtracking
            model_assignment_seconds += perf_counter() - model_started
            for kper, (transient, lengths) in enumerate(model.periods):
                if kper < start_period:
                    continue
                first_step = start_step if kper == start_period else 0
                progress("Translating stress period", period=f"{kper + 1}/{len(model.periods)}",
                         mode="transient" if transient else "steady", steps=len(lengths))
                translation_started = perf_counter()
                if prepared_steps is None:
                    diagnostics = {}
                    forcing = _stress_period(model=model, schedules=schedules, kper=kper,
                        ignore_inactive_boundaries=ignore_inactive_boundaries, diagnostics=diagnostics,
                        time_window=(elapsed, elapsed + float(lengths[first_step])))
                    timestep_forcing = _has_timestep_forcing(model=model, schedules=schedules, kper=kper)
                else:
                    forcing, diagnostics = prepared_steps.read(kper=kper, kstp=first_step)
                    timestep_forcing = len(lengths) - first_step > 1
                if diagnostics:
                    excluded_boundaries.append(dict(kper=kper + 1, packages=diagnostics))
                has_ghb = forcing["ghb_conductance"] is not None
                progress("Boundary translation complete",
                         chd=int(np.count_nonzero(forcing["bc_mask"])),
                         ghb=int(np.count_nonzero(forcing["ghb_conductance"])) if has_ghb else 0,
                         wel=len(forcing["wel_entries"] or ()) + len(forcing["reducing_wel_entries"] or ()),
                         drn=len(forcing["drn_entries"] or ()),
                         riv=len(forcing["riv_entries"] or ()),
                         evt=len(forcing["evt_entries"] or ()),
                         excluded=diagnostics)
                build_started = perf_counter()
                import_seconds += build_started - translation_started
                rebuild = (current_mask is None or current_mask is not forcing["bc_mask"]
                           and not np.array_equal(current_mask, forcing["bc_mask"]))
                progress("Building layered operator" if rebuild else "Updating boundary/source fields")
                if rebuild:
                    equation_inputs = {key: value for key, value in forcing.items()
                                       if key not in ("gross_ghb_entries", "gross_recharge")}
                    solver.build_from_layers(z_interfaces=model.interfaces,
                        kx_field=model.kx, ky_field=model.ky, kz_field=model.kz,
                        active=model.active, initial_head=previous, pass_through=model.pass_through, **equation_inputs)
                    if resident_history:
                        # The importer owns these inputs and replaces the session
                        # if CHD topology changes. Dynamic updates use its setters.
                        solver._importer_owned_session = solver._session
                    if restored_states is not None:
                        solver.restore_sfr_state(states=restored_states)
                        restored_states = None
                    current_mask = forcing["bc_mask"]
                elif forcing is not previous_forcing:
                    _update_forcing(solver=solver, forcing=forcing, previous=previous_forcing,
                                    previous_ghb=previous_ghb)
                previous_forcing = forcing
                previous_ghb = has_ghb
                operator_seconds = perf_counter() - build_started
                assembly_seconds = solver._layered_operator_assembly_seconds if rebuild else 0.
                boundary_update_seconds = 0.
                if has_transient and kper > 0:
                    boundary_update_seconds = operator_seconds - assembly_seconds
                model_assignment_seconds += operator_seconds - assembly_seconds - boundary_update_seconds
                progress("Operator ready", seconds=operator_seconds)
                pertim = sum(float(dt) for dt in lengths[:first_step])
                for kstp in range(first_step, len(lengths)):
                    dt = lengths[kstp]
                    assignment_started = perf_counter()
                    if kstp > first_step and timestep_forcing:
                        if prepared_steps is None:
                            forcing = _stress_period(model=model, schedules=schedules, kper=kper,
                                ignore_inactive_boundaries=ignore_inactive_boundaries,
                                time_window=(elapsed, elapsed + float(dt)))
                        else:
                            forcing, _ = prepared_steps.read(kper=kper, kstp=kstp)
                        if forcing is not previous_forcing:
                            previous_ghb = _update_forcing(solver=solver, forcing=forcing,
                                previous=previous_forcing, previous_ghb=previous_ghb)
                            previous_forcing = forcing
                    previous_device = None if history is None else history.latest
                    if previous_device is None:
                        solver.update_initial_head(initial_head=previous)
                    assignment_seconds = perf_counter() - assignment_started
                    state_update_seconds = 0.
                    if has_transient and steps:
                        state_update_seconds = assignment_seconds
                    else:
                        model_assignment_seconds += assignment_seconds
                    if kstp == 0:
                        state_update_seconds += boundary_update_seconds
                    controls = dict(options, unconfined=bool(model.cell_type.any()),
                                    npf_cell_type=model.cell_type, return_info=True,
                                    acceptance_mode=acceptance_mode, acceptance_interval=acceptance_interval,
                                    acceptance_step=len(steps) + 1)
                    if history is not None:
                        controls.update(_resident_head=True, _initial_head_device=previous_device)
                    if transient:
                        controls.update(transient=True, dt=float(dt),
                                        head_prev=previous if previous_device is None else previous_device,
                                        ss=model.ss, sy=model.sy)
                        resident_storage_steps += int(previous_device is not None)
                    else:
                        controls.update(transient=False)
                        if kper < leading_steady:
                            controls["npf_newton_controls"] = steady_newton
                        controls.pop("npf_device_native", None)
                    if verbose:
                        controls["progress_callback"] = progress
                    progress("Solving step", period=kper + 1, step=kstp + 1,
                             global_step=f"{len(steps) + 1}/{total_steps}",
                             dt=float(dt), totim=elapsed + float(dt),
                             device_native=controls.get("npf_device_native", False))
                    head, info = solver.solve(**controls)
                    metrics = info.get("device_final_metrics", {})
                    recovery = {name: info[name] for name in (
                        "head_refinements", "sparse_recovery_attempts", "sparse_recovery_updates",
                        "sparse_recovery_solves", "sparse_recovery_backends", "sparse_recovery_seconds",
                        "routed_sfr_recovery",
                        "local_regularised_updates",
                        "corrected_recovery_updates", "restored_recovery_checkpoint",
                        "physical_krylov_retry", "ptc_recovery_attempts", "ptc_recovery_updates",
                        "ptc_recovery_seconds", "dbd_recovery_attempts", "dbd_recovery_updates",
                        "rejected_updates", "rejected_direction_attempts") if name in info}
                    timing = {}
                    if "numerical_solution_seconds" in info:
                        step_assembly = assembly_seconds if kstp == 0 else 0.
                        setup_seconds = step_assembly + state_update_seconds
                        timing = dict(operator_assembly_seconds=step_assembly,
                            numerical_setup_seconds=setup_seconds + info["numerical_setup_seconds"],
                            numerical_solution_seconds=setup_seconds + info["numerical_solution_seconds"],
                            solution_retrieval_seconds=info["solution_retrieval_seconds"],
                            production_acceptance_seconds=info["production_acceptance_seconds"],
                            independent_acceptance_seconds=info["independent_acceptance_seconds"])
                    timing.update(acceptance_mode=info.get('acceptance_mode'),
                                  acceptance_safeguard=info.get('acceptance_safeguard'),
                                  independent_audit_performed=info.get('independent_audit_performed'))
                    if 'sfr_routing_transfers' in info:
                        timing['sfr_routing_transfers'] = info['sfr_routing_transfers']
                        timing['sfr_routing_work'] = info['sfr_routing_work']
                    if 'component_connectivity' in info:
                        timing['component_connectivity'] = info['component_connectivity']
                    if 'krylov_scalar_readbacks' in info:
                        timing['krylov_scalar_readbacks'] = info['krylov_scalar_readbacks']
                        timing['fgmres_graph_solves'] = info['fgmres_graph_solves']
                        timing['compact_krylov_solves'] = info['compact_krylov_solves']
                    if 'nonlinear_residual_evaluations' in info:
                        timing['nonlinear_residual_evaluations'] = info['nonlinear_residual_evaluations']
                    if has_transient:
                        multigrid = info.get("multigrid", {})
                        timing.update(state_update_seconds=state_update_seconds,
                                      steady_continuation_shift=controls["npf_newton_controls"].steady_initial_shift,
                                      workspace_reused=info.get("workspace_reused"),
                                      hierarchy_reused=multigrid.get("hierarchy_reused"),
                                      hierarchy_setup_seconds=multigrid.get("construction_seconds"),
                                      hierarchy_coefficients_refreshed=multigrid.get("coefficients_refreshed"),
                                      hierarchy_graph_captures=multigrid.get("graph_captures"),
                                      hierarchy_graph_replays=multigrid.get("graph_replays"))
                    progress("Step accepted" if info["converged"] else "Step FAILED",
                             reason=info.get("stop_reason"),
                             outer=info.get("outer_iterations"),
                             krylov=info.get("krylov_iterations"),
                             head_rms=metrics.get("head_residual_rms"),
                             relative_imbalance=metrics.get("relative_cell_imbalance"),
                             setup_seconds=info.get("setup_seconds"),
                             solve_seconds=info.get("seconds"),
                             total_seconds=info.get("public_total_seconds"))
                    if not info["converged"]:
                        workspace = solver._session._npf662_workspace_holder.get("workspace")
                        if history is not None:
                            history.flush()
                        if stream_history is not None:
                            stream_history.publish(steps=steps)
                        if history is not None:
                            head = head.numpy().reshape(model.shape)
                        rejected = dict(head=np.asarray(head, dtype=np.float64),
                                        active=model.active, fixed=forcing["bc_mask"])
                        if workspace is not None:
                            rejected["residual"] = workspace.residual.numpy().reshape(model.shape)
                            rejected["scaled_residual"] = workspace.rhs.numpy().reshape(model.shape)
                        np.savez(rejected_path, **rejected)
                        failed = dict(physical_model_id=physical_id, model=model.name, shape=list(model.shape),
                            device=device, precision_profile=precision,
                            benchmark_profile=profile, production_profile=family, stopping_policy=closure,
                  resolved_solver_controls=resolved,
                            initial_hydraulic_state=initial_diagnostics,
                            accepted_steps=len(steps), steps=steps, converged=False,
                            excluded_boundary_entries=excluded_boundaries,
                            failed_step=dict(kper=kper+1, kstp=kstp+1,
                                rejected_state_file=str(rejected_path),
                                stop_reason=info.get("stop_reason"),
                                final_metrics=metrics,
                                outer_iterations=info.get("outer_iterations"),
                                krylov_iterations=info.get("krylov_iterations"),
                                stalled_linear_solves=info.get("stalled_linear_solves"),
                                saturated_preconditioner_retries=info.get("saturated_preconditioner_retries"),
                                diagonal_preconditioner_retries=info.get("diagonal_preconditioner_retries"),
                                outer_history=info.get("outer_history"),
                                physical_acceptance=_numeric_summary(
                                    info.get("physical_acceptance")),
                                sfr_physical_acceptance=info.get('physical_acceptance', {}).get('sfr_physical_acceptance'),
                                balanced_nullspace_datum=_serialisable_controls(
                                    info.get("balanced_nullspace_datum", [])),
                                effective_solver_settings=info.get("effective_solver_settings"),
                                solver_setup_seconds=info.get("setup_seconds"),
                                solve_seconds=info.get("seconds"), **timing, **recovery),
                            model_construction_seconds=import_seconds + model_assignment_seconds,
                            run_seconds=perf_counter()-started)
                        report_path.write_text(json.dumps(_serialisable_controls(failed),
                            indent=2, allow_nan=False) + "\n")
                        raise RuntimeError(f"DarcyWarp failed at period {kper + 1}, "
                                           f"step {kstp + 1}: {info.get('stop_reason')}; "
                                           f"diagnostics: {report_path}")
                    pertim += float(dt)
                    elapsed += float(dt)
                    output_started = perf_counter()
                    step_number = len(steps) + 1
                    write_head = step_number % head_output_interval == 0 or step_number == total_steps
                    if history is None:
                        head = np.asarray(head, dtype=float)
                        if not np.all(np.isfinite(head[model.active]) &
                                      (np.abs(head[model.active]) < 1e20)):
                            raise RuntimeError("Solver returned invalid active heads")
                        if write_head:
                            _write_heads(stream, head, model.active, kstp + 1, kper + 1, pertim, elapsed)
                        output_seconds += perf_counter() - output_started
                    else:
                        history.capture(head=head, kstp=kstp + 1, kper=kper + 1,
                                        pertim=pertim, totim=elapsed, output=write_head)
                    steps.append(dict(kstp=kstp + 1, kper=kper + 1, dt=float(dt),
                                      totim=elapsed, transient=transient,
                                      converged=True, seconds=info.get("public_total_seconds"),
                                      operator_seconds=operator_seconds if kstp == 0 else 0.,
                                      reference_setup_seconds=info.get("reference_setup_seconds"),
                                      solver_setup_seconds=info.get("setup_seconds"),
                                      solve_seconds=info.get("seconds"),
                                      dry_projection_used=info.get("dry_projection_used", False),
                                      physical_acceptance=_numeric_summary(
                                          info.get("physical_acceptance")),
                                      balanced_nullspace_datum=_serialisable_controls(
                                          info.get("balanced_nullspace_datum", [])),
                                      head_precision=info.get("precision"),
                                      preconditioner_precision=info.get("multigrid", {}).get("precision"),
                                      effective_solver_settings=_serialisable_controls(
                                          info.get("effective_solver_settings", {})),
                                      final_metrics=_numeric_summary(metrics),
                                      outer_iterations=info.get("outer_iterations"),
                                      krylov_iterations=info.get("krylov_iterations"),
                                      stalled_linear_solves=info.get("stalled_linear_solves", 0),
                                      saturated_preconditioner_retries=info.get("saturated_preconditioner_retries", 0),
                                      diagonal_preconditioner_retries=info.get("diagonal_preconditioner_retries", 0),
                                      budget=_numeric_summary(info.get("budget")),
                                      sources=_numeric_summary(info.get("source_budgets")),
                                      reducing_wel=_numeric_summary(info.get("reducing_wel_budget")),
                                      evt=_numeric_summary(info.get("evt_budget")),
                                      sfr=_numeric_summary(info.get("sfr_budget")),
                                      drn=_numeric_summary(info.get("drn_budget")),
                                      riv=_numeric_summary(info.get("riv_budget")), **timing, **recovery))
                    _report_gross_inputs(row=steps[-1], forcing=forcing, head=head)
                    if "sfr_results" in info:
                        if detailed_diagnostics:
                            steps[-1]["sfr_reaches"] = _sfr_step_output(schedules=schedules, results=info["sfr_results"])
                        steps[-1]['sfr_physical_acceptance'] = info['physical_acceptance']['sfr_physical_acceptance']
                    elif info.get('sfr_output_resident'):
                        steps[-1]['sfr_physical_acceptance'] = info['physical_acceptance']['sfr_physical_acceptance']
                        if stream_history is not None:
                            workspace = solver._session._npf662_workspace_holder['workspace']
                            stream_history.capture(step=len(steps) - 1, routers=workspace.sfr_routers,
                                                   packages=solver._session.sfr_packages)
                            if len(stream_history.indices) == stream_history.capacity:
                                stream_history.publish(steps=steps)
                    if nonlinear_diagnostics and "outer_history" in info:
                        steps[-1]["outer_history"] = info["outer_history"]
                        steps[-1]["linear_history"] = info.get("linear_history", [])
                    if history is not None:
                        if checkpoint_interval and (
                                step_number % checkpoint_interval == 0 or step_number == total_steps):
                            history.flush()
                            if stream_history is not None:
                                stream_history.publish(steps=steps)
                            checkpoint.save_batch(
                                stream=stream, journal=journal,
                                records=_serialisable_controls(steps[checkpointed_steps:]),
                                head=history.latest.numpy().reshape(model.shape),
                                channel_states=solver.sfr_state())
                            checkpointed_steps = step_number
                        continue
                    if has_transient:
                        state_started = perf_counter()
                        previous = head.copy()
                        retention_seconds = perf_counter() - state_started
                        if "numerical_solution_seconds" in steps[-1]:
                            steps[-1]["numerical_solution_seconds"] += retention_seconds
                            steps[-1]["solution_retrieval_seconds"] += retention_seconds
                    else:
                        previous = head.copy()
                    checkpoint.save(stream=stream, journal=journal,
                                    record=_serialisable_controls(steps[-1]), head=previous,
                                    channel_states=solver.sfr_state())
        if history is not None:
            history.flush()
            output_seconds += history.output_seconds
        if stream_history is not None:
            stream_history.publish(steps=steps)
    report = dict(model=model.name, shape=list(model.shape), device=device, use_cuda_graphs=use_cuda_graphs,
                  sfr_topology=_sfr_output_topology(schedules=schedules),
                  active_cells=int(model.active.sum()), import_seconds=import_seconds,
                  model_construction_seconds=import_seconds + model_assignment_seconds,
                  head_output_seconds=output_seconds,
                  precision_profile=precision,
                  benchmark_profile=profile, production_profile=family, stopping_policy=closure,
                  resolved_solver_controls=resolved,
                  initial_hydraulic_state=initial_diagnostics,
                  ignore_inactive_boundaries=bool(ignore_inactive_boundaries),
                  excluded_boundary_entries=excluded_boundaries,
                  length_units=model.length_units, time_units=model.time_units,
                  head_file=str(head_path), physical_model_id=physical_id, accepted_steps=len(steps),
                  recovered_history_verification=prefix_scope,
                  gross_package_scope=("original contributions" if prepared is None or prepared.gross_budget_version
                                      else "legacy prepared setup: co-located GHB and signed recharge may be aggregated"), steps=steps,
                  recovered_step_count=recovered_step_count,
                  checkpoint_file=str(checkpoint.path) if checkpoint.path.exists() else None,
                  run_seconds=perf_counter() - started,
                  head_output_interval=head_output_interval,
                  detailed_diagnostics=detailed_diagnostics,
                  output_scope="MF6 binary heads and scalar package budgets")
    if history is not None:
        report['resident_history'] = dict(
            device_storage_steps=resident_storage_steps, accepted_device_heads=history.accepted,
            written_device_heads=history.output_count, output_history_downloads=history.downloads,
            output_history_wait_seconds=history.download_seconds, allocated_head_bytes=history.allocated_bytes,
            device_stream_report_steps=0 if stream_history is None else stream_history.total_steps,
            output_stream_downloads=0 if stream_history is None else stream_history.downloads,
        )
    if prepared is not None:
        report["setup_file"] = str(source)
        report["setup_id"] = prepared.id
    from DARCY_WARP_PACKAGE.file_identity import stream_sha256
    from DARCY_WARP_PACKAGE.validation._provenance import write_record
    with partial_path.open("rb") as stream:
        report["head_history"] = dict(bytes=partial_path.stat().st_size, sha256=stream_sha256(stream=stream))
    partial_path.rename(head_path)
    report["run_seconds"] = perf_counter() - started
    if reference_head_file is not None:
        report["reference_comparison"] = {"status": "pending"}
    write_record(path=report_path, data=_serialisable_controls(report))
    if reference_head_file is not None:
        try:
            comparisons, outcome = _compare_optional_heads(model=model, reference_path=reference_head_file,
                                                           head_path=head_path)
            report["head_comparison"] = comparisons
            report["reference_comparison"] = outcome
        except (OSError, ValueError, EOFError, struct.error, OverflowError) as error:
            report["reference_comparison"] = dict(status="invalid_reference", reason=str(error))
        write_record(path=report_path, data=_serialisable_controls(report))
    progress("Run complete", accepted_steps=len(steps), seconds=report["run_seconds"],
             head_file=head_path, report=report_path)
    return report


def _compare_optional_heads(*, model, reference_path, head_path):
    """Compare published solver heads on the common numerical cells and times.

    :param model: Original physical grid and active mask.
    :param reference_path: Optional native HDS.
    :param head_path: Published DarcyWarp HDS.
    :return: Per-time metrics and a separate coverage outcome.
    """
    from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
    from DARCY_WARP_PACKAGE.mf6_setup import resolved_path

    rows = []
    unmatched = 0
    with resolved_path(path=reference_path).open("rb") as reference_stream, head_path.open("rb") as actual_stream:
        reference = HeadRecords(stream=reference_stream, shape=model.shape)
        actual = HeadRecords(stream=actual_stream, shape=model.shape)
        for key in sorted(reference.times.keys() & actual.times.keys(), key=_step_order):
            if not np.isclose(reference.times[key], actual.times[key], rtol=1e-7, atol=1e-12):
                raise ValueError(f"Reference elapsed time differs at {key}")
            expected = reference.read(step=key)
            calculated = actual.read(step=key)
            native_valid = np.isfinite(expected) & (np.abs(expected) < 1e20)
            dw_valid = np.isfinite(calculated) & (np.abs(calculated) < 1e20)
            missing = int(np.count_nonzero(model.active & (native_valid != dw_valid)))
            unmatched += missing
            common = model.active & native_valid & dw_valid
            delta = calculated[common] - expected[common]
            wet = common & ((model.cell_type == 0) |
                            ((expected > model.interfaces[1:]) & (calculated > model.interfaces[1:])))
            wet_delta = calculated[wet] - expected[wet]
            rows.append(dict(kstp=key[0]+1, kper=key[1]+1, compared_cells=int(delta.size),
                             unmatched_active_sentinels=missing,
                             rmse=float(np.sqrt(np.mean(delta**2))) if delta.size else None,
                             max_abs=float(np.max(np.abs(delta))) if delta.size else None,
                             wet_rmse=float(np.sqrt(np.mean(wet_delta**2))) if wet_delta.size else None,
                             wet_max_abs=float(np.max(np.abs(wet_delta))) if wet_delta.size else None))
    status = "complete"
    if not rows:
        status = "no_common_times"
    elif unmatched or len(rows) != len(actual.times):
        status = "partial_coverage"
    return rows, dict(status=status, matched_times=len(rows), written_times=len(actual.times),
                      unmatched_active_sentinels=unmatched)


def _step_order(step):
    """Sort a zero-based (kstp, kper) pair chronologically.

    :param step: FloPy timestep/period pair.
    """
    return step[1], step[0]
