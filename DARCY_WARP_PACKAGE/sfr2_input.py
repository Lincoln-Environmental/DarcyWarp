# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the supported non-parameter legacy SFR2 input records without running MODFLOW."""

import shutil
import warnings
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _records(path):
    for line in path.read_text().splitlines():
        words = line.partition("#")[0].partition("!")[0].split()
        if words:
            yield words


def _table(path, count):
    rows = list(islice(_records(path), max(0, count)))
    data = np.array([row[:2] for row in rows], np.float32)
    if (
        count < 1
        or data.shape != (count, 2)
        or not np.isfinite(data).all()
        or (np.diff(data[:, 0]) <= 0).any()
    ):
        raise ValueError(f"Invalid TABFILES records in {path}")
    return data


def table_rate(data, end, duration, *, stream=False):
    """Stepwise time average using FLOWTERP / RATETERP endpoint rules."""
    start = end - duration
    times, rates = data.T
    i = max(0, int(np.searchsorted(times, start, side="right")) - 1)
    # FLOWTERP and RATETERP clip a step crossing the final record before
    # switching to the last value on the following step.
    if start < times[0] or start > times[-1] or (not stream and start == times[-1]):
        return float(rates[i])
    if start == times[-1]:
        return 0.0
    end = min(end, times[-1])
    j = max(i + 1, int(np.searchsorted(times, end)))
    edges = np.r_[start, times[i + 1 : j], end]
    return float(np.dot(np.diff(edges), rates[i:j]) / duration)


def steps(dis):
    """Use BAS7's REAL clock, including its roundoff at TABFILES boundaries."""
    time = np.float32(0.0)
    for p, (length, count, factor) in enumerate(zip(dis.perlen.array, dis.nstp.array, dis.tsmult.array)):
        dt = length / np.float32(count)
        if factor != 1:
            dt = np.float32(
                length * (np.float32(1) - factor) / (np.float32(1) - np.float32(factor ** int(count)))
            )
        if count < 1 or factor <= 0.0 or not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Invalid time discretization in period {p + 1}")
        for k in range(int(count)):
            time = np.float32(time + dt)
            yield p, k, time, dt
            dt = np.float32(dt * factor)


def load_legacy(path):
    """Normalise Windows paths and load the supported flow and stress packages."""
    import flopy

    path = Path(path).resolve()
    units, files = {}, {}
    entries = []
    allowed = {
        "LIST",
        "GLOBAL",
        "DIS",
        "BAS6",
        "SFR",
        "UZF",
        "LAK",
        "SIP",
        "DE4",
        "GMG",
        "LPF",
        "UPW",
        "NWT",
        "PCG",
        "OC",
        "GAGE",
        "GHB",
        "DRN",
        "RIV",
        "CHD",
        "RCH",
        "EVT",
        "WEL",
        "DATA",
        "DATA(BINARY)",
    }
    for kind, unit, name, *_ in _records(path):
        kind = kind.upper()
        kind = {"UZF1": "UZF", "LAK3": "LAK"}.get(kind, kind)
        if kind not in allowed:
            raise NotImplementedError(f"Unsupported package in legacy SFR2 run: {kind}")
        source = path.parent / name.replace("\\", "/")
        if not source.exists() and source.parent.name == path.parent.name:
            source = path.parent / source.name
        files[kind] = units[int(unit)] = source
        entries.append((kind, unit, source))
    aquifer = "UPW" if "UPW" in files else "LPF"
    surface = {"SFR", "UZF", "LAK"} & files.keys()
    if not surface:
        raise ValueError("Require SFR, UZF or LAK in the name file")
    packages = {"DIS", "BAS6", aquifer} | surface
    if not packages <= files.keys() or {"LPF", "UPW"} <= files.keys():
        raise ValueError("Require DIS, BAS6 and exactly one of LPF or UPW")
    packages.update({"GHB", "DRN", "RIV", "CHD", "RCH", "EVT"} & files.keys())
    smoothing = 1.0e-5
    if aquifer == "UPW":
        if "NWT" not in files:
            raise ValueError("Require an NWT control file with UPW")
        smoothing = float(next(_records(files["NWT"]))[3])
        if not 0.0 < smoothing < 0.5:
            raise ValueError("Invalid NWT THICKFACT")
    wells = []
    # WEL7 in NWT 1.3.0 sets 0.1 as both the default and the minimum.
    ramp = np.float32(0.1)
    if "WEL" in files:
        records = iter(_records(files["WEL"]))
        words = next(records)
        tab = None
        if words[0].upper() == "OPTIONS":
            for record in records:
                key = record[0].upper()
                if key == "END":
                    break
                if key in ("PHIRAMP", "SPECIFY"):
                    ramp = max(ramp, np.float32(record[1]))
                elif key == "TABFILES":
                    tab = record
                else:
                    raise NotImplementedError(f"Unsupported WEL option {key}")
            words = next(records)
        if words[0].upper() == "TABFILES":
            tab = words
            words = next(records)
        if tab is not None:
            if int(next(records)[0]) < 1:
                raise ValueError("WEL TABFILES requires a positive initial ITMP")
            for _ in range(int(tab[1])):
                unit, count, layer, row, col = map(int, next(records)[:5])
                wells.append(((layer - 1, row - 1, col - 1), _table(units[unit], count)))
        else:
            packages.add("WEL")
            second = next(records)
            if second[0].upper() == "SPECIFY":
                ramp = max(ramp, np.float32(second[1]))
    for record in _records(files["SFR"]) if "SFR" in files else ():
        if record[0].lstrip("-+").isdigit():
            break
        if "LOSSFACTOR" in (x.upper() for x in record):
            raise NotImplementedError("SFR2 LOSSFACTOR requires asymmetric bed conductivity")
        if record[0].upper() not in (
            "OPTIONS",
            "END",
            "TABFILES",
            "REACHINPUT",
            "TRANSROUTE",
        ):
            raise NotImplementedError(f"Unsupported SFR2 option {record[0]}")
    # FloPy needs the NWT reader for the OPTIONS block even in the 2005 distribution.
    with TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The program .* does not exist or is not executable.*")
        names = []
        for kind, unit, source in entries:
            if kind == "UZF" and aquifer == "UPW":
                # NWT 1.3 obtains K from UPW for both 0 and -2. FloPy
                # expects an additional VKS array for the older 0 syntax.
                lines = source.read_text().splitlines()
                for j, line in enumerate(lines):
                    tokens = line.split()
                    if len(tokens) >= 8 and tokens[0].isdigit():
                        if tokens[1] == "0":
                            tokens[1] = "-2"
                            lines[j] = " ".join(tokens)
                            source = Path(directory) / "nwt.uzf"
                            source.write_text("\n".join(lines) + "\n")
                        break
            # FloPy splits name-file records on whitespace. Use a simple local
            # name when an otherwise valid parent directory contains spaces.
            if any(c.isspace() for c in str(source)):
                local = Path(directory) / f"unit_{int(unit)}"
                if source.is_file() and kind in packages:
                    shutil.copyfile(source, local)
                source = local.name
            names.append(f"{kind} {unit} {source}")
        staging = Path(directory) / "legacy.nam"
        staging.write_text("\n".join(names) + "\n")
        model = flopy.modflow.Modflow.load(
            staging.name,
            model_ws=directory,
            version="mfnwt",
            load_only=sorted(packages),
            check=False,
            forgive=False,
        )
    model.lake_tables = {}
    lak = model.get_package("LAK")
    if lak is not None and lak.tabdata:
        for lake, unit in enumerate(lak.iunit_tab, start=1):
            model.lake_tables[lake] = np.array([r[:3] for r in _records(units[int(unit)])], dtype=float)
    sfr = model.get_package("SFR")
    if sfr is not None and (
        sfr.nsfrpar or sfr.irtflg < 0 or len(sfr.reach_data) != abs(sfr.nstrm) or sfr.isfropt not in range(6)
    ):
        raise NotImplementedError("Require non-parameter SFR2 with IRTFLG>=0 and ISFROPT=0..5")
    prop = model.get_package(aquifer)
    if (
        np.any(prop.layavg.array != 0)
        or np.any(prop.laytyp.array < 0)
        or getattr(prop, "storagecoefficient", False)
    ):
        raise NotImplementedError("Require harmonic K, nonnegative LAYTYP and specific storage")
    tables = {}
    for seg, entry in sfr.tabfiles_dict.items() if sfr is not None else ():
        unit = entry.get("inunit", entry.get("inuit"))
        tables[seg] = _table(units[unit], entry["numval"])
    return model, smoothing, float(ramp), wells, tables


def segment_order(segments, lakes=()):
    """The routing DAG contains ordinary outfalls, managed splits and lake nodes."""
    parents = {int(seg.nseg): [] for seg in segments}
    if len(parents) != len(segments) or min(parents, default=1) < 1:
        raise ValueError("Invalid or duplicate SFR2 segment")
    lake_ids = {-int(i) for i in lakes}
    required = {int(x) for seg in segments for x in (seg.iupseg, seg.outseg) if x < 0}
    if not required.issubset(lake_ids):
        raise ValueError("Provide lakes indexed by the positive LAK numbers of all negative links")
    parents.update({i: [] for i in lake_ids})
    controls = {i: [] for i in parents}
    for seg in segments:
        for target in (seg.outseg, seg.iupseg):
            if target and target not in parents:
                raise ValueError("Unknown SFR2 connection")
        if seg.outseg:
            parents[int(seg.outseg)].append(int(seg.nseg))
        if seg.iupseg:
            controls[int(seg.iupseg)].append(int(seg.nseg))
    needs = {i: set(t) for i, t in parents.items()}
    for i, targets in controls.items():
        targets.sort()
        for j in targets:
            needs[j].add(i)
    levels, done = [], set()
    while len(done) < len(needs):
        batch = sorted(s for s, incoming in needs.items() if s not in done and done.issuperset(incoming))
        if not batch:
            raise ValueError("Cycle in SFR2 network")
        levels.append(batch)
        done.update(batch)
    return levels, parents, controls


def reach_data(model, order, period):
    """Interpolate endpoints at reach centres and preserve first-period-only properties."""
    sfr = model.sfr
    initial = {seg.nseg: seg for seg in sfr.segment_data[0]}
    current = {seg.nseg: seg for seg in sfr.segment_data[period]}
    if set(current) != set(order) or len(current) != sfr.nss:
        raise ValueError("Missing segment definition")
    rows = sfr.reach_data
    data, lengths, inflows = [], [], []
    for number in order:
        seg, first = current[number], initial[number]
        if (
            seg.outseg != first.outseg
            or seg.iupseg != first.iupseg
            or seg.icalc != first.icalc
            or seg.icalc not in range(5)
        ):
            raise NotImplementedError("Require fixed segment topology and ICALC=0..4")
        if seg.iupseg > 0 and (seg.iprior not in (0, -1, -2, -3) or (seg.iprior == -2 and seg.flow > 1.0)):
            raise ValueError("Invalid IPRIOR or diversion fraction")
        group = np.sort(rows[rows.iseg == number], order="ireach")
        n = len(group)
        if not n or not np.array_equal(group.ireach, np.arange(1, n + 1)):
            raise ValueError("Reaches must be numbered consecutively from 1")
        length = group.rchlen.astype(float)
        if np.any(length <= 0.0):
            raise ValueError("Reach lengths must be positive")
        lengths.append(n)
        fraction = (length.cumsum() - 0.5 * length) / length.sum()
        cells = np.ravel_multi_index((group.k, group.i, group.j), model.bas6.ibound.array.shape)

        def interpolate(record, name, end=None, fraction=fraction):
            a = record[name + "1" if end is None else name]
            b = record[name + "2" if end is None else end]
            return a + (b - a) * fraction

        m = int(seg.icalc)
        option = sfr.isfropt
        uz = option >= 2
        if uz and m not in (1, 2):
            raise NotImplementedError("Unsaturated SFR2 requires ICALC=1 or 2")
        geometry = first if uz else seg
        if option in (0, 4, 5):
            top = interpolate(geometry, "elevup", "elevdn")
            thickness = interpolate(geometry, "thickm")
            slope = np.full(n, (geometry.elevup - geometry.elevdn) / length.sum())
            bed_k = interpolate(seg, "hcond")
        else:
            top, slope, thickness, bed_k = (
                group[key].astype(float) for key in ("strtop", "slope", "strthick", "strhc1")
            )
        width = interpolate(geometry, "width") if m <= 1 else np.zeros(n)
        depth = interpolate(seg, "depth") if m == 0 else np.zeros(n)
        if (
            np.any(thickness <= 0.0)
            or np.any(bed_k < 0.0)
            or np.any(depth < 0.0)
            or (m <= 1 and np.any(width <= 0.0))
            or min(seg.flow, seg.runoff, seg.pptsw, seg.etsw) < 0.0
        ):
            raise ValueError("Invalid SFR2 geometry or negative forcing")
        manning = np.zeros((n, 2))
        if m in (1, 2):
            if np.any(slope <= 0.0) or seg.roughch <= 0.0 or (m == 2 and seg.roughbk <= 0.0):
                raise ValueError("Manning routing requires positive slope and roughness")
            factor = float(sfr.const) * np.sqrt(slope)
            manning[:, 0] = factor / seg.roughch
            if m == 2:
                manning[:, 1] = factor / seg.roughbk
        section = np.zeros((n, 8, 2))
        table = np.ones((1, 3))
        if m == 2:
            cross = sfr.channel_geometry_data.get(period, {}).get(number)
            if cross is None:
                cross = sfr.channel_geometry_data[0][number]
            section[:] = np.asarray(cross).T
        power = np.tile([seg.cdpth, seg.fdpth, seg.awdth, seg.bwdth], (n, 1))
        if m == 3 and (np.any(power[:, :3] <= 0.0) or seg.bwdth < 0.0):
            raise ValueError("Invalid power-law rating")
        if m == 4:
            table = np.asarray(sfr.channel_flow_data[period][number]).T
            if len(table) < 2 or np.any(table <= 0.0) or np.any(np.diff(table[:, :2], axis=0) <= 0.0):
                raise ValueError("Expected positive flow-depth-width values with increasing flow and depth")
        soil = np.zeros((n, 4))
        initial_water = np.zeros(n)
        if uz:

            def property_values(field, first=first, option=option, group=group):
                return interpolate(first, field) if option >= 4 else group[field].astype(float)

            saturated, theta, exponent = map(property_values, ("thts", "thti", "eps"))
            prop = model.get_package("UPW") or model.get_package("LPF")
            if np.any(prop.laytyp.array[group.k] == 0):
                raise ValueError("Unsaturated reaches require convertible host cells")
            residual = saturated - prop.sy.array.ravel()[cells]
            if option in (2, 4):
                conductivity = prop.vka.array.ravel()[cells]
                ratio = prop.layvka.array[group.k] != 0
                conductivity[ratio] = prop.hk.array.ravel()[cells][ratio] / conductivity[ratio]
            else:
                conductivity = property_values("uhc")
            if (
                np.any(residual < 0.0)
                or np.any(saturated <= residual)
                or np.any(saturated > 1.0)
                or np.any(theta > saturated)
                or np.any(exponent <= 1.0)
                or np.any(conductivity <= 0.0)
            ):
                raise ValueError("Invalid SFR2 soil properties")
            soil[:] = np.column_stack((residual, saturated, exponent, conductivity))
            initial_water = np.maximum(residual, theta)
        lateral = length[:, None] * [seg.runoff / length.sum(), seg.pptsw, seg.etsw]
        data.append(
            {
                "cell": cells,
                "method": np.full(n, m),
                "length": length,
                "top": top,
                "thickness": thickness,
                "bed_k": bed_k,
                "width": width,
                "depth": depth,
                "manning": manning,
                "section": section,
                "power": power,
                "points": np.full(n, len(table)),
                "lateral": lateral,
                "soil": soil,
                "initial_water": initial_water,
                "table": np.tile(table[None], (n, 1, 1)),
            }
        )
        inflows.append(seg.flow)
    points = max(chunk["table"].shape[1] for chunk in data)
    for chunk in data:
        padding = points - chunk["table"].shape[1]
        chunk["table"] = np.pad(chunk["table"], ((0, 0), (0, padding), (0, 0)))
    values = {key: np.concatenate([chunk[key] for chunk in data]) for key in data[0]}
    if len(values["cell"]) != len(rows) or not all(np.isfinite(a).all() for a in values.values()):
        raise ValueError("Invalid SFR2 reach or incomplete segment coverage")
    return values, np.asarray(lengths), np.array(inflows, dtype=float)
