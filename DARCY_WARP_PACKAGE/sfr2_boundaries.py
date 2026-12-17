# SPDX-License-Identifier: AGPL-3.0-or-later
"""Period forcing in native units. Retain coincident entries for scalar replay."""

import numpy as np

from .sfr2_input import table_rate


def stresses(model, mapping, period, wells, end, dt, dry=None):
    result = {name: [] for name in ("wel", "ghb", "drn", "riv")}
    shape = mapping.a.shape

    def add(name, cell, *args):
        if mapping.a.active[mapping.owners.ravel()[cell]] > 0:
            result[name].append((np.unravel_index(cell, mapping.shape), *args))

    for name in result:
        package = model.get_package(name.upper())
        if package is None:
            continue
        rows = package.stress_period_data[period]
        if rows is None or not len(rows):
            continue
        for r in rows:
            cell = np.ravel_multi_index((r.k, r.i, r.j), shape)
            if name == "wel":
                add(name, mapping.well(cell), float(r.flux))
            else:
                fields = {"ghb": ("bhead",), "drn": ("elev",), "riv": ("stage", "rbot")}[name]
                for i, weight in zip(*mapping.children(cell), strict=True):
                    add(name, i, weight * float(r.cond), *(float(r[f]) for f in fields))
    result["rch"] = []
    result["evt"] = []
    for name in ("rch", "evt"):
        package = model.get_package(name.upper())
        if package is None:
            continue
        is_rch = name == "rch"
        option = package.nrchop if is_rch else package.nevtop
        if option not in (1, 2, 3):
            raise ValueError("Unsupported areal package layer selection")
        fields = ("rech",) if is_rch else ("evtr", "surf", "exdp")
        records = [getattr(package, f)[period].array.astype(float).ravel() for f in fields]
        values = np.asarray(records)[:, mapping.parent]
        values[0] *= mapping.plan.areas
        if option == 1:
            layer = np.zeros(mapping.plan.n, dtype=int)
        elif option == 2:
            layer = (package.irch if is_rch else package.ievt)[period].array.ravel()[mapping.parent]
        else:
            present = mapping.a.active != 0
            if dry is not None:
                present &= ~dry
            layer = present[mapping.owners].argmax(axis=0)
        if not is_rch and np.any((values[0] < 0) | (values[2] <= 0)):
            raise ValueError("Invalid ET or extinction depth")
        for i in np.flatnonzero(values[0]):
            if not 0 <= layer[i] < shape[0]:
                raise ValueError("Areal stress layer outside grid")
            add(name, layer[i] * mapping.plan.n + i, *values[:, i])

    for idx, table in wells:
        add("wel", mapping.well(np.ravel_multi_index(idx, shape)), table_rate(table, end, dt))
    return {k + "_entries": v for k, v in result.items()}


def forcing(entries, shape):
    rates = np.zeros((np.prod(shape), 3))
    for idx, c, h in entries["ghb_entries"]:
        i = np.ravel_multi_index(idx, shape)
        rates[i, 0] += c * h
        rates[i, 1] += c
    for idx, q in entries["rch_entries"]:
        rates[np.ravel_multi_index(idx, shape), 0] += q
    for idx, q in entries["wel_entries"]:
        i = np.ravel_multi_index(idx, shape)
        rates[i, 2 if q < 0 else 0] += q
    return rates


def chd(model, period, end, mapping):
    dis = model.dis
    alpha = np.clip(
        (end - dis.perlen.array[:period].astype(float).sum()) / dis.perlen.array[period], 0.0, 1.0
    )
    values = {}
    rows = model.chd.stress_period_data[period]
    if rows is not None:
        for r in rows:
            cell = np.ravel_multi_index((r.k, r.i, r.j), mapping.a.shape)
            head = float(r.shead) + alpha * (float(r.ehead) - float(r.shead))
            for idx in mapping.children(cell)[0]:
                values[idx] = head
    return np.array(list(values), dtype=int), np.array(list(values.values()))
