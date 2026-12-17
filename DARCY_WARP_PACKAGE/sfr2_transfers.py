# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project the accepted reach ledger onto the common stream scalar network."""

import numpy as np

from .transport_receipts import WaterPackageEntries


def transfers(stream):
    b = stream.endpoint
    n = len(stream.cells)
    first = 2 * n if stream.r.unsat else n
    uz = stream.uzf
    lake = stream.lake
    width = len(uz.cell) if uz is not None else 0
    last = first + 3 * width
    count = last + (len(lake.cell) if lake is not None else 0)
    cells = np.empty(count, dtype=int)
    cells[:n] = stream.cells
    if stream.r.unsat:
        cells[n:first] = stream.cells
    rates = np.zeros(count)
    rates[:n] = b["recharge"]
    labels = [f"sfr2:{i}" for i in range(n)]
    edges = [[] for _ in range(count)]
    incoming = np.zeros(count)
    outlet = np.zeros(count)
    volumes = np.zeros(count)
    evap = np.zeros(count)
    evap[:n] = b["evaporation"]
    runoff = np.zeros(count)
    runoff[:n] = stream.values["lateral"][:, 0]
    external = np.zeros(count)

    def link(i, j, q):
        edges[i].append((j, q))
        incoming[j] += q

    for i, j, q in stream.connections(b):
        if j is None:
            outlet[i] += q
        else:
            link(i, j, q)
    # The optional historical first-step reset is an explicit export from
    # the water inventory. It carries the mixed scalar out with it.
    outlet[:n] += b["startup_reset_rate"]
    external[:n] = b["mean_inflow"] - incoming[:n]
    volumes[:n] = b["channel_storage"]
    if stream.r.unsat:
        labels.extend(f"uz:{i}" for i in range(n))
        volumes[n:first] = b["storage"]
        for i in range(n):
            # A newly submerged column drains its old inventory directly
            # while channel water can simultaneously gain from groundwater.
            if stream.segment[i] < 0:
                continue
            if stream.disconnected_cells[i]:
                rates[i + n] = b["recharge"][i]
                rates[i] = 0.0
                link(i, i + n, b["infiltration"][i])
            else:
                rates[i] = b["infiltration"][i]
                rates[i + n] = b["recharge"][i] - rates[i]
    if uz is not None:
        # Separate storage from overland bypass. Aquifer ET is a distinct
        # extraction so that it cannot cancel recharge in the same cell.
        cells[first:last] = np.tile(uz.cell, 3)
        for label in ("uzf", "runoff", "gwet"):
            labels.extend(f"{label}:{i}" for i in range(width))
        volumes[first : first + width] = uz.storage
        rates[first:last] = np.r_[uz.recharge, -uz.seepage, -uz.groundwater_et]
        external[first : first + width] = uz.infiltration
        external[first + width : first + 2 * width] = uz.rejected
        evap[first : first + width] = uz.soil_et
        outlet[first + 2 * width : last] = uz.groundwater_et
        for dest in np.unique(uz.destination):
            idx = np.flatnonzero(uz.destination == dest)
            if not dest:
                outlet[first + width + idx] = uz.runoff[idx]
                continue
            lo, hi = stream.offsets[stream.order.index(dest) : stream.order.index(dest) + 2]
            length = stream.values["length"][lo:hi]
            # Use one junction for all runoff to a segment. This keeps
            # connection storage linear in the number of columns and reaches.
            joint = first + width + idx[0]
            for j in idx[1:]:
                link(first + width + j, joint, uz.runoff[j])
            total = uz.runoff[idx].sum()
            for i, share in enumerate(length / length.sum(), start=lo):
                link(joint, i, total * share)
            if dest < 0:
                external[lo] = max(0.0, external[lo] - total)
    if lake is not None:
        cells[last:] = lake.cell
        labels.extend(f"lak:{k}:{j}" for j, k in enumerate(lake.lake))
        outlet[stream.lak.rows] += lake.withdrawal
        rates[last:] = lake.leakage - lake.to_soil
        for j, q in enumerate(lake.leakage):
            i = stream.lak.rows[lake.lake[j] - 1]
            if lake.to_soil[j] > 0:
                soil = first + stream.lak.soil[j]
                external[soil] = 0.0
                link(i, soil, lake.to_soil[j])
            elif q >= 0:
                link(i, last + j, q)
            else:
                link(last + j, i, -q)
    meta = []
    for i, links in enumerate(edges):
        meta.append(
            {
                "package_index": 0,
                "reach_index": i,
                "downstream_reaches": tuple(j for j, q in links),
                "connection_rates": tuple(q for j, q in links),
                "external_inflow_rate": external[i],
                "rainfall_rate": b["precipitation"][i] if i < n else 0.0,
                "evaporation_rate": evap[i],
                "runoff_rate": runoff[i],
                "outlet_rate": outlet[i],
                "storage_volume": volumes[i],
            }
        )
    return WaterPackageEntries(cells, rates, tuple(labels), tuple(meta))


class LegacyReceipt:
    """Map each native directed CSR entry to the corresponding positive-axis face once."""

    def __init__(self, a, row, col, order):
        from .local_water import LocalMesh
        from .solvers.local_faces import LeafFaces
        from .transport_receipts import _readonly

        shape = (a.shape[0], a.plan.n)
        active = (a.active != 0).reshape(shape)
        dz = a.dz.reshape(shape)
        unit = np.ones(shape)
        faces = LeafFaces(a.plan, active, dz, unit, unit, unit, unit_stencil=True)
        self.mesh = LocalMesh(
            a.plan,
            *map(
                _readonly,
                (
                    active.astype(int),
                    dz,
                    a.bottom.reshape(shape),
                    active,
                    (a.active < 0).reshape(shape),
                    faces.left,
                    faces.right,
                    faces.axis,
                ),
            ),
        )
        self.incidence = faces.incidence
        n = a.active.size
        keys = np.minimum(row, col) * n + np.maximum(row, col)
        key, indices = np.unique(keys, return_index=True)
        loc = np.argsort(order)[n + indices]
        self.indices = np.zeros(len(faces.left), dtype=int)
        self.sign = np.zeros(len(faces.left))
        _, f, k = np.intersect1d(faces.left * n + faces.right, key, return_indices=True)
        self.indices[f] = loc[k]
        self.sign[f] = np.sign(col[indices[k]] - row[indices[k]])

    def read(self, solver, stream, entries, raw):
        from .local_water import pack_receipt
        from .solvers.head_boundary import indexed_entries
        from .transport_receipts import _dense_entries

        shape = self.mesh.active.shape
        a = solver.aquifer
        h = raw.ravel()
        old = solver.previous.numpy()
        active = solver.grid.active.numpy()
        flow = solver.grid.flux.numpy()[self.indices] * self.sign
        divergence = (self.incidence.T @ flow).reshape(shape)
        s0, s1, storage, reduction = solver.grid.ledger.numpy().copy().T
        stream.add_budget(np.zeros_like(h), np.zeros_like(h), h)
        packages = {"sfr": transfers(stream)}
        for name, width in (
            ("wel", 1),
            ("ghb", 2),
            ("drn", 2),
            ("riv", 3),
            ("evt", 3),
            ("rch", 1),
        ):
            cells, q, *fields = indexed_entries(entries[name + "_entries"], shape, width)
            if name == "wel":
                q = np.where(q < 0, q * reduction[cells], q)
            if name == "ghb":
                q *= fields[0] - h[cells]
            if name == "drn":
                q *= np.minimum(fields[0] - h[cells], 0.0)
            if name == "riv":
                q *= fields[0] - np.maximum(h[cells], fields[1])
            if name == "evt":
                q *= -np.clip(1 + (h[cells] - fields[0]) / fields[1], 0.0, 1.0)
            q[active[cells] <= 0] = 0.0
            label = "recharge" if name == "rch" else name
            packages[label] = WaterPackageEntries(cells, q, tuple(f"{label}:{i}" for i in range(len(q))))
        packages["chd"] = _dense_entries(name="chd", rate=np.where(self.mesh.prescribed, divergence, 0.0))

        def saturated(head):
            return np.where(
                active == 0,
                0.0,
                np.where(a.convertible, np.clip(head - a.bottom, 0.0, a.dz), a.dz),
            ).reshape(shape)

        start = h if stream.steady else old
        sat = saturated(start), saturated(h)
        hydraulic = tuple(
            np.where(self.mesh.prescribed, physical, s.reshape(shape))
            for physical, s in zip(sat, (s0, s1), strict=True)
        )
        return pack_receipt(
            self.mesh,
            None if stream.steady else stream.dt,
            start.reshape(shape),
            h.reshape(shape),
            sat,
            hydraulic,
            flow,
            storage.reshape(shape),
            divergence,
            packages,
        )
