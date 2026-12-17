# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project the accepted reach ledger onto the common stream scalar network."""

import numpy as np

from .transport_receipts import WaterPackageEntries


def transfers(stream):
    b = stream.endpoint
    n = len(stream.cells)
    count = 2 * n if stream.r.unsat else n
    cells = np.resize(stream.cells, count)
    rates = np.zeros(count)
    rates[:n] = b["recharge"]
    labels = [f"sfr2:{i}" for i in range(n)]
    edges = [[] for _ in range(count)]
    incoming = np.zeros(count)
    outlet = np.zeros(count)
    volumes = np.zeros(count)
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
        volumes[n:] = b["storage"]
        for i in range(n):
            # A newly submerged column drains its old inventory directly
            # while channel water can simultaneously gain from groundwater.
            if stream.disconnected_cells[i] and stream.segment[i] > 0:
                rates[i + n] = b["recharge"][i]
                rates[i] = 0.0
                link(i, i + n, b["infiltration"][i])
            else:
                rates[i] = b["infiltration"][i]
                rates[i + n] = b["recharge"][i] - rates[i]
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
                "evaporation_rate": b["evaporation"][i] if i < n else 0.0,
                "runoff_rate": b["runoff"][i] if i < n else 0.0,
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
        for name, width in (("wel", 1), ("ghb", 2), ("drn", 2), ("riv", 3), ("evt", 3), ("rch", 1)):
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
                active == 0, 0.0, np.where(a.convertible, np.clip(head - a.bottom, 0.0, a.dz), a.dz)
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
