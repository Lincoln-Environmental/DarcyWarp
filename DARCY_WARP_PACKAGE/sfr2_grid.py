# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translate legacy DIS materials and geometry once, before device assembly."""

import numpy as np

from .local_water import dis_plan


class Aquifer:
    def __init__(self, model):
        dis = model.dis
        self.prop = prop = model.get_package("UPW") or model.get_package("LPF")
        self.upstream = prop.name[0] == "UPW"
        self.plan = dis_plan(dis.delr.array.astype(float), dis.delc.array.astype(float))
        self.shape = model.bas6.ibound.array.shape
        self.active = model.bas6.ibound.array.ravel().copy()
        self.initial = model.bas6.strt.array.astype(float).ravel()
        self.has_chd = model.get_package("CHD") is not None
        if self.has_chd:
            for p in range(dis.nper):
                rows = model.chd.stress_period_data[p]
                if rows is None or not len(rows):
                    continue
                cells = np.ravel_multi_index((rows.k, rows.i, rows.j), self.shape)
                if p and np.any(self.active[cells] >= 0):
                    raise NotImplementedError(
                        "New CHD cells after the initial period change the linear system"
                    )
                self.active[cells] = -1
                if not p:
                    self.initial[cells] = rows.shead

        def layers(item):
            return np.repeat(item.array, self.plan.n)

        def cells(item):
            return item.array.astype(float).ravel()

        beds = dis.laycbd.array[:-1] != 0
        index = np.arange(dis.nlay) + np.r_[0, beds.cumsum()]
        z = np.concatenate((dis.top.array[None], dis.botm.array)).astype(float)
        self.bottom = z[index + 1].ravel()
        self.dz = z[index].ravel() - self.bottom
        self.convertible = layers(prop.laytyp) > 0
        self.wetdry = np.zeros_like(self.dz)
        if np.any(prop.laywet.array):
            self.wetdry = np.where((layers(prop.laywet) != 0) & self.convertible, cells(prop.wetdry), 0.0)
        self.initial_dry = (self.active == 0) & (self.wetdry != 0)
        self.active[self.initial_dry] = 1
        self.initial[self.initial_dry] = self.bottom[self.initial_dry]
        self.sy = np.where(self.convertible, cells(prop.sy), 0.0)
        self.ss = cells(prop.ss)
        self.kx = cells(prop.hk)
        ratio = layers(prop.chani).astype(float)
        mask = ratio <= 0
        if mask.any():
            ratio[mask] = cells(prop.hani)[mask]
        self.ky = self.kx * ratio
        self.kz = cells(prop.vka)
        ratio = layers(prop.layvka) != 0
        if np.any(ratio & (self.kz <= 0) & (self.active != 0)):
            raise ValueError("Invalid VKA ratio")
        self.kz[ratio] = self.kx[ratio] / np.where(self.kz[ratio] > 0, self.kz[ratio], 1)
        self.bed = np.zeros_like(self.dz)
        self.beds = beds
        if beds.any():
            k = np.flatnonzero(beds)
            thickness = z[index[k] + 1] - z[index[k] + 2]
            conductivity = prop.vkcb.array[k]
            if np.any(thickness < 0) or np.any(conductivity <= 0):
                raise ValueError("Invalid confining bed")
            self.bed.reshape(self.shape)[k] = thickness / conductivity
        mask = self.active != 0
        if (
            not np.isfinite([self.dz, self.kx, self.ky, self.kz, self.initial, self.sy, self.ss]).all()
            or min(self.plan.widths.ravel()) <= 0
            or np.any(
                mask
                & (
                    (self.dz <= 0)
                    | (self.kx <= 0)
                    | (self.ky <= 0)
                    | (self.kz < 0)
                    | (self.sy < 0)
                    | (self.sy > 1)
                    | (self.ss < 0)
                )
            )
        ):
            raise ValueError("Invalid legacy aquifer geometry, storage or K")

    def faces(self):
        """Directed row neighbours. Positive third coefficient marks a vertical face."""
        plan = self.plan
        offset = np.arange(self.shape[0])[:, None] * plan.n
        a, b = ((offset + v).ravel() for v in (plan.left, plan.right))
        axis = np.tile(plan.axis, self.shape[0])
        row, col = np.r_[a, b], np.r_[b, a]
        axis = np.tile(axis, 2)
        keep = (self.active[row] > 0) & (self.active[col] != 0)
        row, col, axis = row[keep], col[keep], axis[keep]

        def half(c):
            widths = plan.widths[c % plan.n]
            size, span = (
                np.where(axis == 0, widths[:, 0], widths[:, 1]),
                np.where(axis == 0, widths[:, 1], widths[:, 0]),
            )
            return size / (2 * span * np.where(axis == 0, self.kx[c], self.ky[c]))

        resistance = np.column_stack((half(row), half(col), np.zeros(len(row))))
        upper = np.arange(self.active.size - plan.n)
        lower = upper + plan.n
        valid = (self.kz[upper] > 0) & (self.kz[lower] > 0)
        a, b = upper[valid], lower[valid]
        i, j = np.r_[a, b], np.r_[b, a]
        keep = (self.active[i] > 0) & (self.active[j] != 0)
        i, j = i[keep], j[keep]
        u, v = np.minimum(i, j), np.maximum(i, j)
        area = plan.areas[u % plan.n]
        vertical = np.column_stack(
            (0.5 / (area * self.kz[u]), self.bed[u] / area, 0.5 * self.dz[v] / (area * self.kz[v]))
        )
        return np.r_[row, i], np.r_[col, j], np.vstack((resistance, vertical))


class Mapping:
    """One immutable mapping for package entries, geometry and initial conditions."""

    def __init__(self, model, aquifer, grid, lines, points):
        from .grid import RectilinearGrid

        self.a = aquifer
        self.lines = lines or {}
        self.points = points or {}
        self.grid = grid
        self.rect = isinstance(grid, RectilinearGrid)
        self.plan = aquifer.plan
        n = self.plan.n
        if grid is None:
            if self.lines or self.points:
                raise ValueError("Supply a target grid with reach_lines or well_points")
            self.parent = np.arange(n)
        else:
            west, south, east, north = grid.extent
            source = RectilinearGrid(
                delr=model.dis.delr.array, delc=model.dis.delc.array, x_origin=west, y_origin=south
            )
            if not np.allclose(
                [east - west, north - south], [sum(source.delr), sum(source.delc)], rtol=1e-7, atol=1e-9
            ):
                raise ValueError("Grid extent must match DIS")
            self.source = source
            self.plan = dis_plan(grid.delr, grid.delc) if self.rect else grid
            xy = self.plan.centres + [west, north] if self.rect else grid.centres
            row, col = source.world_to_cell(*xy.T)
            self.parent = row * source.nx + col
            centres = np.stack(source.cell_to_world(row, col), axis=1)
            width = aquifer.plan.widths[self.parent]
            if np.any(np.abs(xy - centres) * 2 + self.plan.widths > width * (1 + 1.0e-7)):
                raise ValueError("Target cells must be nested inside DIS parents")
        self.fraction = self.plan.areas / aquifer.plan.areas[self.parent]
        sums = np.bincount(self.parent, weights=self.fraction, minlength=n)
        if not np.allclose(sums, 1.0, rtol=1.0e-7):
            raise ValueError("Incomplete DIS coverage")
        self.fraction /= sums[self.parent]
        self.index = np.argsort(self.parent, kind="stable")
        self.offset = np.r_[0, np.bincount(self.parent, minlength=n).cumsum()]
        self.shape = (aquifer.shape[0], self.plan.n)
        self.owners = np.arange(self.shape[0])[:, None] * n + self.parent

    def children(self, cell):
        layer, parent = divmod(cell, self.a.plan.n)
        ids = self.index[self.offset[parent] : self.offset[parent + 1]]
        return layer * self.plan.n + ids, self.fraction[ids]

    def well(self, cell):
        if self.grid is None:
            return cell
        idx = np.unravel_index(cell, self.a.shape)
        xy = self.points.get(idx, self.source.cell_to_world(*idx[1:]))
        point = self.grid.world_to_cell(*xy)
        leaf = np.ravel_multi_index(point, (self.grid.ny, self.grid.nx)) if self.rect else point
        if self.parent[leaf] != cell % self.a.plan.n:
            raise ValueError("Well point outside its DIS host")
        return idx[0] * self.plan.n + leaf

    def split(self, values, lengths, order):
        if not hasattr(self, "take"):
            self._trace(values["cell"], lengths, order)
        data = {k: v[self.take] for k, v in values.items()}
        data["cell"] = self.cells
        data["length"] *= self.weights
        data["lateral"] *= self.weights[:, None]
        return data, self.lengths

    def _trace(self, cells, lengths, order):
        ids, weights, targets, numbers, counts = [], [], [], [], []
        seen = set()
        for i, (cell, s, r) in enumerate(
            zip(
                cells,
                np.repeat(order, lengths),
                np.concatenate([np.arange(1, n + 1) for n in lengths]),
                strict=True,
            )
        ):
            key = (s, r)
            children, _ = self.children(cell)
            seen.add(key)
            if key not in self.lines:
                if len(children) != 1:
                    raise ValueError(f"Supply reach_lines[{key}] in downstream order for a split DIS cell")
                pieces = [(children[0], 1.0)]
            else:
                line = self.lines[key]
                trace = self.grid.intersect_line(line)
                xy = np.asarray(getattr(line, "coords", line), float)[:, :2]
                total = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
                if not trace or not np.isclose(
                    sum(t[-1] - t[-2] for t in trace), total, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError("Reach leaves grid extent")
                pieces = []
                for *address, lo, hi in trace:
                    leaf = address[0] * self.grid.nx + address[1] if self.rect else address[0]
                    if self.parent[leaf] != cell % self.a.plan.n:
                        raise ValueError("Reach crosses its DIS host boundary")
                    pieces.append((cell // self.a.plan.n * self.plan.n + leaf, (hi - lo) / total))
            counts.append(len(pieces))
            for target, weight in pieces:
                ids.append(i)
                numbers.append(r)
                targets.append(target)
                weights.append(weight)
        if self.lines.keys() - seen:
            raise ValueError("Unknown segment/reach key")
        self.take, self.cells, self.reach = map(np.array, (ids, targets, numbers))
        self.weights = np.array(weights)
        self.lengths = np.add.reduceat(counts, np.r_[0, lengths.cumsum()[:-1]])

    def local_solver(self, device):
        from .local_flow import LocalFlowSolver

        a = self.a
        if a.beds.any() or np.any(a.prop.laywet.array):
            raise NotImplementedError("Use explicit layers and continuous saturation on local grids")
        ids = self.owners
        z = np.vstack(((a.bottom + a.dz)[ids[0]], a.bottom[ids]))
        return LocalFlowSolver(
            self.plan,
            z_interfaces=z,
            kx=a.kx[ids],
            ky=a.ky[ids],
            kz=a.kz[ids],
            cell_type=a.convertible[ids],
            fixed=a.active[ids] < 0,
            idomain=a.active[ids] != 0,
            device=device,
        )
