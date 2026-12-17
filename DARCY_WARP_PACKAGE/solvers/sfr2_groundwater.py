# SPDX-License-Identifier: AGPL-3.0-or-later
"""Three-dimensional DIS stencil for MODFLOW-2005 LPF and MODFLOW-NWT UPW runs."""

import numpy as np
import warp as wp

from .head_boundary import boundary_rate, boundary_rows, indexed_entries
from .local_krylov import LocalKrylov, SparseRows


@wp.struct
class Grid:
    bottom: wp.array(dtype=wp.float64)
    thickness: wp.array(dtype=wp.float64)
    yield_area: wp.array(dtype=wp.float64)
    storage_area: wp.array(dtype=wp.float64)
    active: wp.array(dtype=int)
    resistance: wp.array(dtype=wp.vec3d)
    convertible: wp.array(dtype=int)
    flux: wp.array(dtype=wp.float64)
    ledger: wp.array(dtype=wp.vec4d)
    bounds: wp.array(dtype=int)
    boundary: wp.array(dtype=wp.vec4d)
    constant_cv: int
    full_lower: int
    no_adjust: int
    smoothing: wp.float64
    ramp: wp.float64
    upstream: int


@wp.func
def _saturation(g: Grid, i: int, h: wp.float64) -> wp.vec2d:
    # Returns saturated thickness and its derivative wrt head.
    dz = g.thickness[i]
    x = (h - g.bottom[i]) / dz
    one = wp.float64(1.0)
    zero = wp.float64(0.0)
    if g.convertible[i] == 0 or x >= one:
        return wp.vec2d(dz, zero)
    if g.upstream == 0:
        return wp.vec2d(wp.max(x, zero) * dz, wp.where(x > zero, one, zero))
    eps = g.smoothing
    a = one / (one - eps)
    if x < eps:
        x = wp.max(x, wp.float64(1.0e-9))
        return wp.vec2d(wp.float64(0.5) * dz * a * x * x / eps, a * x / eps)
    if x > one - eps:
        z = one - x
        return wp.vec2d(dz * (one - wp.float64(0.5) * a * z * z / eps), a * z / eps)
    return wp.vec2d(dz * (a * x + wp.float64(0.5) * (one - a)), a)


@wp.kernel(enable_backward=False)
def _assemble(
    g: Grid,
    matrix: SparseRows,
    old: wp.array(dtype=wp.float64),
    head: wp.array(dtype=wp.float64),
    forcing: wp.array(dtype=wp.vec3d),
    stream: wp.array(dtype=wp.vec2d),
    invdt: wp.float64,
    rhs: wp.array(dtype=wp.float64),
    inverse: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    start = matrix.offsets[i]
    record = g.ledger.shape[0] > 0
    if record:
        g.ledger[i] = wp.vec4d()
    if g.active[i] <= 0:
        for k in range(start + 1, matrix.offsets[i + 1]):
            matrix.values[k] = wp.float64(0.0)
            if record:
                g.flux[k] = wp.float64(0.0)
        rhs[i] = wp.float64(0.0)
        inverse[i] = wp.float64(1.0)
        matrix.values[start] = wp.float64(1.0)
        return
    h = head[i]
    s = _saturation(g, i, h)
    previous = _saturation(g, i, old[i])[0]
    sy = g.yield_area[i] * invdt
    ss = g.storage_area[i] * invdt
    q = forcing[i][0] - forcing[i][1] * h + stream[i][0] - sy * (s[0] - previous)
    diag = forcing[i][1] + stream[i][1] + sy * s[1]
    for k in range(g.bounds[i], g.bounds[i + 1]):
        bc = boundary_rate(g.boundary[k], h)
        q += bc[0]
        diag += bc[1]
    # NWT WEL7 smooth3 limits extraction in the bottom PSIRAMP fraction.
    pumping = forcing[i][2]
    reduction = wp.float64(1.0)
    if g.upstream != 0 and g.convertible[i] != 0:
        ramp = g.ramp * g.thickness[i]
        x = wp.clamp((h - g.bottom[i]) / ramp, wp.float64(0.0), wp.float64(1.0))
        reduction = x * x * (wp.float64(3.0) - wp.float64(2.0) * x)
        q += pumping * reduction
        diag -= pumping * wp.float64(6.0) * x * (wp.float64(1.0) - x) / ramp
        elastic = ss * s[0] * (h - old[i])
        diag += ss * (s[0] + s[1] * (h - old[i]))
    else:
        q += pumping
        elastic = ss * g.thickness[i] * (h - old[i] - s[0] + previous)
        diag += ss * g.thickness[i] * (wp.float64(1.0) - s[1])
    q -= elastic
    if record:
        g.ledger[i] = wp.vec4d(previous, s[0], elastic + sy * (s[0] - previous), reduction)
    for k in range(start + 1, matrix.offsets[i + 1]):
        j = matrix.columns[k]
        if g.active[j] == 0:
            matrix.values[k] = wp.float64(0.0)
            if record:
                g.flux[k] = wp.float64(0.0)
            continue
        drop = h - head[j]
        t = _saturation(g, j, head[j])
        resistance = g.resistance[k]
        c = wp.float64(0.0)
        di = wp.float64(0.0)
        dj = wp.float64(0.0)
        if resistance[2] > wp.float64(0.0):
            # LPF VCOND removes the lower half-cell resistance below
            # its top and limits the downward gradient at that interface.
            upper = wp.min(i, j)
            lower = wp.max(i, j)
            thick = _saturation(g, upper, head[upper])
            if g.constant_cv != 0:
                thick = wp.vec2d(g.thickness[upper], wp.float64(0.0))
            top = g.bottom[lower] + g.thickness[lower]
            partial = g.convertible[lower] != 0 and head[lower] < top
            base = resistance[2]
            if partial and g.full_lower == 0:
                base = wp.float64(0.0)
            c = wp.float64(1.0) / (resistance[0] * thick[0] + resistance[1] + base)
            delta = head[upper] - head[lower]
            down = c
            if partial and g.no_adjust == 0:
                delta = head[upper] - top
                down = wp.float64(0.0)
            up = c - c * c * resistance[0] * thick[1] * delta
            if record:
                g.flux[k] = wp.where(i == upper, c * delta, -c * delta)
            if i == upper:
                q -= c * delta
                diag += up
                matrix.values[k] = -down
            else:
                q += c * delta
                diag += down
                matrix.values[k] = -up
            continue
        if g.upstream != 0:
            scale = wp.float64(1.0) / (resistance[0] + resistance[1])
            if drop >= wp.float64(0.0):
                c = scale * s[0]
                di = scale * s[1]
            else:
                c = scale * t[0]
                dj = scale * t[1]
        elif s[0] > wp.float64(0.0) and t[0] > wp.float64(0.0):
            c = wp.float64(1.0) / (resistance[0] / s[0] + resistance[1] / t[0])
            di = c * c * resistance[0] * s[1] / (s[0] * s[0])
            dj = c * c * resistance[1] * t[1] / (t[0] * t[0])
        if record:
            g.flux[k] = c * drop
        q -= c * drop
        diag += c + di * drop
        matrix.values[k] = -c + dj * drop
    matrix.values[start] = diag
    rhs[i] = q
    inverse[i] = wp.float64(1.0) / diag


@wp.kernel(enable_backward=False)
def _gather(
    offsets: wp.array(dtype=int),
    order: wp.array(dtype=int),
    bed_bottom: wp.array(dtype=wp.float64),
    head: wp.array(dtype=wp.float64),
    budget: wp.array2d(dtype=wp.float64),
    stream: wp.array(dtype=wp.vec2d),
):
    i = wp.tid()
    q = wp.float64(0.0)
    c = wp.float64(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        j = order[k]
        q += budget[j, 10]
        if head[i] >= bed_bottom[j] and budget[j, 1] > wp.float64(0.0):
            c += budget[j, 6]
    stream[i] = wp.vec2d(q, c)


@wp.kernel(enable_backward=False)
def _update(head: wp.array(dtype=wp.float64), delta: wp.array(dtype=wp.float64)):
    i = wp.tid()
    head[i] += delta[i]


@wp.kernel(enable_backward=False)
def _wetting(
    g: Grid,
    matrix: SparseRows,
    head: wp.array(dtype=wp.float64),
    wd: wp.array(dtype=wp.float64),
    nplan: int,
    factor: wp.float64,
    method: int,
    check: int,
    change: wp.array(dtype=int),
    seed: wp.array(dtype=wp.float64),
):
    # Test the old active set so newly wetted cells never seed one another.
    i = wp.tid()
    seed[i] = wp.float64(0.0)
    if g.convertible[i] == 0:
        return
    if g.active[i] > 0 and head[i] <= g.bottom[i]:
        seed[i] = wp.float64(-1.0)
        wp.atomic_max(change, 0, 1)
    if check == 0 or g.active[i] != 0 or wd[i] == wp.float64(0.0):
        return
    target = g.bottom[i] + wp.abs(wd[i])
    donor = i + nplan
    if donor >= head.shape[0] or g.active[donor] <= 0 or head[donor] < target:
        donor = int(-1)  # noqa: UP018, RUF046 - Warp loop variable
        if wd[i] > wp.float64(0.0):
            for k in range(matrix.offsets[i] + 1, matrix.offsets[i + 1]):
                j = matrix.columns[k]
                if i // nplan == j // nplan and g.active[j] > 0 and head[j] >= target:
                    donor = j
                    break
    if donor >= 0:
        height = wp.where(method == 0, head[donor] - g.bottom[i], wp.abs(wd[i]))
        seed[i] = factor * height
        wp.atomic_max(change, 0, 1)


@wp.kernel(enable_backward=False)
def _switch(g: Grid, head: wp.array(dtype=wp.float64), seed: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if seed[i] != wp.float64(0.0):
        head[i] = g.bottom[i] + wp.max(wp.float64(0.0), seed[i])
        g.active[i] = wp.where(seed[i] > wp.float64(0.0), 1, 0)


class Groundwater:
    """Reusable seven-point stencil, with a fixed graph for each DIS mesh."""

    def __init__(self, aquifer, cells, bottom, smoothing, ramp, device, record=False):
        self.device = wp.get_device(device)
        n = aquifer.active.size

        def upload(values, dtype=wp.float64):
            return wp.array(values, dtype=dtype, device=device)

        if np.any(aquifer.active[cells] <= 0):
            raise ValueError("Invalid SFR2 host cell")
        area = np.tile(aquifer.plan.areas, aquifer.shape[0])
        grid = Grid()
        grid.bottom = upload(aquifer.bottom)
        grid.thickness = upload(aquifer.dz)
        grid.yield_area = upload(aquifer.sy * area)
        grid.storage_area = upload(aquifer.ss * area)
        grid.active = upload(np.where(aquifer.initial_dry, 0, aquifer.active), wp.int32)
        grid.convertible = upload(aquifer.convertible, wp.int32)
        grid.upstream = int(aquifer.upstream)
        options = aquifer.prop.options.upper().split()
        grid.constant_cv = int(aquifer.upstream or "CONSTANTCV" in options)
        grid.no_adjust = int(aquifer.upstream or "NOVFC" in options)
        grid.full_lower = int(grid.constant_cv or grid.no_adjust or "NOCVCORRECTION" in options)
        grid.smoothing = smoothing
        grid.ramp = ramp
        self.grid = grid
        row, col, resistance = aquifer.faces()
        order = np.argsort(np.r_[np.arange(n), row], kind="stable")
        offsets = np.r_[0, np.cumsum(1 + np.bincount(row, minlength=n))]
        grid.resistance = upload(np.vstack((np.zeros((n, 3)), resistance))[order], wp.vec3d)
        grid.flux = wp.zeros(len(order) if record else 0, dtype=wp.float64, device=device)
        grid.ledger = wp.zeros(n if record else 0, dtype=wp.vec4d, device=device)
        if record:
            from ..sfr2_transfers import LegacyReceipt

            self.receipt = LegacyReceipt(aquifer, row, col, order)
        self.matrix = SparseRows()
        self.matrix.width = self.matrix.pitch = 0
        self.matrix.offsets = upload(offsets, wp.int32)
        self.matrix.columns = upload(np.r_[np.arange(n), col][order], wp.int32)
        self.matrix.values = wp.empty(len(order), dtype=wp.float64, device=device)
        self.gather = (
            upload(np.r_[0, np.cumsum(np.bincount(cells, minlength=n))], wp.int32),
            upload(np.argsort(cells, kind="stable"), wp.int32),
            upload(bottom),
        )
        self.head = upload(aquifer.initial)
        self.previous = wp.clone(self.head)
        self.forcing = wp.empty(n, dtype=wp.vec3d, device=device)
        self.stream = wp.empty(n, dtype=wp.vec2d, device=device)
        self.rhs, self.inverse, self.delta = [wp.empty_like(self.head) for _ in range(3)]
        self.linear = LocalKrylov(self.matrix, self.rhs, self.delta, self.inverse)
        self.n = n
        self.aquifer = aquifer
        self.wd = upload(aquifer.wetdry)
        self.seed = wp.empty_like(self.head)
        self.changed = wp.zeros(1, dtype=wp.int32, device=device)
        self.variable = not aquifer.upstream and aquifer.convertible.any()
        self.dry = aquifer.initial_dry.copy()

    def boundaries(self, entries, shape):
        from ..sfr2_boundaries import forcing

        self.forcing.assign(forcing(entries, shape))
        if not any(entries[k + "_entries"] for k in ("riv", "drn", "evt")) and getattr(self, "simple", False):
            return
        rows, values = boundary_rows(
            (np.array([], dtype=int),) * 3,
            *(
                indexed_entries(entries[name + "_entries"], shape, width)
                for name, width in (("riv", 3), ("drn", 2), ("evt", 3))
            ),
        )
        self.simple = not len(rows)
        self.grid.bounds = wp.array(
            np.r_[0, np.bincount(rows, minlength=self.n).cumsum()], dtype=wp.int32, device=self.device
        )
        self.grid.boundary = wp.array(
            values[np.argsort(rows, kind="stable")], dtype=wp.vec4d, device=self.device
        )

    def update_wet(self, iteration, stream, reset):
        if not self.variable:
            return False
        a = self.aquifer
        prop = a.prop
        check = int(iteration % max(int(prop.iwetit or 1), 1) == 0)
        self.changed.zero_()
        wp.launch(
            _wetting,
            self.n,
            device=self.device,
            inputs=[
                self.grid,
                self.matrix,
                self.head,
                self.wd,
                a.plan.n,
                float(prop.wetfct or 0.1),
                int(prop.ihdwet or 0),
                check,
                self.changed,
                self.seed,
            ],
        )
        changed = self.changed.numpy()[0]
        if changed:
            wp.launch(_switch, self.n, device=self.device, inputs=[self.grid, self.head, self.seed])
        if changed or (reset and self.dry.any()):
            active = self.grid.active.numpy()
            self.dry = (active == 0) & (a.active > 0)
            cells = stream.values["cell"].copy()
            # SFR7 searches down from K. If no variable-head cell exists,
            # route through the reach with zero bed permeability.
            while True:
                descend = (active[cells] == 0) & (cells + a.plan.n < self.n)
                if not descend.any():
                    break
                cells[descend] += a.plan.n
            stream.cells = cells
            stream.r.cell.assign(cells.astype(np.int32))
            stream.r.bed_k.assign(np.where(active[cells] > 0, stream.values["bed_k"], 0.0))
            if np.any(active[stream.extra] <= 0):
                raise RuntimeError("UZF or lake contact dried during a groundwater step")
            cells = stream.exchange_cells
            self.gather[0].assign(np.r_[0, np.cumsum(np.bincount(cells, minlength=self.n))].astype(np.int32))
            self.gather[1].assign(np.argsort(cells, kind="stable").astype(np.int32))
        return bool(changed)

    def residual(self, budget, invdt):
        wp.launch(_gather, self.n, inputs=[*self.gather, self.head, budget, self.stream], device=self.device)
        wp.launch(
            _assemble,
            self.n,
            inputs=[
                self.grid,
                self.matrix,
                self.previous,
                self.head,
                self.forcing,
                self.stream,
                invdt,
                self.rhs,
                self.inverse,
            ],
            device=self.device,
        )
        if self.device.is_cuda:
            return np.sqrt(wp.utils.array_inner(self.rhs, self.rhs))
        return np.linalg.norm(self.rhs.numpy())

    def correct(self, norm):
        self.linear.solve(norm, min(norm * 1.0e-4, 1.0e-10), min(2000, 2 * self.n + 20))
        wp.launch(_update, self.n, inputs=[self.head, self.delta], device=self.device)
