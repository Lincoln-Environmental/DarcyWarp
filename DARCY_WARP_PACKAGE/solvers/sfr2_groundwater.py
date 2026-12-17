# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single convertible layer for MODFLOW-2005 LPF and MODFLOW-NWT UPW runs."""

import numpy as np
import warp as wp

from .local_krylov import LocalKrylov, SparseRows


@wp.struct
class Grid:
    bottom: wp.array(dtype=wp.float64)
    thickness: wp.array(dtype=wp.float64)
    yield_area: wp.array(dtype=wp.float64)
    storage_area: wp.array(dtype=wp.float64)
    active: wp.array(dtype=int)
    resistance: wp.array(dtype=wp.vec2d)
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
    if x >= one:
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
    if g.active[i] <= 0:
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
    # NWT WEL7 smooth3 limits extraction in the bottom PSIRAMP fraction.
    pumping = forcing[i][2]
    if g.upstream != 0:
        ramp = g.ramp * g.thickness[i]
        x = wp.clamp((h - g.bottom[i]) / ramp, wp.float64(0.0), wp.float64(1.0))
        q += pumping * x * x * (wp.float64(3.0) - wp.float64(2.0) * x)
        diag -= pumping * wp.float64(6.0) * x * (wp.float64(1.0) - x) / ramp
        q -= ss * s[0] * (h - old[i])
        diag += ss * (s[0] + s[1] * (h - old[i]))
    else:
        q += pumping
        q -= ss * g.thickness[i] * (h - old[i] - s[0] + previous)
        diag += ss * g.thickness[i] * (wp.float64(1.0) - s[1])
    for k in range(start + 1, matrix.offsets[i + 1]):
        j = matrix.columns[k]
        drop = h - head[j]
        t = _saturation(g, j, head[j])
        resistance = g.resistance[k]
        c = wp.float64(0.0)
        di = wp.float64(0.0)
        dj = wp.float64(0.0)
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


class Groundwater:
    """Reusable five-point stencil, with a fixed graph for each DIS mesh."""

    def __init__(self, model, cells, bottom, smoothing, ramp, device):
        self.device = wp.get_device(device)
        dis = model.dis
        prop = model.get_package("UPW") or model.get_package("LPF")
        n = dis.nrow * dis.ncol

        def upload(values, dtype=wp.float64):
            return wp.array(values, dtype=dtype, device=device)

        def vector(package_array):
            return package_array.array.astype(float).ravel()

        dx = np.tile(vector(dis.delr), dis.nrow)
        dy = np.repeat(vector(dis.delc), dis.ncol)
        hk = vector(prop.hk)
        active = vector(model.bas6.ibound)
        bottom_cell = dis.botm.array[0].astype(float).ravel()
        dz = vector(dis.top) - bottom_cell
        if (
            np.any(hk[active != 0] <= 0)
            or np.any(dz[active != 0] <= 0)
            or not np.all(np.isfinite(np.array([dx, dy, dz, hk])))
            or np.any(active[cells] <= 0)
            or min(dx.min(), dy.min()) <= 0
        ):
            raise ValueError("Invalid legacy aquifer geometry, K or SFR2 host cell")
        grid = Grid()
        grid.bottom = upload(bottom_cell)
        grid.thickness = upload(dz)
        grid.yield_area = upload(vector(prop.sy) * dx * dy)
        grid.storage_area = upload(vector(prop.ss) * dx * dy)
        grid.active = upload(active, wp.int32)
        grid.upstream = int(prop.name[0] == "UPW")
        grid.smoothing = smoothing
        grid.ramp = ramp
        self.grid = grid

        # Diagonal first, followed by the active orthogonal neighbours.
        index = np.arange(n).reshape(dis.nrow, dis.ncol)
        left = np.r_[index[:, :-1].ravel(), index[:-1].ravel()]
        right = np.r_[index[:, 1:].ravel(), index[1:].ravel()]
        xface = np.arange(len(left)) < dis.nrow * (dis.ncol - 1)
        row, col = np.r_[left, right], np.r_[right, left]
        keep = (active[row] > 0) & (active[col] != 0)
        xface = np.tile(xface, 2)[keep]
        row, col = row[keep], col[keep]
        k = np.where(xface, 1.0, float(prop.chani.array[0]))
        span = np.where(xface, dy[row], dx[row])
        resistance = np.stack(
            [np.where(xface, dx[a], dy[a]) / (2 * span * hk[a] * k) for a in (row, col)], axis=1
        )
        order = np.argsort(np.r_[np.arange(n), row], kind="stable")
        offsets = np.r_[0, np.cumsum(1 + np.bincount(row, minlength=n))]
        grid.resistance = upload(np.vstack((np.zeros((n, 2)), resistance))[order], wp.vec2d)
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
        self.head = upload(vector(model.bas6.strt))
        self.previous = wp.clone(self.head)
        self.forcing = wp.empty(n, dtype=wp.vec3d, device=device)
        self.stream = wp.empty(n, dtype=wp.vec2d, device=device)
        self.rhs, self.inverse, self.delta = [wp.empty_like(self.head) for _ in range(3)]
        self.linear = LocalKrylov(self.matrix, self.rhs, self.delta, self.inverse)
        self.n = n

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
