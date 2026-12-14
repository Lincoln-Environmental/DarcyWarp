"""Cellwise full-history actions for this prepared Hāwea DW model.

Use the native FP64 DW kernels for the nonlinear faces and storage. Pack
only active cells for sparse multiple-RHS solves. All indices are zero-based.
"""

from types import SimpleNamespace

import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.solvers import npf662_kernels as physical
from scipy import sparse

from run_dw import setup


def bind(x, dtype=wp.float64):
    return wp.array(np.ascontiguousarray(x), dtype=dtype, device="cpu", copy=False)


def sequence(model):
    return [
        (p, s, 0.0 if not transient else model.dx * model.dy / dt)
        for p, (transient, steps) in enumerate(model.periods)
        for s, dt in enumerate(steps)
    ]


def saturation(h, bot, dz):
    x = np.clip((h - bot) / dz, 0.0, 1.0)
    eps = 1e-6
    a = 1 / (1 - eps)
    y = a * x + 0.5 * (1 - a)
    slope = np.full_like(y, a)
    for z, low in ((x, True), (1.0 - x, False)):
        ix = z < eps
        t = z[ix]
        v = 0.5 * a * t * t / eps
        y[ix] = v if low else 1.0 - v
        slope[ix] = a * t / eps
    return y, slope / dz


class Domain:
    def __init__(self):
        self.prepared = setup()
        m = self.model = self.prepared.model
        a = self.active = m.active
        self.n = int(a.sum())
        self.seq = sequence(m)
        self.ids = np.full(a.shape, -1, dtype=np.int32)
        self.ids[a] = np.arange(self.n)
        assert np.array_equal(m.kx, m.ky) and np.array_equal(m.kx, m.kz)
        assert np.array_equal(a, np.broadcast_to(a[0], a.shape)) and not np.any(
            m.pass_through
        )
        self.dz = (m.interfaces[:-1] - m.interfaces[1:])[a]
        self.bot = m.interfaces[1:][a]
        self.ss, self.sy = m.ss[a], m.sy[a]
        self.kt = m.kx[a]
        self.cells = m.cell_type[a].astype(np.int32)
        self.unconf = self.n // 3
        assert self.cells[: self.unconf].all() and not self.cells[self.unconf :].any()
        right = np.full((self.n, 3), -1, np.int32)
        for axis in range(3):
            block = self.ids.swapaxes(0, 2 - axis)
            low, high = block[:-1].ravel(), block[1:].ravel()
            valid = (low >= 0) & (high >= 0)
            right[low[valid], axis] = high[valid]
        i, axis = np.where(right >= 0)
        self.i = i.astype(np.int32)
        self.j = right[i, axis]
        self.face = (3 * i + axis).astype(np.int32)
        self.right = bind(right, wp.int32)
        self.empty = bind(np.empty(0, np.int32), wp.int32)
        self.free = bind(np.ones(self.n, np.int32), wp.int32)
        self.geom = [bind(self.bot), bind(self.dz), bind(self.cells, wp.int32)]
        self.sto = [bind(self.ss), bind(self.sy), self.free]
        self.stor, self.dst = [
            wp.zeros(self.n, dtype=wp.float64, device="cpu") for _ in range(2)
        ]
        self.flux, self.conduct, self.dl, self.dr = [
            wp.zeros((self.n, 3), dtype=wp.float64, device="cpu") for _ in range(4)
        ]
        self.ai = np.where(axis == 2, self.dz[i] / (m.dx * m.dy), 1.0 / self.dz[i])
        self.aj = np.where(
            axis == 2, self.dz[self.j] / (m.dx * m.dy), 1.0 / self.dz[self.j]
        )
        assert m.dx == m.dy
        self.stresses = {}
        self.change(np.zeros(self.n))

    def change(self, logk):
        k = self.kt * np.exp(logk)
        ri = self.ai / k[self.i]
        rj = self.aj / k[self.j]
        c = np.zeros((self.n, 3))
        c.ravel()[self.face] = 2 / (ri + rj)
        self.wi = ri / (ri + rj)
        self.c0 = bind(c)

    def period(self, p):
        if p not in self.stresses:
            with self.prepared.for_run(routing_backend="device") as reader:
                f, _ = reader.read(kper=p, kstp=0)
            assert not f["bc_mask"].any()
            rhs = f["rhs"][self.active].copy()
            recharge = rhs.copy()
            injection = np.zeros_like(rhs)
            abstraction = np.zeros_like(rhs)
            for cell, q in f["wel_entries"]:
                if q > 0:
                    injection[self.ids[cell]] += q
                else:
                    abstraction[self.ids[cell]] -= q
                rhs[self.ids[cell]] += q
            well = np.array(
                [
                    (self.ids[c], request, hi, lo)
                    for c, request, hi, lo in f["reducing_wel_entries"]
                ],
                float,
            ).reshape((-1, 4))
            (channel,) = f["sfr_packages"]
            assert np.all(channel.reach_status == -1) and not np.any(channel.lateral)
            reaches = channel.network.reaches
            assert (
                len(reaches) == 419
                and not np.any(channel.rainfall)
                and not np.any(channel.evaporation)
            )
            beds = np.array([r.bed_top - r.bed_thickness for r in reaches])
            stage = channel.constant_stage
            assert np.all(stage - beds > 0.1)
            conduct = np.array(
                [r.bed_k * r.width * r.length / r.bed_thickness for r in reaches]
            )
            nodes = np.array([self.ids[r.cell] for r in reaches])
            assert np.all(nodes >= 0)
            # Four ordered SIMPLE chains with no diversions, rain or tributaries.
            chains = [0, 154, 373, 404, 419]
            assert not any(channel.inflow[j] for j in range(419) if j not in chains)
            for j, previous in enumerate(channel.network.predecessors):
                assert [v[0] for v in previous] == ([] if j in chains else [j - 1])
            self.stresses[p] = SimpleNamespace(
                rhs=rhs,
                recharge=recharge,
                injection=injection,
                abstraction=abstraction,
                wells=well,
                ids=well[:, 0].astype(int),
                nodes=nodes,
                stage=stage,
                bed=beds,
                conduct=conduct,
                inflow=channel.inflow,
                chains=chains,
                ghb=f["ghb_conductance"][self.active],
                lake=f["ghb_head"][self.active],
            )
        return self.stresses[p]

    @staticmethod
    def leakage(f, h):
        # Positive from reach to aquifer. A depleted reach inherits derivatives
        # of upstream supplies. Only use the diagonal case when that term is zero.
        z = h[f.nodes]
        q = f.conduct * (f.stage - np.maximum(f.bed, z))
        dq = np.where(z > f.bed, -f.conduct, 0.0)
        cross = []
        for a, b in zip(f.chains[:-1], f.chains[1:]):
            remaining = f.inflow[a] - np.cumsum(q[a:b])
            if (remaining >= 0).all():
                continue
            start = a
            amount = f.inflow[a]
            for j in range(a, b):
                if q[j] > amount:
                    q[j] = amount
                    dq[j] = 0.0
                    for k in range(start, j):
                        if dq[k]:
                            cross.append((j, k, -dq[k]))
                    start = j + 1
                amount -= q[j]
        if any(j < 137 for j, k, d in cross):
            raise ArithmeticError("Unexpected supply-limited river target")
        return q, dq, cross

    def evaluate(self, h, old, step):
        p, _s, factor = self.seq[step]
        f = self.period(p)
        bot, dz, types = self.geom
        head = bind(h)
        wp.launch(
            physical.physical_faces,
            dim=self.n,
            device="cpu",
            inputs=[
                head,
                bot,
                types,
                self.right,
                self.c0,
                self.flux,
                self.conduct,
                self.dl,
                self.dr,
                dz,
                1,
                self.empty,
            ],
        )
        if factor:
            wp.launch(
                physical.storage_terms,
                dim=self.n,
                device="cpu",
                inputs=[
                    head,
                    bind(old),
                    *self.geom,
                    *self.sto,
                    self.stor,
                    self.dst,
                    factor,
                    self.empty,
                ],
            )
        else:
            self.stor.zero_()
            self.dst.zero_()
        source = f.rhs + f.ghb * (f.lake - h)
        tangent = f.ghb + self.dst.numpy()
        q, dq, cross = self.leakage(f, h)
        np.add.at(source, f.nodes, q)
        np.add.at(tangent, f.nodes, -dq)
        w = f.wells
        y = np.clip((h[f.ids] - w[:, 3]) / (w[:, 2] - w[:, 3]), 0.0, 1.0)
        np.add.at(source, f.ids, -w[:, 1] * y * y * (3.0 - 2.0 * y))
        np.add.at(tangent, f.ids, w[:, 1] * 6 * y * (1 - y) / (w[:, 2] - w[:, 3]))
        flux = self.flux.numpy().ravel()[self.face]
        dl = self.dl.numpy().ravel()[self.face]
        dr = self.dr.numpy().ravel()[self.face]
        i, j, n = self.i, self.j, self.n
        residual = (
            source
            - self.stor.numpy()
            - np.bincount(i, flux, n)
            + np.bincount(j, flux, n)
        )
        diagonal = tangent + np.bincount(i, dl, n) - np.bincount(j, dr, n)
        if not np.isfinite(diagonal).all() or (diagonal <= 0).any():
            raise ArithmeticError("Invalid diagonal")
        return SimpleNamespace(
            rhs=residual,
            diag=diagonal,
            dl=dl,
            dr=dr,
            q=q,
            dq=dq,
            flux=flux,
            cross=cross,
            nodes=f.nodes,
        )

    def storage_old(self, old, step):
        f = self.seq[step][2]
        r = f * self.dz * self.ss
        sl = slice(self.unconf)
        dz, b, h = self.dz[sl], self.bot[sl], old[sl]
        sat, slope = saturation(h, b, dz)
        r[sl] = (
            f
            * dz
            * (self.ss[sl] * (sat + slope * (h - b - dz * sat)) + self.sy[sl] * slope)
        )
        return r

    def matrix(self, d):
        n = self.n
        row = np.r_[np.arange(n, dtype=np.int32), self.i, self.j]
        col = np.r_[np.arange(n, dtype=np.int32), self.j, self.i]
        v = np.r_[d.diag, d.dr, -d.dl]
        if d.cross:
            for a, b, val in d.cross:
                row = np.append(row, d.nodes[a])
                col = np.append(col, d.nodes[b])
                v = np.append(v, -val)
        return sparse.csc_matrix((v, (row, col)), shape=(n, n))

    def k_matrix(self, d):
        i, j = self.i, self.j
        a = d.flux * self.wi
        b = d.flux - a
        return sparse.csr_matrix(
            (np.r_[-a, -b, a, b], (np.r_[i, i, j, j], np.r_[i, j, i, j])),
            shape=(self.n, self.n),
        )
