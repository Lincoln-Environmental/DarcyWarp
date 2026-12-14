"""Optional fixed-grid CPU LU for the Hāwea benchmark only."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from weakref import finalize

import numpy as np
from scipy.linalg import cython_blas, cython_lapack


def capsule(c):
    get = ct.pythonapi.PyCapsule_GetPointer
    get.argtypes = [ct.py_object, ct.c_char_p]
    get.restype = ct.c_void_p
    name = ct.pythonapi.PyCapsule_GetName
    name.argtypes = [ct.py_object]
    name.restype = ct.c_char_p
    signature = name(c)
    if (
        not signature.startswith(b"void (")
        or b"int *" not in signature
        or b"long" in signature
    ):
        raise RuntimeError("The optional accelerator requires LP64 SciPy BLAS")
    return get(c, signature)


@lru_cache(None)
def library():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("front.so")))
    P, I = ct.c_void_p, ct.c_int
    lib.init_engine.argtypes = [I, P, P, P]
    lib.init_engine.restype = P
    lib.release_engine.argtypes = [P]
    lib.release_engine.restype = None
    lib.add.argtypes = [P, I, I, P, I, P, I, P, P, P]
    lib.add.restype = None
    lib.factor.argtypes = [P, P]
    lib.factor.restype = I
    lib.apply.argtypes = [P, P, I]
    lib.apply.restype = None
    return lib


def partition(a, leaf):
    """Geometric nested dissection, keeping each three-cell column intact."""
    row, col = np.nonzero(a[0])
    plane = len(row)
    blocks = []

    def split(nodes):
        before = []
        if len(nodes) > leaf:
            x = row[nodes] if np.ptp(row[nodes]) >= np.ptp(col[nodes]) else col[nodes]
            index = np.bincount(x)
            t = index.cumsum()
            candidates = np.flatnonzero(
                (t >= 0.35 * len(x)) & (t - index <= 0.65 * len(x))
            )
            pos = candidates[
                np.argmin(
                    index[candidates]
                    + 0.4
                    * abs(2 * t[candidates] - index[candidates] - len(x))
                    / np.sqrt(len(x))
                )
            ]
            for side in [nodes[x < pos], nodes[x > pos]]:
                if len(side):
                    before.extend(split(side))
            nodes = nodes[x == pos]
        if not len(nodes):
            return before
        blocks.append(((nodes[:, None] + np.arange(3) * plane).ravel(), before))
        return [len(blocks) - 1]

    split(np.arange(plane))
    return blocks


class Direct:
    def __init__(self, domain, leaf=13):
        if domain.active.shape != (3, 235, 170) or domain.n != 32436 or leaf < 1:
            raise ValueError("This accelerator is restricted to Hāwea")
        if not np.all(domain.active == domain.active[0]):
            raise ValueError("Layer footprints differ")
        self.ready = False
        self.n = n = domain.n
        lib = self.lib = library()
        self.ptr = lib.init_engine(
            n,
            capsule(cython_lapack.__pyx_capi__["dgetrf"]),
            capsule(cython_blas.__pyx_capi__["dtrsm"]),
            capsule(cython_blas.__pyx_capi__["dgemm"]),
        )
        finalize(self, lib.release_engine, self.ptr)
        nodes = np.arange(n, dtype=np.int32)
        self.i, self.j = domain.i, domain.j
        row = np.r_[nodes, self.i, self.j]
        col = np.r_[nodes, self.j, self.i]
        if (
            row.dtype != np.int32
            or col.dtype != np.int32
            or min(row.min(), col.min()) < 0
            or max(row.max(), col.max()) >= n
        ):
            raise ValueError("Invalid packed graph")
        blocks = partition(domain.active, leaf)
        if not np.array_equal(
            np.sort(np.concatenate([own for own, _ in blocks])), nodes
        ):
            raise ValueError("Incomplete elimination order")
        rank = np.empty(n, np.int32)
        for t, (own, ch) in enumerate(blocks):
            rank[own] = t
        first = np.minimum(rank[row], rank[col])
        idx = first.argsort().astype(np.int32)
        borders = np.r_[0, np.bincount(first).cumsum()]
        boundary = []

        for t, (own, ch) in enumerate(blocks):
            v = idx[borders[t] : borders[t + 1]]
            i, j = row[v], col[v]
            other = np.unique(np.concatenate([i, j] + [boundary[c] for c in ch]))
            fringe = other[rank[other] > t]
            boundary.append(fringe)
            ids = np.r_[own, fringe].astype(np.int32)
            ch = np.asarray(ch, np.int32)
            if not np.isin(other, ids).all():
                raise ValueError("Nonlocal edge outside separator")
            if len(ids) > 4096:
                raise ValueError("Unsupported front size")
            lib.add(
                self.ptr,
                len(own),
                len(ids),
                ids.ctypes.data,
                len(ch),
                ch.ctypes.data,
                len(v),
                v.ctypes.data,
                i.ctypes.data,
                j.ctypes.data,
            )

    def factor(self, d, reverse=False):
        if d.cross:
            raise ValueError("Expected a local stencil")
        values = np.r_[d.diag, -d.dl, d.dr] if reverse else np.r_[d.diag, d.dr, -d.dl]
        self.ready = False
        if (
            values.dtype != np.float64
            or values.shape != (self.n + 2 * len(self.i),)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid matrix entries")
        if self.lib.factor(self.ptr, values.ctypes.data):
            raise ArithmeticError("Singular matrix")
        self.ready = True
        return self

    def solve(self, b):
        x = np.array(b, dtype=np.float64, order="F", copy=True)
        if (
            not self.ready
            or x.ndim not in (1, 2)
            or x.shape[0] != self.n
            or not 0 < x.size // self.n <= 256
        ):
            raise ValueError("Invalid right hand side or unfactored matrix")
        self.lib.apply(self.ptr, x.ctypes.data, x.size // self.n)
        return x
