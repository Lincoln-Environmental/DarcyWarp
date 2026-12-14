"""Gaussian K prior plus explicit preferred homogeneity on actual log K."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from joint_adjoint import CACHE
from joint_physics import Joint
from linearize import basis


class Smooth:
    def __init__(self, d, edge_sd=3.0):
        self.B = basis(d.model)
        self.seed = np.load("results/continuous/controls.npy")
        log = np.log(d.kt)
        ok = (d.j - d.i < d.unconf) & (abs(log[d.i] - log[d.j]) < np.log(2))
        self.i = d.i[ok]
        self.j = d.j[ok]
        self.ref = log[self.i] - log[self.j]
        self.sd = edge_sd
        self.M = (self.B[self.i] - self.B[self.j]) / edge_sd
        self.M.eliminate_zeros()
        self.MT = self.M.T.tocsr()
        self.size = self.B.shape[1]
        self.op = LinearOperator(
            (self.size, self.size), matvec=self.precision, dtype=float
        )
        self.mean = self.solve(-self.MT @ (self.ref / self.sd))

    def precision(self, x):
        return x + self.MT @ (self.M @ x)

    def solve(self, b):
        x, info = cg(self.op, b, rtol=2e-10, maxiter=200)
        if info or not np.isfinite(x).all():
            raise ArithmeticError(("homogeneity CG", info))
        return x

    def sample(self, rng):
        # Precision-weighted sum of two independent whitened noises.
        return self.solve(
            rng.standard_normal(self.size) + self.MT @ rng.standard_normal(len(self.i))
        )

    def penalty(self, z):
        return np.array([z @ z, np.sum((self.ref / self.sd + self.M @ z) ** 2)])

    def create(self):
        a = np.load(CACHE / "gradient.npz")
        G = self.B.T @ a["g"]
        x = np.column_stack([self.solve(col) for col in G.T])
        U, s, _ = np.linalg.svd(x, full_matrices=False)
        U = U[:, s > s[0] * 1e-10]
        # Include the former fit and unmodified model exactly.
        u, sv, _ = np.linalg.svd(
            np.column_stack([U, self.seed, self.mean]), full_matrices=False
        )
        u = u[:, sv > sv[0] * 1e-10]
        V = u @ np.linalg.inv(np.linalg.cholesky(u.T @ self.precision(u)).T)
        np.testing.assert_allclose(
            V.T @ self.precision(V), np.eye(V.shape[1]), atol=1e-10
        )
        z = V.T @ self.precision(self.seed - self.mean)
        np.testing.assert_allclose(self.mean + V @ z, self.seed, atol=1e-10)
        print("subspace", V.shape, "start cost", z @ z, flush=True)
        np.savez(
            CACHE / "space.npz",
            V=V,
            mean=self.mean,
            initial=z,
            edge_sd=self.sd,
            n_edges=len(self.i),
            D=self.B @ V,
            offset=self.B @ self.mean,
        )


if __name__ == "__main__":
    import sys

    d = Joint()
    s = Smooth(d)
    print(
        "edges",
        len(s.i),
        "base",
        np.sum((s.ref / s.sd) ** 2),
        "centre",
        s.penalty(s.mean),
        "seed",
        s.penalty(s.seed),
        "change",
        np.quantile(abs(s.B @ s.mean), [0.5, 0.95, 1]),
        flush=True,
    )
    if len(sys.argv) == 1:
        s.create()
