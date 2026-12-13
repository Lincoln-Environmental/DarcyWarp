"""Use the same seven-period DarcyWarp forward for IES and the adjoint."""

import sys
import time

import numpy as np

from freyberg.adjoint import Inverse
from freyberg.budget import run
from freyberg.design import Design


def prime():
    inv = Inverse()
    d = Design("model", 100)
    for i, z in enumerate(d.prior):
        t = time.process_time()
        h = inv.solve(z)
        cpu = time.process_time() - t
        np.savez(f"prior{i}.npz", z=z, h=h, cpu=cpu)
        print(i, cpu, flush=True)


class Driver:
    def __init__(self, n, *, cached=True):
        self.inv = Inverse()
        self.credit = 0.0
        self.prior = Design("model", n).prior
        self.lookup = {round(z[0], 10): i for i, z in enumerate(self.prior)}
        self.n = n if cached else 0

    def __call__(self, z, runs):
        if runs < self.n:
            i = self.lookup.pop(round(z[0], 10))
            with np.load(f"prior{i}.npz") as a:
                np.testing.assert_allclose(z, a["z"], rtol=1e-12, atol=1e-12)
                self.credit += float(a["cpu"])
                return a["h"]
        return self.inv.solve(z)


if __name__ == "__main__":
    if sys.argv[1] == "prime":
        prime()
    else:
        n, p = map(int, sys.argv[1:])
        limit, cap = {32: (3, 200), 100: (1, 370)}[n]
        run(p, localized=True, members=n, limit=limit, cap=cap, driver=Driver(n))
