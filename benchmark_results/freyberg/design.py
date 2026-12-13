"""Common seeded prior, observation selection, and native MF6 forward for IES."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.sparse import block_diag, csr_matrix
from scipy.spatial.distance import cdist

DENSITIES = (1, 5, 10, 25, 50, 100)
MONTHS = [1, 3, 6]
SIGMA = 0.01
MEMBERS = 8
HDS = "freyberg6_freyberg.hds"


def heads(path, periods=25):
    # MF6 double precision, three complete structured layers per period.
    records = np.fromfile(
        path,
        dtype=[
            ("step", "<i4"),
            ("period", "<i4"),
            ("time", "<f8", 2),
            ("text", "S16"),
            ("dimensions", "<i4", 3),
            ("head", "<f8", (40, 20)),
        ],
    )
    assert records.size == 3 * periods and np.all(
        records["period"] == np.repeat(np.arange(1, periods + 1), 3)
    )
    assert (records["dimensions"][:, 2] == np.tile([1, 2, 3], periods)).all()
    return records["head"].reshape(periods, 3, 40, 20).copy()


def layers(folder, name):
    return np.stack(
        [np.loadtxt(folder / f"freyberg6.{name}_layer{i}.txt") for i in range(1, 4)]
    )


def bounded_yield(raw):
    """Return specific yield and its slope with respect to log storage.

    Preserve the proportional Sy/Ss coupling through 0.9. Above that,
    a C1 rational tail tends to one and has unit slope at the join.
    """
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all() or np.any(raw < 0.0):
        raise ValueError("Expected finite nonnegative specific yield")
    tail = raw > 0.9
    value = raw.copy()
    slope = raw.copy()
    ratio = 0.1 / (raw[tail] - 0.8)
    value[tail] = 1.0 - 0.1 * ratio
    slope[tail] = raw[tail] * ratio**2
    return value, slope


class Design:
    def __init__(self, folder, members=MEMBERS):
        self.folder = Path(folder)
        a = self.active = layers(self.folder, "dis_idomain") > 0
        self.n = n = int(a.sum())
        k = layers(self.folder, "npf_k")[a]
        self.truth = np.log(
            np.stack(
                [
                    k,
                    layers(self.folder, "npf_k33")[a] / k,
                    layers(self.folder, "sto_ss")[a],
                ]
            )
        )
        self.center = self.truth + np.log([[0.75], [1.4], [1.5]])
        self.sy = layers(self.folder, "sto_sy")[a]
        blocks = []
        for mask in a:
            d = cdist(np.argwhere(mask), np.argwhere(mask))
            w = np.exp(-0.5 * (d / 1.1) ** 2)
            w[d > 3.5] = 0
            blocks.append(csr_matrix(w / np.linalg.norm(w, axis=1)[:, None]))
        self.L = 0.35 * block_diag(blocks, format="csr")
        self.prior = np.random.default_rng(1001).standard_normal((members, 3 * n))
        self.noise = SIGMA * np.random.default_rng(1002).standard_normal(
            (members, len(MONTHS), n)
        )
        self.order = np.random.default_rng(1003).permutation(n)

    def select(self, p):
        return np.sort(self.order[: round(self.n * p / 100)])

    def properties(self, z):
        return self.center + (self.L @ z.reshape(3, -1).T).T

    def forward(self, z, periods=25):
        hk, r, ss = np.exp(self.properties(z))
        for key, v in [
            ("npf_k", hk),
            ("npf_k33", hk * r),
            ("sto_ss", ss),
            ("sto_sy", bounded_yield(self.sy * ss / np.exp(self.truth[2]))[0]),
        ]:
            field = np.ones(self.active.shape)
            field[self.active] = v
            for i, layer in enumerate(field):
                np.savetxt(
                    self.folder / f"freyberg6.{key}_layer{i + 1}.txt",
                    layer,
                    fmt="%.13g",
                )
        path = self.folder / HDS
        path.unlink(missing_ok=True)
        result = subprocess.run(
            ["mf6"], cwd=self.folder, capture_output=True, text=True, check=True
        )
        if (
            "Normal termination" not in result.stdout
            or "failed to converge" in result.stdout.lower()
        ):
            raise RuntimeError(result.stdout[-1000:])
        return heads(path, periods)[:, self.active]


if __name__ == "__main__":
    # Read immutable reference arrays from a sibling directory for every evaluation.
    d = Design("../model")
    d.folder = Path(".")
    h = d.forward(np.loadtxt("pars.dat"))
    np.savetxt("sim.dat", h[MONTHS][:, np.load("index.npy")].ravel())
