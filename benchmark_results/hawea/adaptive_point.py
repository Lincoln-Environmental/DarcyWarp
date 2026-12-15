"""Unperturbed comparison from the two original point estimates with seven trials."""

import sys

import numpy as np

from adaptive_centre import OUT
from adaptive_rml import LIMIT, Adaptive, checkpoint
from blank_fit import Design
from blank_run import domain, metrics
from twin_sensitivity import predict


class Point(Adaptive):
    def start(self, i):
        self.prior = np.zeros(self.d.n)
        self.noise = np.zeros(self.d.t.number)
        self.shifts = np.zeros(5)
        self.G0 = self.G
        self.dry0 = self.dry(self.weekly)
        return {
            "z": self.z,
            "pred": self.fine,
            "raw": self.weekly,
            "loss": self.loss(self.z, self.fine),
            "phi": metrics(self.d.t, self.fine)["phi"],
        }

    def calculate(self):
        fit = self.fit(-1, limit=LIMIT + 2)
        d = Design(domain(False))
        runs = [predict(d, fit["picked"], fit["end"], factor) for factor in (1.0, 1.2)]
        fit.pop("end")
        checkpoint(
            OUT / f"point_{self.draw}.npz",
            **fit,
            levels=np.stack([r[0] for r in runs]),
            flux=np.stack([r[1] for r in runs]),
            future_trace=np.stack([r[2] for r in runs]),
            future_retries=np.asarray([r[3] for r in runs]),
        )
        print("complete point", self.draw, flush=True)


if __name__ == "__main__":
    Point(int(sys.argv[1])).calculate()
