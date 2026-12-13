"""Training-only problem. Holdout values are consumed only by the scoring pass."""

import numpy as np

from .fields import Cells, Pilots, split
from .hydraulics import Budget, Native, case_data


class Problem:
    def __init__(self, kind):
        c = case_data()
        self.map = Cells(c) if kind == "cells" else Pilots(c, kind)
        self.flow = Native(c)
        self.budget = Budget(self.flow)
        self.cells, xy, y, w, test = split(c)
        self.train = ~test
        self.xy, self.y, self.w = xy[self.train], y[self.train], w[self.train]
        self.obs = self.cells[self.train]
        self.target = self.y
        self.centre = np.zeros(self.map.n)
        del c.obs_df

    def predict(self, x):
        self.t = self.map.field(x)
        self.h = self.flow.forward(self.t)
        self.stats = self.budget.check(self.t, self.h)
        self.pred = self.h[self.cells]
        return self.pred[self.train]

    def jvp(self, v):
        return self.w * self.flow.jvp(self.map.jvp(v))[self.obs]

    def vjp(self, v):
        seed = np.bincount(self.obs, v * self.w, len(self.h))
        return self.map.vjp(self.flow.vjp(seed))

    def evaluate(self, x, weight=1.0, gradient=True):
        pred = self.predict(x)
        residual = self.w * (pred - self.target)
        data = residual @ residual
        reg, grad = self.map.penalty(x - self.centre)
        self.stats.update(
            data=data,
            reg=reg,
            phi=data + reg,
            rmse=np.sqrt(np.mean((pred - self.y) ** 2)),
        )
        if gradient:
            self.flow.bind()
            grad += (2.0 * weight) * self.vjp(residual)
        return weight * data + reg, grad
