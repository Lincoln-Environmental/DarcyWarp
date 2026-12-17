# SPDX-License-Identifier: AGPL-3.0-or-later
"""Constant-area lake nodes for SFR2 OUTSEG and IUPSEG links."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SFR2Lake:
    """One aquifer connection. Use zero-based DIS indices and native model units.

    Inflow is volumetric. Precipitation and evaporation are depths per time.
    The initial volume is area times the difference between stage and bottom.
    """

    cell: tuple[int, int, int]
    bottom: float
    stage: float
    area: float
    conductance: float = 0.0
    inflow: float = 0.0
    precipitation: float = 0.0
    evaporation: float = 0.0

    def __post_init__(self):
        rates = [self.conductance, self.inflow, self.precipitation, self.evaporation]
        if (
            not np.isfinite([self.bottom, self.stage, self.area, *rates]).all()
            or self.area <= 0
            or self.stage < self.bottom
            or min(rates) < 0
        ):
            raise ValueError("Invalid lake geometry, stage or forcing")


def insert_lakes(stream, data, lengths, inflows):
    """Insert one storage control volume at its topological position."""
    nodes = stream.order
    real = iter(zip(lengths, inflows, strict=True))
    counts, supply = zip(*(next(real) if s > 0 else (1, stream.lakes[-s].inflow) for s in nodes), strict=True)
    lake = np.repeat(np.asarray(nodes) < 0, counts)
    result = {k: np.zeros((len(lake), *v.shape[1:]), dtype=v.dtype) for k, v in data.items()}
    for k, v in data.items():
        result[k][~lake] = v
    reach = np.zeros(len(lake), dtype=int)
    reach[~lake] = stream.mapping.reach
    stream.reach = reach
    for i, s in enumerate(np.repeat(nodes, counts)):
        if s >= 0:
            continue
        spec = stream.lakes[-s]
        origin = np.ravel_multi_index(spec.cell, stream.mapping.a.shape)
        result["cell"][i] = stream.mapping.well(origin)
        result["method"][i] = -1
        result["length"][i] = spec.area
        result["top"][i] = spec.bottom
        result["depth"][i] = spec.stage - spec.bottom
        result["bed_k"][i] = spec.conductance
        result["lateral"][i] = [0.0, spec.area * spec.precipitation, spec.area * spec.evaporation]
        result["soil"][i] = [0.0, 1.0, 2.0, 1.0]
    return result, np.asarray(counts), np.asarray(supply, dtype=float)
