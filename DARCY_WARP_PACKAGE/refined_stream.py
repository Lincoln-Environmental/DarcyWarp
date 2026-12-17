# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conservative, well-mixed solute and sensible heat routing using accepted SFR transfers."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ._refined_transport import DarcyTransport, LeafHeat
from .refined_adjoint import _transpose_solve


@dataclass(frozen=True)
class StreamBudget:
    groundwater: object
    storage: float
    external: float
    to_aquifer: float
    outlet: float
    error: float
    iterations: int


class StreamTransport:
    """One well-mixed reservoir per SFR reach, implicit in time and downstream.

    Bind one instance per native-order groundwater scalar. All stream rates
    in StreamBudget are mass/s or W. External inflow includes precipitation
    and runoff. Solute stays in the stream on evaporation, while evaporated
    water carries its sensible heat. Use a separate power load for latent heat.
    """

    def __init__(self, water, aquifer, initial, *, initial_volume=None):
        if not isinstance(aquifer, (DarcyTransport, LeafHeat)):
            raise TypeError("Use DarcyTransport or RefinedHeat in native order")
        self.aquifer = aquifer
        self.heat = isinstance(aquifer, LeafHeat)
        self.factor = getattr(aquifer, "cw", 1.0)
        records = water.package_entries["sfr"]
        self.ids = records.identifiers
        self.state = self._field(initial)
        self.volume = None if initial_volume is None else self._field(initial_volume)
        if self.volume is not None and (self.volume < 0.0).any():
            raise ValueError("Negative initial channel volume")
        self.time_s = aquifer.time_s

    def _field(self, x):
        field = np.broadcast_to(np.asarray(x, float), (len(self.ids),)).copy()
        if not np.isfinite(field).all() or (not self.heat and (field < 0.0).any()):
            raise ValueError("Invalid reach value")
        return field

    def advance(
        self,
        water,
        *,
        inflow,
        duration_s=None,
        packages=None,
        loading_rate=0.0,
        tolerance=1.0e-11,
        max_iterations=50,
        **forcing,
    ):
        """Advance both domains atomically. Supply reach inflow values and other packages."""
        a = self.aquifer
        if self.time_s != a.time_s or not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("Check channel time and convergence tolerance")
        secs = a._duration(water, duration_s)
        if secs is None:
            raise ValueError("Channel transport needs an interval")
        unit = a.unit
        records = water.package_entries["sfr"]
        if records.identifiers != self.ids:
            raise ValueError("SFR network changed")
        n = len(self.ids)
        meta = records.metadata

        def data(key):
            return np.array([m[key] for m in meta], float)

        index = {(m["package_index"], m["reach_index"]): i for i, m in enumerate(meta)}
        links = [
            (i, index[m["package_index"], j], v / unit)
            for i, m in enumerate(meta)
            for j, v in zip(m["downstream_reaches"], m["connection_rates"], strict=True)
        ]
        route = sparse.csr_matrix(
            ([v for i, j, v in links], ([j for i, j, v in links], [i for i, j, v in links])),
            shape=(n, n),
        )
        external = (
            data("external_inflow_rate")
            + data("rainfall_rate")
            + np.maximum(data("runoff_rate"), 0.0)
        ) / unit
        outlet = (data("outlet_rate") + np.maximum(-data("runoff_rate"), 0.0)) / unit
        evap = data("evaporation_rate") / unit
        to_gw = np.maximum(records.rates, 0.0) / unit
        from_gw = np.maximum(-records.rates, 0.0) / unit
        outgoing = np.asarray(route.sum(axis=0)).ravel() + outlet + to_gw
        incoming = np.asarray(route.sum(axis=1)).ravel() + external + from_gw
        # Use water transferred at the same endpoints as the aquifer. Physical
        # SFR storage can use different time weights, so retain a separate
        # conservative routing inventory, exactly as for elastic aquifers.
        change = secs * (incoming - outgoing - evap)
        if self.volume is None:
            end = data("storage_volume")
            start = end - change
        else:
            start = self.volume
            end = start + change
        if np.minimum(start, end).min() < -1.0e-10:
            raise ValueError("SFR endpoint rates exhaust channel storage. Reduce hydraulic dt")
        start, end = np.maximum(start, 0.0), np.maximum(end, 0.0)
        sink = outgoing + (evap if self.heat else 0.0)
        diagonal = end / secs + sink
        fixed = diagonal == 0.0
        system = sparse.diags(diagonal + fixed) - route
        external_load = external * self._field(inflow) + self._field(loading_rate) / self.factor
        rhs = start * self.state / secs + external_load
        cells = records.cells
        connected = cells >= 0
        if np.any((~connected) & (records.rates != 0.0)):
            raise ValueError("SFR exchange has no aquifer cell")

        def mix(rates):
            return np.bincount(
                cells[connected], weights=rates[connected], minlength=a.active.size
            ).reshape(a.shape)

        gross = mix(to_gw)
        injection = dict(packages or {})
        if "sfr" in injection:
            raise ValueError("The channel supplies the SFR inflow values")
        snapshot = a.checkpoint()
        old = a._state.ravel()[cells]
        try:
            for iteration in range(1, max_iterations + 1):
                b = rhs + from_gw * old
                if (abs(b[fixed]) > 1.0e-14).any():
                    raise ValueError("Cannot add a load to an isolated dry reach")
                value = _transpose_solve(system.T, b, a.device)
                injection["sfr"] = np.divide(
                    mix(to_gw * value), gross, out=np.zeros_like(gross), where=gross > 0.0
                )
                a.restore(snapshot)
                key = "package_temperatures" if self.heat else "package_concentrations"
                budget = a.advance(water, duration_s=duration_s, **{key: injection}, **forcing)
                new = a._state.ravel()[cells]
                defect = system @ value - rhs - from_gw * new
                scale = np.linalg.norm(abs(rhs) + from_gw * abs(new) + diagonal * abs(value))
                if np.linalg.norm(defect) <= tolerance * max(scale, 1.0e-15):
                    break
                old = new
            else:
                raise RuntimeError("Stream and aquifer exchange failed to converge")
            storage = np.sum(end * value - start * self.state) / secs
            flux = np.sum(to_gw * value - from_gw * new)
            exit_rate = np.sum((outlet + (evap if self.heat else 0.0)) * value)
            error = storage + flux + exit_rate - external_load.sum()
            if abs(error) > tolerance * max(scale, 1.0e-15) * np.sqrt(n):
                raise RuntimeError("Channel mass or energy budget failed")
        except Exception:
            a.restore(snapshot)
            raise
        self.state, self.volume, self.time_s = value, end, a.time_s
        return StreamBudget(
            budget,
            *(self.factor * v for v in (storage, external_load.sum(), flux, exit_rate, error)),
            iteration,
        )
