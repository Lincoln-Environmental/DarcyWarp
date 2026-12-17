"""Conservative heat transport on accepted DarcyWarp water budgets."""

import numpy as np

from ._heat import HeatBudget, HeatProperties, HeatSolver
from ._refined_transport import LeafHeat as RefinedHeat
from ._transport_core.mesh import StructuredGrid3D
from ._transport_core.particles.native_darcywarp import (
    _cells,
    darcywarp_particle_interval,
    darcywarp_transport_grid,
)
from .local_water import LocalWaterReceipt

__all__ = ["DarcyHeat", "RefinedHeat", "HeatBudget", "HeatProperties", "HeatSolver"]


class DarcyHeat:
    """Replay accepted steady or transient flow on a fixed bulk thermal grid.

    Structured thermal fields follow ascending physical (z,y,x). Local cells
    keep (layer, leaf) order. Package temperatures are in native order.
    Structured 2D needs an explicit total model thickness in metres.
    Local storage follows the hydraulic saturation. Structured heat starts
    with physical pore-water volume. Subsequent changes use accepted storage.
    """

    def __init__(
        self,
        receipt,
        properties,
        initial_temperature,
        *,
        time_unit_seconds,
        thickness_m=None,
        row_order="increasing_y",
        **options,
    ):
        self.time_unit_seconds = float(time_unit_seconds)
        if not np.isfinite(self.time_unit_seconds) or self.time_unit_seconds <= 0:
            raise ValueError("Specify a finite positive model time unit in seconds")
        self.row_order = row_order
        self.dimension = receipt.dimension
        self._local = isinstance(receipt, LocalWaterReceipt)
        if self._local:
            if thickness_m is not None or row_order != "increasing_y":
                raise ValueError("Local heat uses native (layer, leaf) order and the hydraulic thickness")
            self.heat = RefinedHeat(
                receipt, properties, initial_temperature,
                time_unit_seconds=self.time_unit_seconds, **options
            )
            self._inventory = self._last_head = None
            return
        grid = darcywarp_transport_grid(receipt, row_order=row_order)
        if not isinstance(grid, StructuredGrid3D):
            raise TypeError(
                "Heat requires orthogonal layers without pass-through cells"
            )
        self._flow_grid = grid
        self._thickness = None
        if self.dimension == 2:
            if thickness_m is None or not np.isfinite(thickness_m) or thickness_m <= 0:
                raise ValueError("Specify positive physical 2D bulk thickness_m")
            self._thickness = float(thickness_m)
            grid = StructuredGrid3D(
                grid.nx,
                grid.ny,
                1,
                x_faces=grid.x_faces,
                y_faces=grid.y_faces,
                z_faces=[0.0, self._thickness],
                active=grid.active,
            )
        elif thickness_m is not None:
            raise ValueError("Use the native 3D thickness")
        self.heat = HeatSolver(grid, properties, initial_temperature, **options)
        porosity = self.heat.porosity
        if row_order == "decreasing_y":
            porosity = porosity[:, ::-1]
        self._porosity = porosity[0] if self.dimension == 2 else porosity[::-1]
        self._inventory = None
        self._last_head = None

    def checkpoint(self):
        return self.heat.checkpoint(), self._inventory, self._last_head

    def restore(self, saved):
        self.heat.restore(saved[0])
        self._inventory, self._last_head = saved[1:]

    def _mixed_temperature(self, receipt, temperatures):
        unknown = set(temperatures).difference(receipt.source_components)
        if unknown:
            raise ValueError(f"Unknown source packages {sorted(unknown)}")
        weighted = np.zeros(receipt.shape)
        total = np.zeros(receipt.shape)
        for name, source in receipt.source_components.items():
            rates = source.injection_rate
            if np.any(rates > 0):
                if name not in temperatures:
                    raise ValueError(
                        f"Missing temperature for inflowing package {name}"
                    )
                weighted += rates * np.broadcast_to(
                    np.asarray(temperatures[name], dtype=float), receipt.shape
                )
                total += rates
        if not np.allclose(total, receipt.injection_rate, rtol=1.0e-12, atol=0):
            raise ValueError("Package inflows differ from gross injection")
        np.divide(weighted, total, out=weighted, where=total > 0)
        return _cells(
            weighted, receipt, self.row_order, "injection_temperature", signed=True
        )

    def advance(
        self, receipt, *, duration_s=None, package_temperatures=None, **thermal
    ):
        """For steady water, specify duration_s or omit it to solve steady heat.

        Transient water always uses the native timestep. Supply either a mixed
        injection_temperature in heat order or package_temperatures by name.
        """
        if self._local != isinstance(receipt, LocalWaterReceipt):
            raise ValueError("Hydraulic grid type changed")
        if self._local:
            return self.heat.advance(
                receipt, duration_s=duration_s,
                package_temperatures=package_temperatures, **thermal
            )
        if receipt.dimension != self.dimension:
            raise ValueError("Hydraulic dimension changed")
        if receipt.dt is not None and duration_s is not None:
            raise ValueError("Cannot override the accepted hydraulic timestep")
        if self._last_head is not None and receipt.dt is not None:
            active = np.asarray(receipt.active, dtype=bool)
            if not np.allclose(
                self._last_head[active],
                receipt.head_start[active],
                rtol=0,
                atol=1.0e-10,
            ):
                raise ValueError("Discontinuous hydraulic head history")
        if package_temperatures is not None:
            if "injection_temperature" in thermal:
                raise ValueError("Choose mixed or per-package temperatures")
            thermal["injection_temperature"] = self._mixed_temperature(
                receipt, package_temperatures
            )
        steady = receipt.dt is None and duration_s is None
        # Unit interval converts steady discharges to SI rates without
        # prescribing a fictitious thermal timestep.
        seconds = 1.0 if steady else duration_s
        thickness = (
            self._thickness if receipt.saturated_thickness_start is None else None
        )
        packet = darcywarp_particle_interval(
            self._flow_grid,
            receipt,
            effective_porosity=self._porosity,
            start_time=self.heat.time_s,
            time_unit_seconds=self.time_unit_seconds,
            steady_duration=seconds,
            saturated_thickness=thickness,
            row_order=self.row_order,
            water_balance_atol=self.heat.water_atol,
            water_balance_rtol=self.heat.water_rtol,
        )
        if np.size(getattr(receipt, "link_rate", ())):
            raise ValueError("Nonlocal pass-through flow is unsupported")
        dt = packet.end_time - packet.start_time
        pore_space = self.heat.porosity * self.heat.grid.cell_volumes
        if np.any(
            np.maximum(packet.water_volume_start, packet.water_volume_end)
            > pore_space + 1.0e-12
        ):
            raise ValueError("Saturated thickness exceeds the thermal domain")
        start = (
            packet.water_volume_start if self._inventory is None else self._inventory
        )
        end = start + packet.hydraulic_storage_change
        budget = self.heat.advance(
            None if steady else dt,
            water_start=start,
            water_end=None if steady else end,
            theta_end=packet.water_volume_end / self.heat.grid.cell_volumes,
            qx=packet.qx_volume / dt,
            qy=packet.qy_volume / dt,
            qz=packet.qz_volume / dt,
            injection=packet.injection_volume / dt,
            extraction=packet.extraction_volume / dt,
            **thermal,
        )
        self._inventory = end
        self._last_head = receipt.head_end.copy()
        return budget
