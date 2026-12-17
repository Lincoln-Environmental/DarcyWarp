# SPDX-License-Identifier: AGPL-3.0-only
"""Optional, self-contained integrated hydrology on CPU in double precision."""

from ._vendor.irrigation_demand.controller import IrrigationSystem
from ._vendor.irrigation_demand.crops import (
    CropDefinition,
    CropGrowthStages,
    MonthlyCropCurve,
)
from ._vendor.rushton_recharge.regional_session import RegionalSoilConfig
from .balance import BalanceError, Budget
from .contracts import Controls, Interval, Weather
from .groundwater import Aquifer, RejectedStep
from .irrigation import Irrigation, Well
from .land import Land, Outlet
from .mapping import Grid, RechargeMap
from .session import DomainError, Session

__all__ = [
    "Aquifer",
    "BalanceError",
    "Budget",
    "Controls",
    "CropDefinition",
    "CropGrowthStages",
    "DomainError",
    "Grid",
    "Interval",
    "Irrigation",
    "IrrigationSystem",
    "Land",
    "MonthlyCropCurve",
    "Outlet",
    "RechargeMap",
    "RegionalSoilConfig",
    "RejectedStep",
    "Session",
    "Weather",
    "Well",
]
