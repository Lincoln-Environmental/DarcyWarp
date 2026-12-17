# SPDX-License-Identifier: AGPL-3.0-only
"""Transactional integration of irrigation, kinematic run-on, soil and NPF/SFR."""

from datetime import timedelta

import numpy as np

from ..physics.sfr import ChannelState, SFRConvergenceError
from ..solvers.acceptance import GroundwaterConvergenceError
from . import checkpoint
from .balance import BalanceError, Budget, paired
from .contracts import Controls, Interval, timeline
from .groundwater import RejectedStep
from .irrigation import Schedule
from .mapping import RechargeMap
from .routing import RoutingError


class DomainError(ValueError):
    """A simulated state violates the land model's domain of applicability."""


class Session:
    """Own one realisation. All integrations begin at midnight and use fixed model days."""

    def __init__(self, *, land, aquifer, irrigation, weather, controls=Controls(), seed=0):
        self.land = land
        self.aquifer = aquifer
        self.controls = controls
        self.seed = seed
        self.weather = timeline(weather, land.active)
        self.ends = np.cumsum([row.seconds for row in self.weather])
        self.start = self.weather[0].start
        dates = np.datetime64(self.start.date()) + np.arange((self.ends[-1] + 86399) // 86400)
        self.schedule = Schedule(irrigation, land, aquifer, dates)
        self.wells = tuple(w.cell for w in irrigation.wells)
        self.stage_ceiling = np.full(aquifer.nreach, np.inf)
        for outlet in land.outlets:
            if outlet.reach is not None and (
                type(outlet.reach) is not int or not 0 <= outlet.reach < aquifer.nreach
            ):
                raise ValueError("missing receiving reach")
            if outlet.reach is not None:
                self.stage_ceiling[outlet.reach] = min(
                    self.stage_ceiling[outlet.reach], land.outlet_elevation(outlet)
                )
        self.mapping = RechargeMap(land.grid, aquifer.grid, land.active, aquifer.receivers)
        soil, surface = land.soil, land.surface
        if soil.elapsed_seconds or soil._pending_acceptance is not None:
            raise ValueError("use a fresh land model for each session")
        self.head = aquifer.initial_head.copy()
        self.channel = (
            None
            if not aquifer.sfr or aquifer.sfr.storage_weight is None
            else aquifer.sfr.initial_state()
        )
        self.days_since = self.schedule.controller.initial_days_since_last_irrigation(
            land.active.size
        ).reshape(land.grid.shape)
        self.request = np.zeros_like(self.days_since)
        self.allocated = np.zeros_like(self.schedule.shares)
        self.irrigated = np.zeros_like(land.active)
        self.totals = np.zeros(len(Budget.__dataclass_fields__))
        self.absolute_error = 0.0
        self.elapsed = 0
        self.signature = checkpoint.fingerprint(
            seed,
            aquifer,
            irrigation,
            self.weather,
            controls,
            land.grid,
            land.elevation,
            soil._signature,
            land.outlets,
            land.local_runoff,
            surface.factor,
            surface.roughness,
            surface.cfl,
            surface.maximum_dt,
            soil.smd_mm,
            surface.depth,
            soil.mobile_mm,
            soil.vadose_mm,
        )
        self._check_domain(self.head)

    def _check_domain(self, head, stage=None):
        if stage is not None and (
            not np.isfinite(stage).all() or np.any(stage >= self.stage_ceiling)
        ):
            raise DomainError("stream stage submerges a one-way land outlet")
        aq = self.aquifer
        top = np.argmax(aq.active, axis=0).ravel()
        cols, pixels = self.mapping.weights.nonzero()
        wet = (
            aq.convertible.reshape(len(head), -1)[top[cols], cols]
            & self.land.active.ravel()[pixels]
        )
        level = head.reshape(len(head), -1)[top[cols], cols]
        depth = np.maximum(
            max(self.controls.minimum_clearance_m, self.schedule.profile.root_depth_m.max()),
            self.land.soil.coefficients["root_depth_m"][pixels],
        )
        if np.any(wet & (level >= self.land.elevation.ravel()[pixels] - depth)):
            raise DomainError("water table enters the excluded near-surface zone")

    @property
    def budget(self):
        return Budget(*self.totals)

    def _state(self):
        soil = self.land.soil
        fields = {"soil_" + k: getattr(soil, k).copy() for k in soil._state_names}
        for name in (
            "head",
            "request",
            "allocated",
            "irrigated",
            "days_since",
            "totals",
            "absolute_error",
            "elapsed",
        ):
            fields[name] = np.array(getattr(self, name), copy=True)
        fields["surface"] = self.land.surface.depth.copy()
        fields["pet_registered"] = np.array(soil._pet_registered)
        if self.channel is not None:
            fields["upstream"] = self.channel.upstream.copy()
            fields["downstream"] = self.channel.downstream.copy()
        return fields

    def _restore(self, state):
        soil = self.land.soil
        for k in soil._state_names:
            np.copyto(getattr(soil, k), state["soil_" + k])
        soil._pet_registered = bool(state["pet_registered"])
        soil._pending_acceptance = soil._pending_old_storage = None
        self.elapsed = int(state["elapsed"])
        self.absolute_error = float(state["absolute_error"])
        soil.elapsed_seconds = float(self.elapsed)
        self.land.surface.depth = state["surface"].copy()
        for k in ("head", "request", "allocated", "irrigated", "days_since", "totals"):
            setattr(self, k, state[k].copy())
        if self.channel is not None:
            self.channel = ChannelState(
                state["upstream"], state["downstream"], self.aquifer.sfr.network.fingerprint
            )

    def save(self, path):
        checkpoint.write(path, self.signature, self._state())

    def load(self, path):
        previous = self._state()
        state = checkpoint.read(path, self.signature, previous)
        if (
            not 0 <= int(state["elapsed"]) <= self.ends[-1]
            or any(np.any(v < 0) for k, v in state.items() if k not in {"head", "totals"})
            or np.any(state["soil_smd_mm"] > self.land.soil.paw)
            or bool(state["pet_registered"]) != bool(int(state["elapsed"]) % 86400)
        ):
            raise ValueError("invalid checkpoint state")
        try:
            self._restore(state)
            self.budget.verify()
            self._check_domain(self.head)
        except Exception:
            self._restore(previous)
            raise

    def _trial(self, *, weather, seconds, request, potential, allocation, iteration, retries):
        day = self.elapsed // 86400
        system = self.schedule.config.system
        efficiency = system.application_efficiency
        rain = weather.rain_mm * (seconds / weather.seconds)
        pumping = allocation.sum(axis=(1, 2))
        effective = allocation.sum(axis=0) * efficiency
        pet = weather.reference_et_mm_day * self.schedule.profile.kc[day]
        soil = self.land.advance(
            water_mm=rain + effective * (1000 / self.land.soil_area),
            pet_mm_day=pet,
            seconds=seconds,
            soil_seconds=self.controls.soil_seconds,
        )
        recharge = self.mapping.volumes(soil.recharge)
        lateral = np.zeros(self.aquifer.nreach)
        export = 0.0
        for o, volume in zip(self.land.outlets, soil.outlets, strict=True):
            if o.reach is None:
                export += volume
            else:
                lateral[o.reach] += volume
        paired("outlet destinations", soil.outlets.sum(), lateral.sum() + export)
        gw = self.aquifer.solve(
            head=self.head,
            channel=self.channel,
            seconds=seconds,
            recharge=recharge,
            wells=self.wells,
            pumping=pumping,
            lateral=lateral,
        )
        paired("well allocation", pumping, gw.pumping)
        loss = float((1 - efficiency) * gw.pumping.sum())
        paired("application", gw.pumping.sum(), effective.sum() + loss)
        budget = Budget(
            float(rain.sum() * self.land.soil_area / 1000),
            gw.upstream,
            gw.boundary_in,
            soil.direct_et.sum(),
            soil.root_et.sum(),
            loss,
            export + gw.outlet.sum(),
            gw.boundary_out,
            soil.surface_change,
            soil.soil_change,
            gw.aquifer_change,
            gw.channel_change,
        )
        budget.verify()
        return Interval(
            self.start + timedelta(seconds=self.elapsed),
            seconds,
            soil,
            gw,
            budget,
            request,
            effective,
            np.maximum(0.0, request - effective),
            allocation,
            recharge,
            lateral,
            iteration,
            retries,
            rain * (self.land.soil_area / 1000),
            potential,
            self.seed,
        )

    def _attempt(self, weather, seconds, retries):
        day, clock = divmod(self.elapsed, 86400)
        config = self.schedule.config
        if clock == 0:
            self.request, self.allocated = self.schedule.decide(
                day, self.land.soil, self.days_since
            )
            self.irrigated.fill(False)
        fraction = seconds / config.duration_s if clock < config.duration_s else 0.0
        request = self.request * fraction
        potential = self.allocated * fraction
        trial = potential.copy()
        feedback = any(w.operating_heads is not None for w in config.wells) and potential.any()
        planned = self._state() if feedback else None
        previous = None
        for iteration in range(1, self.controls.feedback_iterations + 1):
            if iteration > 1:
                self._restore(planned)
            result = self._trial(
                weather=weather,
                seconds=seconds,
                request=request,
                potential=potential,
                allocation=trial,
                iteration=iteration,
                retries=retries,
            )
            gw = result.groundwater
            if not feedback:
                break
            availability = np.array([w.availability(gw.head) for w in config.wells])
            target = potential * availability[:, None, None]
            settled = np.allclose(target, trial, rtol=1e-10, atol=1e-10)
            settled &= np.allclose(target.sum(axis=(1, 2)), gw.pumping, rtol=1e-10, atol=1e-10)
            if settled and (
                previous is None
                or (
                    np.allclose(previous.head, gw.head, atol=1e-8, rtol=0)
                    and np.allclose(previous.stream_gain, gw.stream_gain, atol=1e-8, rtol=1e-8)
                )
            ):
                if np.all(gw.pumping[availability == 0] == 0):
                    break
            previous = gw
            trial = trial + self.controls.damping * (target - trial)
            trial[availability == 0] = 0.0
        else:
            raise RejectedStep("well delivery feedback failed to converge")
        self._check_domain(gw.head, gw.stage)
        self.head, self.channel = gw.head.copy(), gw.channel
        self.irrigated |= result.delivered_net > 0
        self.elapsed += seconds
        if self.elapsed % 86400 == 0:
            self.days_since = np.where(self.irrigated, 1.0, self.days_since + 1.0)
        self.totals += np.array(list(vars(result.budget).values()))
        self.absolute_error += abs(result.budget.residual)
        self.budget.verify()
        return result

    def advance(self):
        """Publish one accepted groundwater step. On failure all state rolls back."""
        if self.elapsed >= self.ends[-1]:
            raise StopIteration
        idx = int(np.searchsorted(self.ends, self.elapsed, side="right"))
        clock = self.elapsed % 86400
        duration = self.schedule.config.duration_s
        seconds = min(
            self.controls.groundwater_seconds,
            int(self.ends[idx]) - self.elapsed,
            86400 - clock,
            duration - clock if clock < duration else 86400,
        )
        before = self._state()
        for retry in range(self.controls.max_retries + 1):
            try:
                return self._attempt(self.weather[idx], seconds, retry)
            except (
                RejectedStep,
                SFRConvergenceError,
                GroundwaterConvergenceError,
                RoutingError,
                BalanceError,
            ) as error:
                self._restore(before)
                if retry == self.controls.max_retries or seconds // 2 < self.controls.min_seconds:
                    raise RejectedStep(
                        f"{self.start + timedelta(seconds=self.elapsed)}: {error}"
                    ) from error
                seconds //= 2
            except BaseException:
                self._restore(before)
                raise

    def run(self):
        """Stream results without retaining the complete gridded history."""
        while self.elapsed < self.ends[-1]:
            yield self.advance()
