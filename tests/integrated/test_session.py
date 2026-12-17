# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise real hydraulic trials through feedback, rollback and restart."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.integrated import (
    Aquifer,
    BalanceError,
    Budget,
    Controls,
    DomainError,
    Land,
    Outlet,
    RejectedStep,
    Session,
)
from DARCY_WARP_PACKAGE.physics.sfr import SFRNetwork
from examples.integrated_hydrology import experiment


def changed(session, **options):
    args = dict(
        land=session.land,
        irrigation=session.schedule.config,
        aquifer=session.aquifer,
        weather=session.weather,
        controls=session.controls,
    )
    args.update(options)
    return Session(**args)


def same(a, b):
    assert a.keys() == b.keys()
    for name, field in a.items():
        np.testing.assert_array_equal(field, b[name], err_msg=name)


def check_restart_wet_midnight_and_cumulative_accounting(tmp_path):
    s = experiment(storage=1.0)
    first = [s.advance() for _ in range(5)]
    assert first[0].groundwater.pumping[0] == pytest.approx(800.0)
    assert first[0].delivered_net.sum() == pytest.approx(640.0)
    assert first[0].budget.application_loss == pytest.approx(160.0)
    assert first[0].groundwater.stream_gain[0] > 0.0
    assert s.elapsed == 86400 and s.land.surface.depth.sum() > 0.0
    assert np.all(s.days_since[:, :2] == 1.0)
    file = tmp_path / "state.bin"
    s.save(file)
    resumed = experiment(storage=1.0)
    resumed.load(file)
    rest = list(s.run())
    replay = list(resumed.run())
    same(s._state(), resumed._state())
    assert len(replay) == len(rest)
    assert rest[0].start.day == 29
    assert sum(row.groundwater.pumping.sum() for row in rest) == 0.0
    assert abs(Budget.total(row.budget for row in first + rest).residual) < 1e-5
    assert s.budget.precipitation == pytest.approx(1600.0)
    with pytest.raises(ValueError, match="incompatible"):
        experiment(storage=1.0, rain=30.0).load(file)
    before = s._state()
    file.write_bytes(file.read_bytes()[:-13])
    with pytest.raises(ValueError, match="corrupt"):
        s.load(file)
    same(s._state(), before)


def check_rejected_trial_restores_every_store(where, monkeypatch):
    opts = dict(controls=Controls(max_retries=0), storage=1.0)
    s = experiment(**opts)
    before = s._state()
    target, attribute = {
        "soil": (Land, "advance"),
        "stream": (Aquifer, "solve"),
        "budget": (Budget, "verify"),
    }[where]
    original = getattr(target, attribute)

    def reject(*args, **kwargs):
        original(*args, **kwargs)
        raise BalanceError("injected")

    with monkeypatch.context() as m:
        m.setattr(target, attribute, reject)
        with pytest.raises(RejectedStep, match="injected"):
            s.advance()
    same(s._state(), before)
    control = experiment(**opts)
    control.advance()
    s.advance()
    same(s._state(), control._state())


def check_subdivision_and_partial_delivery_restart(tmp_path, monkeypatch):
    s = experiment()
    original = Aquifer.solve

    def reject_long(a, **kwargs):
        if kwargs["seconds"] > 10800:
            raise RejectedStep("test interval limit")
        return original(a, **kwargs)

    monkeypatch.setattr(Aquifer, "solve", reject_long)
    a = s.advance()
    assert a.seconds == 10800 and a.retries == 1
    path = tmp_path / "part.bin"
    s.save(path)
    t = experiment()
    t.load(path)
    b = t.advance()
    assert a.requested_net.sum() + b.requested_net.sum() == pytest.approx(640.0)
    assert a.groundwater.pumping.sum() + b.groundwater.pumping.sum() == pytest.approx(800.0)
    s.advance()
    same(t._state(), s._state())


def check_operating_heads_and_no_supply():
    s = experiment(operating_heads=(11.0, 13.0))
    a = s.advance()
    assert a.iterations > 1
    assert a.groundwater.pumping.item() == pytest.approx(
        800 * (a.groundwater.head[0, 0, 0] - 11) / 2, abs=1e-7
    )
    assert a.unmet_net.sum() == pytest.approx(640.0 - 0.8 * a.groundwater.pumping.sum())
    no = experiment(operating_heads=(13.0, 14.0))
    d = no.advance()
    assert not no.irrigated.any()
    assert d.delivered_net.sum() == d.groundwater.pumping.sum() == 0
    assert d.unmet_net.sum() == pytest.approx(640.0)
    fail = experiment(
        operating_heads=(11.0, 13.0), controls=Controls(feedback_iterations=1, max_retries=0)
    )
    with pytest.raises(RejectedStep):
        fail.advance()
    assert fail.elapsed == 0


def check_split_supply_independent_quota_and_trigger():
    base = experiment()
    cfg = base.schedule.config
    first = replace(cfg.wells[0], shares=cfg.wells[0].shares * 0.5, quota_m3_day=150.0)
    second = replace(first, quota_m3_day=300.0, cell=(0, 0, 1))
    s = changed(base, irrigation=replace(cfg, wells=(first, second)))
    a = s.advance()
    np.testing.assert_allclose(a.groundwater.pumping, [150.0, 300.0])
    assert a.unmet_net.sum() == pytest.approx(280.0)
    assert experiment(deficit=30.0).advance().groundwater.pumping.item() == 0.0
    with pytest.raises(ValueError, match="shares"):
        changed(experiment(), irrigation=replace(cfg, wells=(first,)))
    limited = replace(cfg.wells[0], quota_m3_day=500.0)
    ranked = replace(cfg, wells=(limited,), priority=[[0, 1, 0, 0], [0, 1, 0, 0]])
    step = changed(experiment(), irrigation=ranked).advance()
    np.testing.assert_allclose(step.planned_by_well[0], [[200.0, 50.0, 0, 0], [200.0, 50.0, 0, 0]])
    np.testing.assert_allclose(step.delivered_net, 0.8 * step.planned_by_well[0])
    assert step.groundwater.pumping.sum() == pytest.approx(500.0)
    assert step.precipitation.sum() == 0


def check_multi_reach_asymmetric_faces():
    b = experiment()
    old = b.aquifer.sfr
    r = old.network.reaches[0]
    net = SFRNetwork([r, replace(r, cell=(0, 0, 0))], [])
    pkg = replace(
        old,
        network=net,
        inflow=[1.0, 2.0],
        lateral=[0.0, 0.0],
        reach_status=None,
        rainfall=None,
        evaporation=None,
        constant_stage=None,
    )
    land = Land(
        elevation_m=b.land.elevation,
        spacing_m=100.0,
        manning_n=0.04,
        paw_mm=100.0,
        raw_mm=40.0,
        initial_smd_mm=0.0,
        soil_config=replace(b.land.soil.config, conductivity_mm_day=0.0),
        outlets=(Outlet("east", 0, 1), Outlet("east", 1, 0)),
    )
    rain = np.zeros((2, 4))
    rain[0, -1] = 25.0
    row = replace(b.weather[0], rain_mm=rain, seconds=1800, reference_et_mm_day=0.0)
    s = changed(b, land=land, aquifer=replace(b.aquifer, sfr=pkg), weather=[row])
    result = s.advance()
    assert result.lateral[0] == 0 < result.lateral[1]
    assert result.lateral[1] == pytest.approx(result.land.outlets[0])
    assert abs(result.budget.residual) < 1e-6


def check_invalid_forcing_and_domain():
    b = experiment()
    w = b.weather
    with pytest.raises(ValueError, match="gap"):
        changed(b, weather=[w[0], replace(w[1], start=w[1].start + timedelta(seconds=1))])
    with pytest.raises(ValueError, match="within"):
        changed(b, weather=[w[0], replace(w[1], reference_et_mm_day=6.0)])
    with pytest.raises(ValueError, match="nonnegative"):
        changed(b, weather=[replace(w[0], rain_mm=np.nan)])
    with pytest.raises(DomainError):
        changed(
            b, aquifer=replace(b.aquifer, convertible=True, initial_head=np.full((1, 1, 2), 22.0))
        )


def check_no_irrigation_and_no_stream():
    b = experiment(runoff=False)
    s = changed(
        b, aquifer=replace(b.aquifer, sfr=None), irrigation=replace(b.schedule.config, wells=())
    )
    a = s.advance()
    assert a.groundwater.pumping.size == 0
    assert a.groundwater.stage.size == 0
    assert abs(a.budget.residual) < 1e-7


def check_submerged_outlet_rejected():
    base = experiment()
    old = base.aquifer.sfr
    reach = replace(old.network.reaches[0], bed_top=19.5, bed_k=0.0)
    package = replace(old, network=SFRNetwork([reach], []))
    s = changed(base, aquifer=replace(base.aquifer, sfr=package))
    before = s._state()
    with pytest.raises(DomainError, match="submerges"):
        s.advance()
    same(s._state(), before)


def check_season_and_capacity():
    base = experiment()
    cfg = base.schedule.config
    system = replace(
        cfg.system, season_start=(9, 1), season_end=(3, 1), max_gross_application_mm_day=3.0
    )
    in_season = changed(base, irrigation=replace(cfg, system=system)).advance()
    assert in_season.groundwater.pumping.sum() == pytest.approx(120.0)
    assert in_season.unmet_net.sum() == pytest.approx(544.0)
    outside = replace(system, season_end=(2, 27))
    start = changed(experiment(), irrigation=replace(cfg, system=outside)).advance()
    assert not start.requested_net.any()
    assert not start.groundwater.pumping.any()


def check_unconfined_and_limited_stream():
    base = experiment(head=8.0, bed_k=50.0)
    aq = replace(base.aquifer, convertible=True, sy=0.2)
    s = changed(base, aquifer=aq)
    step = s.advance()
    gw = step.groundwater
    assert gw.upstream == pytest.approx(25.0)
    assert gw.stream_gain[0] == pytest.approx(-gw.upstream - step.lateral[0])
    assert gw.outlet[0] == pytest.approx(0.0)
    assert gw.head[0, 0, 0] < 8.0 < gw.head[0, 0, 1]
    assert abs(step.budget.residual) < 1e-7


def test_rollback(subtests, tmp_path, monkeypatch):
    with subtests.test(case="restart_wet_midnight_and_cumulative_accounting"):
        folder = tmp_path / "restart_wet_midnight_and_cumulative_accounting"
        folder.mkdir()
        check_restart_wet_midnight_and_cumulative_accounting(folder)
    for phase in ("soil", "stream", "budget"):
        with subtests.test(phase=phase):
            check_rejected_trial_restores_every_store(phase, monkeypatch)
    with subtests.test(case="subdivision_and_partial_delivery_restart"):
        folder = tmp_path / "subdivision_and_partial_delivery_restart"
        folder.mkdir()
        check_subdivision_and_partial_delivery_restart(folder, monkeypatch)


def test_management(subtests):
    with subtests.test(case="season_and_capacity"):
        check_season_and_capacity()
    with subtests.test(case="operating_heads_and_no_supply"):
        check_operating_heads_and_no_supply()
    with subtests.test(case="split_supply_independent_quota_and_trigger"):
        check_split_supply_independent_quota_and_trigger()


def test_catchment(subtests):
    with subtests.test(case="submerged_outlet"):
        check_submerged_outlet_rejected()
    with subtests.test(case="unconfined_and_limited_stream"):
        check_unconfined_and_limited_stream()
    with subtests.test(case="multi_reach_asymmetric_faces"):
        check_multi_reach_asymmetric_faces()
    with subtests.test(case="invalid_forcing_and_domain"):
        check_invalid_forcing_and_domain()
    with subtests.test(case="no_irrigation_and_no_stream"):
        check_no_irrigation_and_no_stream()
