# SPDX-License-Identifier: AGPL-3.0-or-later
"""Public MF6 restart, verification coverage and gross package-flow checks."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.mf6_checkpoint import HEAD_HEADER, RunCheckpoint
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
from DARCY_WARP_PACKAGE.validation import mf6_budgets, mf6_heads
from test_mf6_import import make_simulation


@pytest.mark.parametrize("change", ["conductivity", "external recharge", "time grid", "prepared storage", "journal"])
def test_rejected_resume_preserves_every_file(tmp_path, monkeypatch, change):
    """Mutate physical inputs or committed records behind an interrupted public run."""
    workspace = tmp_path / "workspace"
    make_simulation(workspace)
    external = workspace / "recharge.dat"
    np.savetxt(external, np.full((3, 5), .001))
    recharge = workspace / "aquifer.rcha"
    recharge.write_text(recharge.read_text().replace("CONSTANT       0.00100000", "OPEN/CLOSE recharge.dat"))
    source = workspace
    if change == "prepared storage":
        source = tmp_path / "input.dw"
        prepare_mf6_setup(model_directory=workspace, setup_file=source)
    save = RunCheckpoint.save

    def interrupt(self, **kwargs):
        """Leave valid committed bytes followed by an uncommitted tail."""
        if kwargs["record"]["kper"] == 2:
            raise InterruptedError("test checkpoint")
        save(self, **kwargs)

    run = tmp_path / "run"
    with monkeypatch.context() as guard:
        guard.setattr(RunCheckpoint, "save", interrupt)
        with pytest.raises(InterruptedError):
            run_mf6_model(model_directory=source, output_directory=run, device="cpu", verbose=False)
    if change == "external recharge":
        np.savetxt(external, np.full((3, 5), .005))
    elif change == "conductivity":
        path = workspace / "aquifer.npf"
        path.write_text(path.read_text().replace("2.00000000", "4.00000000"))
    elif change == "time grid":
        path = workspace / "import.tdis"
        path.write_text(path.read_text().replace("3.00000000  2", "4.00000000  2"))
    elif change == "prepared storage":
        path = workspace / "aquifer.sto"
        path.write_text(path.read_text().replace("0.00100000", "0.00200000"))
        prepare_mf6_setup(model_directory=workspace, setup_file=source, overwrite=True)
    else:
        path = run / "darcywarp_steps.jsonl"
        row = json.loads(path.read_bytes())
        row["kstp"] += 1
        path.write_text(json.dumps(row) + "\n")
    before = {p.name:p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match="Checkpoint|committed"):
        run_mf6_model(model_directory=source, output_directory=run, device="cpu", resume=True, verbose=False)
    assert before == {p.name:p.read_bytes() for p in run.iterdir()}


def _record(*, heads, period):
    """Encode double-precision test heads for one layer and timestep.

    :param heads: Horizontal head values.
    :param period: One-based period.
    :return: Serialized MF6 head.
    """
    return HEAD_HEADER.pack(1, period, 1., float(period), b"HEAD".ljust(16), len(heads), 1, 1) + np.array(heads, dtype="<f8").tobytes()


def test_alias_and_unmatched_active_head(tmp_path):
    """Detect a two-cell false pass and aliases before changing an input."""
    from working_tests.report_mf6_interoperability import summarize
    native = tmp_path / "native"
    dw = tmp_path / "candidate"
    native.write_bytes(_record(heads=[2., 1e30], period=1))
    dw.write_bytes(_record(heads=[2., 3.], period=1))
    csv_path = tmp_path / "heads.csv"
    args = dict(native_path=native, candidate_path=dw, csv_path=csv_path, shape=(1, 1, 2), metres_per_unit=1.)
    assert mf6_heads.append_completed(**args) == 1
    budgets = tmp_path / "budgets.csv"
    budgets.write_text("kper,kstp,package,native_in_m3_day,native_out_m3_day,dw_in_m3_day,dw_out_m3_day,native_discrepancy_percent,dw_discrepancy_percent\n1,1,WEL,0,0,0,0,0,0\n")
    result = summarize(heads=csv_path, budgets=budgets, count=1, steps=[dict(period=1, step=1, dt=1.)])
    assert result["head_max_m"] == 0. and result["unmatched_head_sentinels"] == 1
    assert not result["gates"]["raw_heads_within_high_accuracy_limits"]
    hard = tmp_path / "hard"
    hard.hardlink_to(native)
    linked = tmp_path / "linked"
    linked.symlink_to(dw)
    before = [p.read_bytes() for p in (native, dw, csv_path)]
    for key, alias in (("candidate_path", hard), ("csv_path", linked), ("csv_path", hard)):
        with pytest.raises(ValueError, match="separate files"):
            mf6_heads.append_completed(**dict(args, **{key:alias}))
    assert before == [p.read_bytes() for p in (native, dw, csv_path)]


@pytest.mark.parametrize("problem", ["dry", "malformed", "missing", "unmatched"])
def test_optional_reference_preserves_completed_run(tmp_path, problem):
    """Verify all four accepted steps survive a failed or partial optional comparison."""
    fixture = Path(__file__).parent / "fixtures/prepared/confined-four-steps.dw"
    reference = tmp_path / "reference.hds"
    if problem == "malformed":
        reference.write_bytes(b"bad")
    elif problem in ("dry", "unmatched"):
        raw = bytearray(fixture.with_suffix(".mf6-heads").read_bytes())
        if problem == "dry":
            raw[HEAD_HEADER.size:HEAD_HEADER.size+8] = np.array([1e30], dtype="<f8").tobytes()
        else:
            for offset in range(0, len(raw), HEAD_HEADER.size+15*8):
                period = int.from_bytes(raw[offset+4:offset+8], "little")
                raw[offset+4:offset+8] = (period+12).to_bytes(4, "little")
        reference.write_bytes(raw)
    run = tmp_path / "run"
    result = run_mf6_model(model_directory=fixture, output_directory=run, reference_head_file=reference,
                           device="cpu", verbose=False)
    stored = json.loads((run / "darcywarp_report.json").read_bytes())
    assert result["accepted_steps"] == stored["accepted_steps"] == 4
    assert result["head_history"]["sha256"] == hashlib.sha256((run / "darcywarp.hds").read_bytes()).hexdigest()
    expected = {"dry":"partial_coverage", "malformed":"invalid_reference", "missing":"invalid_reference",
                "unmatched":"no_common_times"}
    assert stored["reference_comparison"]["status"] == expected[problem]


def test_gross_package_exchange_and_physical_identity(tmp_path, pinned_mf6, solver_device):
    """Retain opposing GHB and recharge entries through both input routes and native CBC."""
    import flopy
    workspace = tmp_path / "inputs"
    sim = flopy.mf6.MFSimulation(sim_name="gross", sim_ws=workspace, exe_name=str(pinned_mf6))
    flopy.mf6.ModflowTdis(sim, time_units="days")
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gross", save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=2, top=20., botm=0., delr=1., delc=1., length_units="meters")
    flopy.mf6.ModflowGwfic(gwf, strt=10.)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((0, 0, 0), 10.)])
    cell = (0, 0, 1)
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[(cell, 20., 1.), (cell, 0., 1.)])
    flopy.mf6.ModflowGwfrch(gwf, fixed_cell=True, stress_period_data=[(cell, 10.), (cell, -10.)])
    flopy.mf6.ModflowGwfoc(gwf, budget_filerecord="gross.cbc", head_filerecord="gross.hds",
                            saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])
    sim.write_simulation(silent=True)
    assert sim.run_simulation(silent=True)[0]
    setup = tmp_path / "gross.dw"
    prepare_mf6_setup(model_directory=workspace, setup_file=setup)
    native = mf6_budgets.binary_flows(path=workspace / "gross.cbc")
    identities = []
    for source in (workspace, setup):
        run = tmp_path / (source.name + "-run")
        result = run_mf6_model(model_directory=source, output_directory=run, device=solver_device, verbose=False,
                               reference_head_file=workspace / "gross.hds")
        assert result["head_comparison"][0]["max_abs"] < 1e-12
        identities.append(result["physical_model_id"])
        rows = mf6_budgets.cache_rates(setup=setup, run=run, destination=run / "rates.json")
        for name in ("GHB", "RCH"):
            np.testing.assert_allclose(rows[0]["rates"][name], [10., 10.])
            np.testing.assert_allclose(native[1, 1][name], [10., 10.])
    assert identities[0] == identities[1]
    dry = tmp_path / "two-cell-reference.hds"
    dry.write_bytes(_record(heads=[10., 1e30], period=1))
    partial = run_mf6_model(model_directory=setup, output_directory=tmp_path / "partial-reference",
                            device=solver_device, reference_head_file=dry, verbose=False)
    assert partial["head_comparison"][0]["rmse"] == 0.
    assert partial["head_comparison"][0]["compared_cells"] == 1
    assert partial["reference_comparison"]["status"] == "partial_coverage"
    assert partial["reference_comparison"]["unmatched_active_sentinels"] == 1
    native[1, 1].pop("GHB")
    native[1, 1].instances.pop("GHB")
    output = tmp_path / "partial.csv"
    mf6_budgets.compare(listing=native, steps=rows, volume_factor=1., time_units_per_day=1., output=output)
    with output.open() as stream:
        terms = {row["package"]:row for row in csv.DictReader(stream)}
    assert terms["GHB"]["native_coverage"] == "omitted" and terms["GHB"]["native_in_m3_day"] == ""
    assert float(terms["CHD"]["native_in_m3_day"]) == 0.
    assert all(not row["native_discrepancy_percent"] for row in terms.values())

