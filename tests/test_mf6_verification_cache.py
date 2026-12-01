# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verification caches must describe the exact compared runs."""

import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.mf6_checkpoint import HEAD_HEADER
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.validation import mf6_budgets, mf6_heads


def _head(*, step, height):
    """Encode one complete 1-cell timestep.

    :param step: One-based step.
    :param height: Cell head.
    :return: Native binary record.
    """
    header = HEAD_HEADER.pack(step, 1, step, step, b"HEAD".ljust(16), 1, 1, 1)
    return header + np.array([height], dtype="<f8").tobytes()


def test_interrupted_head_history_and_replaced_prefix(tmp_path, monkeypatch):
    """Resume a partial record, repair an interrupted CSV, and reject altered data."""
    monkeypatch.chdir(tmp_path)
    native = Path("reference heads")
    candidate = Path("candidate heads")
    comparison = Path("comparison.csv")
    first = _head(step=1, height=2.)
    second = _head(step=2, height=3.)
    native.write_bytes(first + second)
    candidate.write_bytes(first + second[:3])
    args = dict(native_path=native, candidate_path=candidate, csv_path=comparison,
                shape=(1, 1, 1), metres_per_unit=1.)
    assert mf6_heads.append_completed(**args) == 1
    comparison.write_bytes(b"torn")
    with candidate.open("ab") as stream:
        stream.write(second[3:])
    assert mf6_heads.append_completed(**args) == 2
    with monkeypatch.context() as guard:
        guard.setattr(mf6_heads, "compare_record", _forbid_reconstruction)
        assert mf6_heads.append_completed(**args) == 2
    # Rewrite the prefix and grow in the same operation on the same inode.
    candidate.write_bytes(_head(step=1, height=4.) + second + b"x")
    mf6_heads.append_completed(**args)
    with comparison.open() as stream:
        assert float(next(csv.DictReader(stream))["head_max_m"]) == 2.
    args["metres_per_unit"] = .3048
    mf6_heads.append_completed(**args)
    with comparison.open() as stream:
        assert float(next(csv.DictReader(stream))["head_max_m"]) == pytest.approx(.6096)
    candidate.write_bytes(first)
    assert mf6_heads.append_completed(**args) == 1
    wrong_report = tmp_path / "original run.json"
    wrong_report.write_text(json.dumps({"steps": [{"kper": 2, "kstp": 1, "totim": 1., "converged": True}]}))
    with pytest.raises(ValueError, match="accepted run report"):
        mf6_heads.append_completed(**args, run_report=wrong_report)


def _forbid_reconstruction(**kwargs):
    """Fail if a valid cache is rebuilt.

    :param kwargs: Unexpected comparison arguments.
    :return: Never returns.
    """
    pytest.fail("Valid verification cache was recomputed")


def test_budget_cache_binds_setup_report_and_alternative(tmp_path, monkeypatch):
    """Verify cache hits, restored histories, report revisions and input path expansion."""
    fixture = Path(__file__).parent / "fixtures" / "prepared" / "confined-four-steps.dw"
    setup = tmp_path / "model with spaces.dw"
    shutil.copyfile(fixture, setup)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    run = Path("run with spaces")
    report = run_mf6_model(model_directory=setup.name, output_directory=run, device="cpu", verbose=False)
    cache = tmp_path / "rates.json"
    args = dict(setup=Path("~") / setup.name, run=run, destination=cache)
    result = mf6_budgets.cache_rates(**args)
    assert len(result) == report["accepted_steps"]
    with monkeypatch.context() as guard:
        guard.setattr(mf6_budgets, "solved_rates", _forbid_reconstruction)
        assert mf6_budgets.cache_rates(**args) == result
    alternate = tmp_path / "restored heads"
    shutil.copyfile(run / "darcywarp.hds", alternate)
    mf6_budgets.cache_rates(**args, candidate_head=alternate)
    assert json.loads(cache.read_bytes())["provenance"]["heads"]["path"] == str(alternate)
    report["steps"][0]["sources"]["wel"]["inflow"] += 1.
    path = run / "darcywarp_report.json"
    path.write_text(json.dumps(report))
    updated = mf6_budgets.cache_rates(**args)
    assert updated[0]["rates"]["WEL"][0] == result[0]["rates"]["WEL"][0] + 1.
    altered = bytearray(alternate.read_bytes())
    altered[-1] ^= 1
    alternate.write_bytes(altered)
    with pytest.raises(ValueError, match="digest differs"):
        mf6_budgets.cache_rates(**args, candidate_head=alternate)
    alternate.write_bytes(alternate.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size differs"):
        mf6_budgets.cache_rates(**args, candidate_head=alternate)
    report["physical_model_id"] = "different prepared physical model"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="physical model differs"):
        mf6_budgets.cache_rates(**args)

