# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the installed wheel using only a prepared setup and saved native heads."""

import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.solver_profiles import load_controls
from DARCY_WARP_PACKAGE.validation.mf6_heads import append_completed


def verify_installation(*, setup, reference, output, expected_steps, maximum_error_m):
    """Verify installed profiles, a full prepared solve, conserved flow and native heads.

    :param setup: Prepared four-step confined model.
    :param reference: Double-precision native MF6 head history.
    :param output: New run directory.
    :param expected_steps: Number of reference timesteps.
    :param maximum_error_m: Maximum permitted head error in metres.
    :return: Worst head discrepancy in metres.
    """
    from DARCY_WARP_PACKAGE.validation.ghb_mf6_parity import file_digest
    import hashlib

    assert file_digest(path=reference) == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert callable(create_solver)
    assert find_spec("flopy") is None
    assert find_spec("working_tests") is None
    for profile in ("npf_confined_runtime_controls.json", "npf_runtime_controls.json",
                    "npf_ghb_five_level_controls.json"):
        assert load_controls(name=profile)["multigrid"]["levels"] > 0
    report = run_mf6_model(model_directory=setup, output_directory=output, device="cpu", verbose=False)
    assert report["accepted_steps"] == expected_steps
    assert report["stopping_policy"] == "qualified"
    for row in report["steps"]:
        checks = row["physical_acceptance"]
        assert checks["strict_policy_accepted"] and checks["local_balance_valid"]
        assert checks["prescribed_head_error_max_m"] == 0
        assert abs(checks["signed_imbalance"]) <= 1e-8 * checks["gross_throughput"]
    comparison = output / "native-heads.csv"
    assert append_completed(native_path=reference, candidate_path=output / "darcywarp.hds",
                            csv_path=comparison, shape=report["shape"], metres_per_unit=1.,
                            setup=setup) == expected_steps
    with comparison.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(int(row["compared_cells"]) == report["active_cells"]
               and int(row["unmatched_sentinels"]) == 0 for row in rows)
    maximum = max(float(row["head_max_m"]) for row in rows)
    assert maximum <= maximum_error_m
    return maximum


if __name__ == "__main__":
    fixture_directory = Path(__file__).resolve().parent
    setup = fixture_directory / "confined-four-steps.dw"
    reference = fixture_directory / "confined-four-steps.mf6-heads"
    expected_steps = 4
    maximum_error_m = 1e-7
    with TemporaryDirectory() as temporary:
        error = verify_installation(setup=setup, reference=reference, output=Path(temporary),
                                    expected_steps=expected_steps, maximum_error_m=maximum_error_m)
    print(f"Wheel accepted {expected_steps} steps. Maximum native head difference {error:.3g} m.")

