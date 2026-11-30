# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a supported existing MODFLOW 6 model using DarcyWarp.

Edit the explicit paths and device below, then run from the repository root:
python -m examples.run_mf6_model
"""

from pathlib import Path

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model


if __name__ == "__main__":
    archive = Path("USGS_examples")
    case_name = "0101_0102_0103_0105_MF6_SS_Unconfined_250"
    model_directory = archive / "models.01" / case_name
    output_directory = archive / "models.01" / "outputs" / "mf6_import"
    reference_head_file = archive / "outputs.01" / f"outputs.{case_name}" / f"{case_name}.hds"
    device = "cuda:0"

    report = run_mf6_model(
        model_directory=model_directory,
        output_directory=output_directory,
        device=device,
        reference_head_file=reference_head_file,
        overwrite=True,
        ignore_inactive_boundaries=True,
    )

    print(f"Accepted steps: {report['accepted_steps']}")
    print(f"Run time: {report['run_seconds']:.3f} s")
    print(f"Head output: {report['head_file']}")
