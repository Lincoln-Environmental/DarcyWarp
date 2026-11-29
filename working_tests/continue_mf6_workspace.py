# SPDX-License-Identifier: AGPL-3.0-or-later
"""Continue an MF6 workspace from DarcyWarp's latest committed physical state."""

from argparse import ArgumentParser
from pathlib import Path

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--existing-heads", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--krylov-budget", type=int)
    arguments = parser.parse_args()
    output = arguments.output
    resume = (output / "darcywarp_checkpoint.npz").is_file()
    options = {} if arguments.krylov_budget is None else {"max_cycles": arguments.krylov_budget}
    run_mf6_model(model_directory=arguments.workspace, output_directory=output, device=arguments.device,
                  reference_head_file=arguments.reference, solver_options=options, resume=resume,
                  existing_heads=None if resume else arguments.existing_heads)
