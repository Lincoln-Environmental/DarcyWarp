# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compile a structured MF6 workspace and execute its portable DarcyWarp setup."""

from argparse import ArgumentParser
from pathlib import Path

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup


def execute_prepared(*, setup, output, device, cycle):
    """Run every original timestep and write the MF6-compatible head history.

    :param setup: Compiled DarcyWarp model file.
    :param output: Directory for this run.
    :param device: Warp device, for example cpu or cuda:0.
    :param cycle: Explicit multigrid cycle.
    :return: Accepted timestep count.
    """
    report = run_mf6_model(
        model_directory=setup,
        output_directory=output,
        device=device,
        solver_options={"npf_cycle_kind": cycle},
    )
    return report["accepted_steps"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compile-from", type=Path, metavar="MF6_WORKSPACE")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cycle", choices=("k", "v"), default="k")
    args = parser.parse_args()
    if args.compile_from is not None:
        prepare_mf6_setup(model_directory=args.compile_from, setup_file=args.setup)
    accepted = execute_prepared(setup=args.setup, output=args.output, device=args.device, cycle=args.cycle)
    print(f"Accepted {accepted} timesteps. Heads are in {args.output / 'darcywarp.hds'}.")
