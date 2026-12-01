# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qualified MF6 solver controls distributed with DarcyWarp."""

from importlib.resources import files
import json


def profile_family(*, convertible, steady, packages):
    """Identify the physical configuration represented in a run report.

    :param convertible: Whether any model cells are convertible.
    :param steady: Whether all stress periods are steady.
    :param packages: Imported boundary package types.
    :return: Name of the production configuration.
    """
    if "sfr" in packages:
        return "coupled_groundwater_streamflow"
    if convertible:
        return "convertible_steady" if steady else "convertible_transient"
    return "confined"


def load_controls(*, name):
    """Load an independent copy of the qualified numerical controls.

    :param name: Packaged JSON resource selected for this grid and its stresses.
    :return: Solve, Newton and multigrid keyword dictionaries.
    """
    available = {
        "npf_ghb_five_level_controls.json",
        "npf_confined_runtime_controls.json",
        "npf_runtime_controls.json",
    }
    if name not in available:
        raise ValueError(f"Unknown DarcyWarp solver profile: {name}")
    return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))
