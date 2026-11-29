# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inventory or run original MODFLOW 6 SFR autotest model inputs."""

import argparse
from fnmatch import fnmatchcase
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from working_tests.benchmark_sfr import benchmark


def inventory(*, source):
    """Find official autotests that build or are dedicated to SFR.

    :param source: Pinned MODFLOW 6 repository autotest directory.
    :return: Sorted upstream test module paths.
    """
    return [path for path in sorted(source.glob('test_*.py'))
            if 'sfr' in path.stem or 'modflowgwfsfr' in path.read_text().lower()]


def verify(*, source, output, executable, devices, selectors, native_timeout):
    """Build and compare selected official primary models using their own builders.

    :param source: Pinned MODFLOW 6 repository autotest directory.
    :param output: New or empty directory for native and DarcyWarp results.
    :param executable: MF6 executable for the upstream inputs.
    :param devices: Warp devices to execute.
    :param selectors: Shell patterns matching upstream Python test module names.
    :param native_timeout: Optional time limit per native simulation in seconds.
    :return: Path to the incremental JSON Lines run report.
    :raises FileExistsError: If a previous run already owns the requested report.
    """
    sys.path.insert(0, str(source))
    output.mkdir(parents=True, exist_ok=True)
    report = output / 'cases.jsonl'
    modules = [path.stem for path in inventory(source=source)
               if any(fnmatchcase(path.stem, pattern) for pattern in selectors)]
    with report.open('x') as records:
        for name in modules:
            try:
                module = import_module(name)
                cases = module.cases
                build = module.build_models
            except (ImportError, AttributeError, pytest.skip.Exception) as error:
                print(json.dumps(dict(module=name, phase='discovery', issue=str(error))), file=records, flush=True)
                continue
            for index, case in enumerate(cases):
                root = output / name / case
                workspace = root / 'native'
                workspace.mkdir(parents=True, exist_ok=False)
                row = dict(module=name, case=case)
                try:
                    test = SimpleNamespace(workspace=workspace, name=case, targets={'mf6': executable})
                    built = build(index, test)
                    simulation = built[0] if isinstance(built, tuple) else built
                    row['models'] = {model_name: dict(type=model.model_type,
                        packages=sorted({package.package_type for package in model.packagelist}))
                        for model_name in simulation.model_names
                        for model in (simulation.get_model(model_name),)}
                    simulation.write_simulation(silent=True)
                except Exception as error:
                    row.update(phase='build', issue=str(error))
                else:
                    try:
                        result = benchmark(model_directory=workspace, output=root / 'results',
                                           executable=executable, devices=devices, native_timeout=native_timeout,
                                           # This stock case has closed groundwater boundaries and zero SFR bed K.
                                           floating_datum=name == 'test_gwf_sfr_wetstrmbedarea' and case == 'sfr-wetperim')
                        row.update(phase='compare', native=result['native'], runs=result['runs'])
                    except Exception as error:
                        row.update(phase='compare', issue=str(error))
                print(json.dumps(row), file=records, flush=True)
                print(f'{name} {case} {row["phase"]}', flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--autotest', type=Path, required=True)
    parser.add_argument('--inventory', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mf6', type=Path)
    parser.add_argument('--device', action='append', default=[])
    parser.add_argument('--module', action='append', default=[])
    parser.add_argument('--native-timeout', type=float)
    arguments = parser.parse_args()
    if arguments.inventory:
        for path in inventory(source=arguments.autotest.resolve()):
            print(path.stem)
    else:
        if arguments.output is None or arguments.mf6 is None or not arguments.device:
            parser.error('Running cases requires --output, --mf6 and at least one --device')
        verify(source=arguments.autotest.resolve(), output=arguments.output.resolve(),
               executable=arguments.mf6.resolve(), devices=arguments.device,
               selectors=arguments.module or ['test_*'], native_timeout=arguments.native_timeout)
