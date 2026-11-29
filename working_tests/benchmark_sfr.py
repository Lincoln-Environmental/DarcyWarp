# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time coupled DarcyWarp and MF6 runs and compare their saved SFR outputs."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from DARCY_WARP_PACKAGE.mf6_import import load_mf6_workspace, run_mf6_model
from DARCY_WARP_PACKAGE.validation.npf662_mf6 import pinned_native_executable


def errors(*, actual, reference):
    """Calculate maximum and RMS differences in the model's original units.

    :param actual: DarcyWarp result array.
    :param reference: Native result array in matching order.
    :return: Count, maximum absolute difference and RMS difference.
    :raises ValueError: If the arrays are incompatible or nonfinite.
    """
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape or not actual.size:
        raise ValueError('Comparison requires identical, nonempty array shapes')
    difference = actual - reference
    if not np.isfinite(difference).all():
        raise ValueError('Comparison contains nonfinite values')
    return dict(count=int(difference.size), maximum=float(np.max(np.abs(difference))),
                rms=float(np.sqrt(np.mean(difference ** 2))))


def compare_heads(*, calculated, reference):
    """Compare saved, common accepted head records with no full-history allocation.

    :param calculated: DarcyWarp accepted or partial HEAD file.
    :param reference: Native HEAD file.
    :return: Count, max and RMS difference, with the number of common timesteps.
    """
    from flopy.utils import HeadFile

    with HeadFile(calculated, precision='double') as actual, HeadFile(reference, precision='double') as native:
        common = set(actual.get_kstpkper()) & set(native.get_kstpkper())
        count = 0
        squared = 0.0
        maximum = 0.0
        for key in common:
            observed = native.get_data(kstpkper=key)
            groundwater = actual.get_data(kstpkper=key)
            valid = np.isfinite(observed) & (np.abs(observed) < 1.e20)
            if np.any(valid):
                delta = groundwater[valid] - observed[valid]
                maximum = max(maximum, float(np.max(np.abs(delta))))
                squared += float(np.sum(delta ** 2))
                count += delta.size
        return dict(steps=len(common), count=count, maximum=maximum if count else None,
                    rms=float(np.sqrt(squared / count)) if count else None)


def compare_sfr(*, model, steps, topology):
    """Compare the original outputs at the timesteps selected by native OC.

    :param model: FloPy model loaded from the completed native workspace.
    :param steps: Accepted DarcyWarp report steps.
    :param topology: Per-package mapping of the stream budget edge arrays.
    :return: Per-package error summaries for saved stage and SFR budgets.
    """
    from flopy.utils import CellBudgetFile, HeadFile, Mf6Obs

    lookup = {(step['kstp'] - 1, step['kper'] - 1): step for step in steps}
    result = {}
    directory = Path(model.model_ws)
    quantities = {'GWF': ('exchange', 1.), 'EXT-OUTFLOW': ('outlet', -1.),
                  'STORAGE': ('storage', 1.), 'RAINFALL': ('rainfall', 1.),
                  'RUNOFF': ('runoff', 1.), 'EVAPORATION': ('evaporation', -1.)}
    for package in model.packagelist:
        if package.package_type != 'sfr':
            continue
        name = package.package_name
        values = {}
        stage_file = package.stage_filerecord.get_data()
        stage_path = directory / str(stage_file[0][0]) if stage_file is not None else None
        if stage_path is not None and stage_path.is_file() and stage_path.stat().st_size:
            with HeadFile(stage_path, text='STAGE', precision='double') as native:
                actual, reference = [], []
                for key in native.get_kstpkper():
                    if key not in lookup:
                        continue
                    observed = native.get_data(kstpkper=key).ravel()
                    present = np.abs(observed) < 1.e29
                    routed = np.asarray(lookup[key]['sfr_reaches'][name]['stage'])
                    actual.extend(routed[present])
                    reference.extend(observed[present])
                if reference:
                    values['stage'] = errors(actual=actual, reference=reference)
        budget_file = package.budget_filerecord.get_data()
        budget_path = directory / str(budget_file[0][0]) if budget_file is not None else None
        if budget_path is not None and budget_path.is_file() and budget_path.stat().st_size:
            with CellBudgetFile(budget_path, precision='double') as native:
                labels = {label.strip() for label in native.get_unique_record_names(decode=True)}
                for label, (field, sign) in quantities.items():
                    if label not in labels:
                        continue
                    actual, reference = [], []
                    actual_volume, reference_volume = [], []
                    for key in native.get_kstpkper():
                        if key not in lookup:
                            continue
                        records = native.get_data(text=label, kstpkper=key)
                        if records:
                            record = records[0]
                            routed = np.asarray(lookup[key]['sfr_reaches'][name][field])
                            actual.extend(routed[record['node'] - 1])
                            reference.extend(sign * record['q'])
                            if label == 'STORAGE' and 'VOLUME' in record.dtype.names:
                                volume = np.asarray(lookup[key]['sfr_reaches'][name]['storage_volume'])
                                actual_volume.extend(volume[record['node'] - 1])
                                reference_volume.extend(record['VOLUME'])
                    if reference:
                        values[field] = errors(actual=actual, reference=reference)
                    if reference_volume:
                        values['storage_volume'] = errors(actual=actual_volume, reference=reference_volume)
                if 'FLOW-JA-FACE' in labels and name in topology:
                    metadata = topology[name]
                    edges = tuple(zip(metadata['connection_sources'], metadata['connection_targets'], strict=True))
                    actual, reference = [], []
                    for key in native.get_kstpkper():
                        if key not in lookup or not edges:
                            continue
                        records = native.get_data(text='FLOW-JA-FACE', kstpkper=key)
                        if records:
                            rates = {(int(row['node']) - 1, int(row['node2']) - 1): -row['q']
                                     for row in records[0]}
                            actual.extend(lookup[key]['sfr_reaches'][name]['connection_flows'])
                            reference.extend(rates[edge] for edge in edges)
                    if reference:
                        values['connection_flows'] = errors(actual=actual, reference=reference)
        observation_fields = {'stage': ('stage', 1.), 'depth': ('depth', 1.),
                              'downstream-flow': ('outflow', -1.), 'ext-outflow': ('outlet', -1.),
                              'sfr': ('exchange', 1.), 'rainfall': ('rainfall', 1.),
                              'runoff': ('runoff', 1.), 'evaporation': ('evaporation', -1.)}
        for child in package.obs._packages:
            for filename, definitions in child.continuous.get_data().items():
                if not isinstance(filename, str) or not (directory / filename).is_file():
                    continue
                native = Mf6Obs(directory / filename).get_data()
                if len(native) < len(steps) or not np.allclose(native[native.dtype.names[0]][:len(steps)],
                        [step['totim'] for step in steps], atol=1.e-8, rtol=1.e-10):
                    continue
                for row in definitions:
                    kind = str(row['obstype']).lower()
                    identifier = str(row['id'])
                    label = str(row['obsname']).upper()
                    if kind not in observation_fields or not identifier.isdigit() or label not in native.dtype.names:
                        continue
                    field, sign = observation_fields[kind]
                    observed = native[label][:len(steps)]
                    selected = np.abs(observed) < 1.e29
                    simulated = np.array([step['sfr_reaches'][name][field][int(identifier) - 1] for step in steps])
                    if np.any(selected):
                        values[label] = errors(actual=simulated[selected], reference=sign * observed[selected])
        result[name] = values
    return result


def benchmark(*, model_directory, output, executable, devices, native_timeout=None, native_timing_listing=None):
    """Benchmark native MODFLOW once and each requested Warp backend.

    :param model_directory: Disposable copy of the original MF6 workspace.
    :param output: Parent directory for solver outputs and comparison JSON.
    :param executable: Pinned native MF6 executable path.
    :param devices: Warp CPU and CUDA identifiers to benchmark in order.
    :param native_timeout: Optional maximum wall time in seconds for the reference.
    :param native_timing_listing: Listing for the same model from the instrumented MF6 wall timer.
    :return: Benchmark report.
    :raises RuntimeError: If a native run fails.
    """
    binary, version, checksum, build = pinned_native_executable(executable=executable)
    output.mkdir(parents=True, exist_ok=True)
    native = subprocess.run([str(binary)], cwd=model_directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False, timeout=native_timeout)
    (output / 'native.log').write_text(native.stdout)
    if native.returncode or 'Normal termination of simulation' not in native.stdout:
        raise RuntimeError(f'MODFLOW failed. See {output / "native.log"}')
    simulation = load_mf6_workspace(directory=model_directory)
    model = simulation.get_model()
    heads = model.output.head()
    reference = Path(heads.filename) if heads is not None else None
    result = dict(native=dict(version=version, sha256=checksum, build=build), runs={})
    if native_timing_listing is not None:
        from working_tests.benchmark_transient_mf6 import native_step_clocks

        clocks = native_step_clocks(listing=native_timing_listing)
        if not clocks:
            raise ValueError('No native MF6 timestep wall-clock measurements found')
        result['native'].update(solve_seconds=sum(row['iteration_seconds'] for row in clocks),
                                solve_preparation_seconds=sum(row['preparation_seconds'] for row in clocks),
                                solve_timesteps=clocks)
    for device in devices:
        run_output = output / device.replace(':', '_')
        failure = None
        try:
            report = run_mf6_model(model_directory=model_directory, output_directory=run_output,
                                   device=device, reference_head_file=reference, verbose=False)
        except (RuntimeError, ValueError) as error:
            failure = str(error)
            detail = run_output / 'darcywarp_report.json'
            report = json.loads(detail.read_text()) if detail.is_file() else {}
        steps = report.get('steps', [])
        warp_pool_peak_mib = None
        if device.startswith('cuda') and steps:
            import warp as wp
            if wp.is_mempool_enabled(device):
                warp_pool_peak_mib = wp.get_mempool_used_mem_high(device) / 2 ** 20
        head_file = run_output / 'darcywarp.hds'
        if not head_file.is_file():
            head_file = run_output / 'darcywarp.hds.partial'
        head = (compare_heads(calculated=head_file, reference=reference)
                if reference is not None and steps and head_file.is_file() else None)
        result['runs'][device] = dict(solve_seconds=sum(step.get('solve_seconds') or 0. for step in steps),
            independent_acceptance_seconds=sum(step.get('independent_acceptance_seconds') or 0. for step in steps),
            warp_pool_peak_mib=warp_pool_peak_mib,
            outer_iterations=sum(step.get('outer_iterations') or 0 for step in steps),
            krylov_iterations=sum(step.get('krylov_iterations') or 0 for step in steps),
            accepted_steps=len(steps), failure=failure,
            sfr=compare_sfr(model=model, steps=steps, topology=report.get('sfr_topology', {})) if steps else {},
            physical={key: max(abs(item[key]) for step in steps for item in step.get('sfr_physical_acceptance', ()) or ()
                               if key in item)
                      for key in {key for step in steps for item in step.get('sfr_physical_acceptance', ()) or ()
                                  for key in item if key != 'accepted'}},
            head=head, detail=str(run_output / 'darcywarp_report.json'))
    (output / 'sfr_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-directory', type=Path, required=True, help='Disposable original-input workspace')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mf6', type=Path, required=True)
    parser.add_argument('--device', action='append', required=True)
    parser.add_argument('--native-timeout', type=float)
    parser.add_argument('--native-timing-listing', type=Path,
                        help='Separate instrumented MF6 listing for the same unmodified model physics')
    arguments = parser.parse_args()
    benchmark(model_directory=arguments.model_directory.resolve(), output=arguments.output.resolve(),
              executable=arguments.mf6.resolve(), devices=arguments.device,
              native_timeout=arguments.native_timeout, native_timing_listing=arguments.native_timing_listing)
