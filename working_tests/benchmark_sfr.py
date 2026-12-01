# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time coupled DarcyWarp and MF6 runs and compare their saved SFR outputs."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE.mf6_import import UnsupportedMF6Model, import_simulation, load_mf6_workspace, run_mf6_model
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
                rms=float(np.sqrt(np.mean(difference ** 2))),
                reference_peak=float(np.max(np.abs(reference))))


def _head_state(*, head, active, saturation):
    """Classify active outputs using physical saturation and MF6 dry sentinels."""
    finite = np.isfinite(head) & (np.abs(head) < 1.e20)
    marker = active & (head == -1.e30)
    invalid = active & ~(finite | marker)
    dry = marker.copy()
    if saturation is not None:
        dry |= active & finite & (saturation == 0.)
        invalid |= active & (~np.isfinite(saturation) | (saturation < 0.) | (saturation > 1.))
        invalid |= marker & (saturation > 0.)
    wet = active & ~invalid & ~dry
    return finite, wet, dry & ~invalid, invalid, marker


def _saturation(*, head, model, records=None):
    """Use provisional NPF saturation from heads, superseded by saved DATA-SAT."""
    from DARCY_WARP_PACKAGE.validation.npf662_reference import quadratic_saturation_derivative

    bottom = model.interfaces[1:]
    thickness = np.where(model.active, model.interfaces[:-1] - bottom, 1.)
    physical_head = np.where(np.isfinite(head) & (np.abs(head) < 1.e20), head, bottom)
    sat, _ = quadratic_saturation_derivative(head=physical_head, bottom=bottom, thickness=thickness,
                                             cell_type=model.cell_type)
    sat[head == -1.e30] = 0.
    if records:
        values = records[0]
        nodes = values['node'] - 1
        if (np.any(nodes < 0) or np.any(nodes >= head.size)
                or np.unique(nodes).size != nodes.size):
            raise ValueError('Invalid native DATA-SAT nodes')
        sat.flat[nodes] = values['sat']
    return sat


def compare_heads(*, calculated, reference, model=None, native_budget=None,
                  floating_datum=False, floating_components=None):
    """Compare saved, common accepted head records with no full-history allocation.

    :param calculated: DarcyWarp accepted or partial HEAD file.
    :param reference: Native HEAD file.
    :param model: Optional imported DIS and NPF geometry to distinguish physical dryness.
    :param native_budget: Optional MF6 CBC containing saved DATA-SAT records.
    :param floating_datum: The entire valid model has one proven floating component.
    :param floating_components: Integer grid of proven floating labels, with -1 for grounded cells.
    :return: Raw and adjusted errors, datum drift, and matching-record validity.
    :raises ValueError: If the datum selection is ambiguous or the component grid is invalid.
    """
    from flopy.utils import CellBudgetFile, HeadFile

    if floating_datum and floating_components is not None:
        raise ValueError('Specify a whole-model floating datum or component labels')
    adjust = floating_datum or floating_components is not None
    component_field = None if floating_components is None else np.asarray(floating_components)
    if component_field is not None and (component_field.dtype.kind not in 'iu' or np.any(component_field < -1)):
        raise ValueError('Floating component labels must be integers greater than or equal to -1')
    if native_budget is not None and model is None:
        raise ValueError('DIS and NPF geometry are required for native DATA-SAT')
    thickness = None if model is None else model.interfaces[:-1] - model.interfaces[1:]
    budget_reader = nullcontext() if native_budget is None else CellBudgetFile(native_budget, precision='double')
    with (HeadFile(calculated, precision='double') as actual,
          HeadFile(reference, precision='double') as native, budget_reader as budget):
        actual_keys = set(actual.get_kstpkper())
        native_keys = native.get_kstpkper()
        common = [key for key in native_keys if key in actual_keys]
        sat_keys = (set(budget.get_kstpkper()) if budget is not None
                    and 'DATA-SAT' in {name.strip() for name in budget.get_unique_record_names(decode=True)}
                    else set())
        count = 0
        invalid_calculated = 0
        invalid_native = 0
        mismatched_shapes = 0
        mismatched_times = 0
        actual_times = dict(zip(actual.get_kstpkper(), actual.get_times()))
        native_times = dict(zip(native_keys, native.get_times()))
        squared = 0.0
        maximum = 0.0
        gauge_squared = 0.0
        gauge_maximum = 0.0
        offsets = {}
        datum_drift = 0.
        wet_counts = dict(both_wet=0, both_dry=0, native_wet_darcywarp_dry=0, native_dry_darcywarp_wet=0,
                          inactive=0, vertical_pass_through=0, invalid=0,
                          native_dry_sentinel=0, darcywarp_dry_sentinel=0,
                          native_finite_dry=0, darcywarp_finite_dry=0)
        saturation_steps = 0
        thickness_square = thickness_max = 0.
        thickness_count = 0
        wet_square = wet_max = 0.
        for key in common:
            if not np.isclose(actual_times[key], native_times[key], rtol=1e-7, atol=1e-12):
                mismatched_times += 1
                continue
            observed = native.get_data(kstpkper=key)
            groundwater = actual.get_data(kstpkper=key)
            if groundwater.shape != observed.shape or (model is not None and model.shape != observed.shape):
                mismatched_shapes += 1
                continue
            if component_field is not None and component_field.shape != observed.shape:
                raise ValueError('Floating component labels must match the native grid')
            if model is None:
                pass_through = np.zeros(observed.shape, dtype=bool)
                active = (observed != 1.e30) | (groundwater != 1.e30)
                native_sat = actual_sat = None
            else:
                active = model.active
                pass_through = (np.zeros_like(active) if model.pass_through is None else model.pass_through)
                records = budget.get_data(kstpkper=key, text='DATA-SAT') if key in sat_keys else None
                saturation_steps += bool(records)
                native_sat = _saturation(head=observed, model=model, records=records)
                actual_sat = _saturation(head=groundwater, model=model)
            nfinite, nwet, ndry, nbad, nmarker = _head_state(head=observed, active=active, saturation=native_sat)
            afinite, awet, adry, abad, amarker = _head_state(head=groundwater, active=active, saturation=actual_sat)
            nbad |= ~np.isfinite(observed)
            abad |= ~np.isfinite(groundwater)
            invalid_native += int(np.count_nonzero(nbad))
            invalid_calculated += int(np.count_nonzero(abad))
            both_wet = nwet & awet
            for label, mask in dict(both_wet=both_wet, both_dry=ndry & adry,
                    native_wet_darcywarp_dry=nwet & adry, native_dry_darcywarp_wet=ndry & awet,
                    inactive=~active & ~pass_through, vertical_pass_through=pass_through,
                    invalid=nbad | abad, native_dry_sentinel=nmarker, darcywarp_dry_sentinel=amarker,
                    native_finite_dry=ndry & nfinite, darcywarp_finite_dry=adry & afinite).items():
                wet_counts[label] += int(np.count_nonzero(mask))
            if np.any(both_wet):
                difference = groundwater[both_wet] - observed[both_wet]
                wet_square += float(np.sum(difference ** 2))
                wet_max = max(wet_max, float(np.max(np.abs(difference))))
            if thickness is not None:
                saturated = active & ~(nbad | abad)
                if np.any(saturated):
                    difference = (actual_sat[saturated] - native_sat[saturated]) * thickness[saturated]
                    thickness_square += float(np.sum(difference ** 2))
                    thickness_max = max(thickness_max, float(np.max(np.abs(difference))))
                    thickness_count += difference.size
            # Retain the established comparison of all reported finite heads,
            # including Newton heads below the cell bottom.
            valid = active & nfinite & afinite & ~(nbad | abad)
            if np.any(valid):
                delta = groundwater[valid] - observed[valid]
                maximum = max(maximum, float(np.max(np.abs(delta))))
                squared += float(np.sum(delta ** 2))
                count += delta.size
                if adjust:
                    labels = np.zeros(delta.size, dtype=int) if component_field is None else component_field[valid]
                    centred = delta.copy()
                    for label in np.unique(labels[labels >= 0]):
                        selected = labels == label
                        mean = float(np.mean(delta[selected]))
                        datum = offsets.setdefault(int(label), mean)
                        datum_drift = max(datum_drift, abs(mean - datum))
                        centred[selected] -= datum
                    gauge_maximum = max(gauge_maximum, float(np.max(np.abs(centred))))
                    gauge_squared += float(np.sum(centred ** 2))
        comparison = dict(steps=len(common), reference_steps=len(native_keys), count=count,
                          invalid_calculated_cells=invalid_calculated, invalid_native_cells=invalid_native,
                          mismatched_shapes=mismatched_shapes, mismatched_times=mismatched_times,
                          wetting_drying=wet_counts,
                          maximum=maximum if count else None,
                          rms=float(np.sqrt(squared / count)) if count else None)
        if wet_counts['both_wet']:
            comparison['both_wet_heads'] = dict(maximum=wet_max,
                rms=float(np.sqrt(wet_square / wet_counts['both_wet'])), count=wet_counts['both_wet'])
        if thickness_count:
            comparison['saturated_thickness'] = dict(count=thickness_count, maximum=thickness_max,
                rms=float(np.sqrt(thickness_square / thickness_count)), native_data_sat_steps=saturation_steps)
        if adjust and count:
            comparison.update(datum_adjusted_maximum=gauge_maximum,
                              datum_adjusted_rms=float(np.sqrt(gauge_squared / count)),
                              datum_drift_maximum=datum_drift, initial_datum_offsets=offsets)
        return comparison


def compare_sfr(*, model, steps, topology):
    """Compare the original outputs at the timesteps selected by native OC.

    :param model: FloPy model loaded from the completed native workspace.
    :param steps: Accepted DarcyWarp report steps.
    :param topology: Per-package mapping of the stream budget edge arrays.
    :return: Per-package error summaries for saved stage and SFR budgets.
    """
    from flopy.utils import CellBudgetFile, HeadFile, Mf6Obs

    lookup = {(step['kstp'] - 1, step['kper'] - 1): step for step in steps if 'sfr_reaches' in step}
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
                    values['stage'] = dict(errors(actual=actual, reference=reference), quantity='stage')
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
                        values[field] = dict(errors(actual=actual, reference=reference), quantity=field)
                    if reference_volume:
                        values['storage_volume'] = dict(
                            errors(actual=actual_volume, reference=reference_volume), quantity='storage_volume')
                if name in topology and {'EXT-INFLOW', 'EXT-OUTFLOW'} <= labels:
                    metadata = topology[name]
                    edges = tuple(zip(metadata['connection_sources'], metadata['connection_targets'], strict=True))
                    sources = np.asarray(metadata['connection_sources'], dtype=np.intp)
                    targets = np.asarray(metadata['connection_targets'], dtype=np.intp)
                    diverted = tuple((src, dst) for src, dst, priority in metadata['diversion_edges'])
                    fields = ('upstream', 'outflow', 'connection_flows', 'diversion')
                    actual = {field: [] for field in fields}
                    reference = {field: [] for field in fields}
                    for key in native.get_kstpkper():
                        if key not in lookup or (edges and 'FLOW-JA-FACE' not in labels):
                            continue
                        records = native.get_data(text='FLOW-JA-FACE', kstpkper=key) if edges else ()
                        if edges and not records:
                            continue
                        rates = {(int(row['node']) - 1, int(row['node2']) - 1): -row['q']
                                 for row in records[0]} if records else {}
                        connections = np.array([rates[edge] for edge in edges])
                        routed = lookup[key]['sfr_reaches'][name]
                        count = len(routed['upstream'])
                        incoming = native.get_data(text='EXT-INFLOW', kstpkper=key)[0]
                        outlet = native.get_data(text='EXT-OUTFLOW', kstpkper=key)[0]
                        upstream = np.bincount(incoming['node'] - 1, weights=incoming['q'], minlength=count)
                        outflow = np.bincount(outlet['node'] - 1, weights=-outlet['q'], minlength=count)
                        np.add.at(upstream, targets, connections)
                        np.add.at(outflow, sources, connections)
                        reference['upstream'].extend(upstream)
                        reference['outflow'].extend(outflow)
                        reference['connection_flows'].extend(connections)
                        reference['diversion'].extend(rates[pair] for pair in diverted)
                        for field in fields:
                            actual[field].extend(routed[field])
                    for field in fields:
                        if reference[field]:
                            values[field] = dict(errors(actual=actual[field], reference=reference[field]), quantity=field)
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
                        values[label] = dict(errors(actual=simulated[selected], reference=sign * observed[selected]),
                                             quantity=field)
        result[name] = values
    return result


def comparison_gates(*, run, expected_steps, length_units, head_atol, stream_atol, stream_rtol):
    """Check completed execution and each available native quantity against explicit targets.

    :param run: DarcyWarp execution and comparison results.
    :param expected_steps: Number of timesteps in the native TDIS schedule.
    :param length_units: Native DIS length unit or an unspecified unit.
    :param head_atol: Maximum head, stage and depth error in metres when known.
    :param stream_atol: Absolute tolerance in the native stream budget units.
    :param stream_rtol: Relative tolerance against each native quantity's peak magnitude.
    :return: Separate execution, head and stream gates with per-quantity limits.
    """
    metres_per_unit = {'feet': 0.3048, 'ft': 0.3048, 'meters': 1., 'm': 1.,
                       'centimeters': 0.01, 'cm': 0.01}
    scale = metres_per_unit.get(str(length_units).lower())
    head_limit = head_atol / scale if scale is not None else head_atol
    head = run['head']
    head_gate = None
    if head is not None:
        head_error = head.get('datum_adjusted_maximum', head['maximum'])
        metrics = (head['maximum'], head['rms'], head_error, head.get('datum_adjusted_rms', head['rms']),
                   head.get('datum_drift_maximum', 0.))
        valid = bool(head['count'] and not any(head.get(key, 0) for key in
            ('invalid_calculated_cells', 'invalid_native_cells', 'mismatched_shapes', 'mismatched_times'))
            and all(value is not None and np.isfinite(value) for value in metrics))
        wetting = head.get('wetting_drying', {})
        wetting_agrees = not (wetting.get('native_wet_darcywarp_dry', 0)
                              or wetting.get('native_dry_darcywarp_wet', 0))
        head_gate = dict(passed=valid and wetting_agrees and head_error <= head_limit
                         and head['steps'] == head['reference_steps'],
                         limit=head_limit, error=head_error, units=str(length_units or 'model units'),
                         datum_adjusted='datum_adjusted_maximum' in head, valid=valid, wetting_agrees=wetting_agrees)
    stream_gates = {}
    for package, outputs in run['sfr'].items():
        for label, data in outputs.items():
            limit = (head_limit if data['quantity'] in ('stage', 'depth') else
                     stream_atol + stream_rtol * data['reference_peak'])
            valid = np.isfinite([data['maximum'], data['rms'], data['reference_peak'], limit]).all()
            stream_gates[f'{package}/{label}'] = dict(passed=bool(valid and data['maximum'] <= limit),
                                                       limit=limit, error=data['maximum'])
    complete = run['accepted_steps'] == expected_steps and run['failure'] is None
    stream_passed = bool(stream_gates) and all(gate['passed'] for gate in stream_gates.values())
    return dict(complete=complete, expected_steps=expected_steps, head=head_gate, stream=stream_gates,
                stream_parity=complete and stream_passed,
                coupled_parity=complete and stream_passed and bool(head_gate and head_gate['passed']))


def benchmark(*, model_directory, output, executable, devices, native_timeout=None, native_timing_listing=None,
              acceptance_mode='device', acceptance_interval=None, routing_backend='device',
              head_atol=1.e-6, stream_atol=1.e-6, stream_rtol=1.e-6, floating_datum=False):
    """Benchmark native MODFLOW once and each requested Warp backend.

    :param model_directory: Disposable copy of the original MF6 workspace.
    :param output: Parent directory for solver outputs and comparison JSON.
    :param executable: Pinned native MF6 executable path.
    :param devices: Warp CPU and CUDA identifiers to benchmark in order.
    :param native_timeout: Optional maximum wall time in seconds for the reference.
    :param native_timing_listing: Listing for the same model from the instrumented MF6 wall timer.
    :param acceptance_mode: Device, independent, or periodic DarcyWarp verification.
    :param acceptance_interval: Positive timestep interval for periodic verification.
    :param routing_backend: Routing on the groundwater device or sparse Warp CPU routing.
    :param head_atol: Maximum head, stage and depth comparison error in metres, or model units if unspecified.
    :param stream_atol: Absolute native stream budget comparison tolerance in the model's units.
    :param stream_rtol: Relative native stream budget comparison tolerance.
    :param floating_datum: Enable a secondary datum-adjusted head comparison for a verified floating model.
    :return: Benchmark report.
    :raises RuntimeError: If a native run fails.
    """
    binary, version, checksum, build = pinned_native_executable(executable=executable)
    output.mkdir(parents=True, exist_ok=True)
    native_started = perf_counter()
    native = subprocess.run([str(binary)], cwd=model_directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False, timeout=native_timeout)
    native_elapsed = perf_counter() - native_started
    (output / 'native.log').write_text(native.stdout)
    if native.returncode or 'Normal termination of simulation' not in native.stdout:
        raise RuntimeError(f'MODFLOW failed. See {output / "native.log"}')
    simulation = load_mf6_workspace(directory=model_directory)
    model = simulation.get_model()
    try:
        imported_model = import_simulation(simulation)
    except UnsupportedMF6Model:
        imported_model = None
    expected_steps = int(np.sum(simulation.tdis.perioddata.get_data()['nstp']))
    length_units = model.get_package('dis').length_units.get_data() if model.get_package('dis') else None
    heads = model.output.head()
    reference = Path(heads.filename) if heads is not None else None
    oc = model.get_package('oc')
    budget_record = None if oc is None else oc.budget_filerecord.get_data()
    native_budget = None if budget_record is None else Path(model.model_ws) / str(budget_record[0][0])
    if native_budget is not None and (not native_budget.is_file() or not native_budget.stat().st_size):
        native_budget = None
    result = dict(native=dict(version=version, sha256=checksum, build=build,
                              end_to_end_seconds=native_elapsed), runs={})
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
        started = perf_counter()
        try:
            report = run_mf6_model(model_directory=model_directory, output_directory=run_output,
                                   device=device, verbose=False,
                                   acceptance_mode=acceptance_mode, acceptance_interval=acceptance_interval,
                                   sfr_routing_backend=routing_backend)
        except (RuntimeError, ValueError) as error:
            failure = str(error)
            detail = run_output / 'darcywarp_report.json'
            report = json.loads(detail.read_text()) if detail.is_file() else {}
        elapsed = perf_counter() - started
        steps = report.get('steps', [])
        warp_pool_peak_mib = None
        if device.startswith('cuda') and steps:
            import warp as wp
            if wp.is_mempool_enabled(device):
                warp_pool_peak_mib = wp.get_mempool_used_mem_high(device) / 2 ** 20
        head_file = run_output / 'darcywarp.hds'
        if not head_file.is_file():
            head_file = run_output / 'darcywarp.hds.partial'
        head = (compare_heads(calculated=head_file, reference=reference, model=imported_model,
                              native_budget=native_budget, floating_datum=floating_datum)
                if reference is not None and steps and head_file.is_file() else None)
        result['runs'][device] = dict(acceptance_mode=acceptance_mode, routing_backend=routing_backend,
            import_seconds=report.get('import_seconds'), setup_seconds=sum(step.get('numerical_setup_seconds') or 0. for step in steps),
            solve_seconds=sum(step.get('solve_seconds') or 0. for step in steps),
            production_acceptance_seconds=sum(step.get('production_acceptance_seconds') or 0. for step in steps),
            independent_acceptance_seconds=sum(step.get('independent_acceptance_seconds') or 0. for step in steps),
            independent_audits=sum(bool(step.get('independent_audit_performed')) for step in steps),
            public_solver_seconds=sum(step.get('seconds') or 0. for step in steps),
            output_seconds=report.get('head_output_seconds'), end_to_end_seconds=elapsed,
            sfr_routing_transfers={name: sum(step.get('sfr_routing_transfers', {}).get(name, 0) for step in steps)
                for name in ('sparse_device_to_host', 'sparse_host_to_device')},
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
        run = result['runs'][device]
        run['comparison_gates'] = comparison_gates(run=run, expected_steps=expected_steps,
            length_units=length_units, head_atol=head_atol, stream_atol=stream_atol, stream_rtol=stream_rtol)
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
    parser.add_argument('--acceptance-mode', choices=('device', 'independent', 'periodic'), default='device')
    parser.add_argument('--acceptance-interval', type=int)
    parser.add_argument('--routing-backend', choices=('device', 'cpu'), default='device')
    parser.add_argument('--head-atol', type=float, default=1.e-6, help='Head, stage and depth tolerance in metres')
    parser.add_argument('--stream-atol', type=float, default=1.e-6, help='Stream budget absolute tolerance in model units')
    parser.add_argument('--stream-rtol', type=float, default=1.e-6, help='Tolerance relative to the native variable peak')
    arguments = parser.parse_args()
    benchmark(model_directory=arguments.model_directory.resolve(), output=arguments.output.resolve(),
              executable=arguments.mf6.resolve(), devices=arguments.device,
              native_timeout=arguments.native_timeout, native_timing_listing=arguments.native_timing_listing,
              acceptance_mode=arguments.acceptance_mode, acceptance_interval=arguments.acceptance_interval,
              routing_backend=arguments.routing_backend, head_atol=arguments.head_atol,
              stream_atol=arguments.stream_atol, stream_rtol=arguments.stream_rtol)
