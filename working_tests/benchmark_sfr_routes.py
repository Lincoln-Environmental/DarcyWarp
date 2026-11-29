# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time repeated routing of an imported MF6 SFR network with resident buffers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.mf6_import import _schedules, _stress_period, import_simulation, load_mf6_workspace
from DARCY_WARP_PACKAGE.physics.sfr_kernels import SFRRouter


def route_profile(*, model_directory, devices, repetitions):
    """Time original first-period routing at fixed groundwater heads.

    :param model_directory: Original MF6 input workspace.
    :param devices: Warp backends to measure.
    :param repetitions: Number of routing evaluations in each timed batch.
    :return: Import, setup and repeated routing times by device and graph flag.
    :raises ValueError: If the model does not contain converged SFR routes.
    """
    if repetitions < 1:
        raise ValueError('At least one repeat is required')
    began = perf_counter()
    model = import_simulation(simulation=load_mf6_workspace(directory=model_directory))
    import_seconds = perf_counter() - began
    began = perf_counter()
    schedules = _schedules(model)
    forcing = _stress_period(model=model, schedules=schedules, kper=0,
                             time_window=(0., float(model.periods[0][1][0])))
    preprocess_seconds = perf_counter() - began
    packages = forcing['sfr_packages']
    if not packages:
        raise ValueError('The model has no SFR packages')
    output = dict(import_seconds=import_seconds, schedule_and_topology_seconds=preprocess_seconds,
                  repetitions=repetitions, runs=[])
    for device in devices:
        backend = wp.get_device(ident=device)
        for graph in ((False, True) if backend.is_cuda else (False,)):
            started = perf_counter()
            routers = []
            for package in packages:
                network = package.network
                points, offsets = package.packed_sections()
                router = SFRRouter(geometry=package.hydraulic_geometry(), levels=network.levels,
                    predecessors=network.predecessors, inflow=package.inflow, surface_forcing=package.surface_forcing(),
                    mapping=network.groundwater_mapping(active=model.active, fixed=forcing['bc_mask']),
                    unit_conversion=package.unit_conversion, depth_tolerance=package.depth_tolerance,
                    max_iterations=package.max_iterations, use_graph=graph, device=backend,
                    diversion_values=package.diversion_values, diversion_offsets=network.diversion_offsets,
                    diversion_priorities=network.diversion_priorities, section_points=points, section_offsets=offsets,
                    reach_status=package.reach_status, constant_stage=package.constant_stage,
                    edge_weights=package.connection_weights(), diversion_targets=np.asarray(
                        [target for source, target, priority in network.diversions], dtype=np.int32))
                routers.append(router)
            head = wp.array(data=model.initial.ravel(), dtype=wp.float64, device=backend)
            wp.synchronize_device(device=backend)
            setup_seconds = perf_counter() - started
            started = perf_counter()
            for router in routers:
                router.evaluate(head=head)
            wp.synchronize_device(device=backend)
            first_seconds = perf_counter() - started
            started = perf_counter()
            for iteration in range(repetitions):
                for router in routers:
                    router.evaluate(head=head)
            wp.synchronize_device(device=backend)
            elapsed = perf_counter() - started
            if any(np.any(router.errors.numpy()) for router in routers):
                raise ValueError(f'Unconverged SFR route for {device}')
            output['runs'].append(dict(device=device, cuda_graph=graph, setup_seconds=setup_seconds,
                first_route_seconds=first_seconds, route_seconds_per_call=elapsed / repetitions,
                group_count=sum(len(router.groups) for router in routers),
                reaches=sum(router.count for router in routers),
                outlet_reach_discharge=float(sum(router.outflow.numpy()[-1] for router in routers))))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', action='append', required=True)
    parser.add_argument('--repetitions', type=int, required=True)
    arguments = parser.parse_args()
    results = route_profile(model_directory=arguments.model_directory, devices=arguments.device,
                            repetitions=arguments.repetitions)
    arguments.output.write_text(json.dumps(results, indent=2) + '\n')
