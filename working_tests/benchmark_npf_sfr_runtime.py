# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time the same convertible 3D aquifer with and without a long SFR channel.

Run with DARCY_FLOAT=float64 python -m working_tests.benchmark_npf_sfr_runtime.
Each case starts from fresh model state. Only the transient case uses channel storage.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def stream_package(*, nx, count, storage):
    """Route a rectangular channel back and forth between the two fixed-head sides."""
    slope = min(.0001, 1. / (20 * count))
    reaches = []
    for i in range(count):
        row, col = divmod(i, nx - 2)
        if row % 2:
            col = nx - 3 - col
        reaches.append(Reach(length=20., width=3., bed_top=9.8 - 20. * slope * i,
                             bed_thickness=.5, bed_k=.0005, slope=slope, manning_n=.03,
                             cell=(0, row, col + 1)))
    network = SFRNetwork(reaches=reaches, connections=[(i, i + 1, 1.) for i in range(count - 1)])
    inflow = np.zeros(count)
    inflow[0] = 2000.
    depth = (inflow[0] * .03 / (3. * 86400. * np.sqrt(slope))) ** .6
    return SFRPackage(network=network, inflow=inflow, lateral=np.zeros(count), unit_conversion=86400.,
                      depth_tolerance=1.e-9, max_iterations=150, storage_weight=1. if storage else None,
                      initial_stage=network.geometry[:, 2] + depth if storage else None)


def run_case(*, device, count, transient, ny=120, nx=216, layout=None):
    """Return timings and accepted arrays so two revisions can be checked directly."""
    profile = Path(__file__).with_name('npf_ghb_five_level_controls.json')
    controls = json.loads(profile.read_text(encoding='utf-8'))
    options = dict(controls['solve'], unconfined=True, npf_device_native=transient,
                   npf_newton_controls=NPF662NewtonControls(**controls['newton']),
                   npf_kcycle_controls=NPF662KCycleControls(**controls['multigrid']))
    if layout == "tuned":
        options.update(acceptance_mode="independent")
    elif layout is not None:
        # Match every physical, nonlinear and acceptance setting. Only the
        # hierarchy changes. No layout argument retains the tuned mixed profile.
        options.update(npf_layout=layout, acceptance_mode="independent",
                       npf_kcycle_controls=NPF662KCycleControls(levels=5))
    z, y, x = np.indices((4, ny, nx))
    top = 12. - x[0] / nx
    interfaces = top[None, :, :] - np.arange(0., 25., 6.)[:, None, None]
    previous = 10. - x / (nx - 1)
    fixed = (x == 0) | (x == nx - 1)
    k = 5. + 1.5 * np.sin(x / 10.) * np.cos(y / 5.) + .5 * z
    packages = ()
    forcing = None
    if count:
        stream = stream_package(nx=nx, count=count, storage=transient)
        packages = (stream,)
        if transient:
            forcing = [(replace(stream, inflow=stream.inflow * factor),) for factor in (1., 1.02, .98)]

    build = perf_counter()
    with WarpDarcySolver3D(nx=nx, ny=ny, nz=4, dx=20., dy=20., device=device,
                           formulation='mf6_6_6_2_npf', implementation='fast', solver='kcycle') as model:
        model.build_from_layers(z_interfaces=interfaces, kx_field=k, ky_field=k, kz_field=k * .1,
            active=np.ones_like(fixed), bc_mask=fixed, bc_values=previous, initial_head=np.where(fixed, previous, top),
            R_field=np.where(fixed[0], 0., .0001), sfr_packages=packages)
        wp.synchronize_device(device)
        construction = perf_counter()-build
        start = perf_counter()
        if transient:
            heads, info = model.solve_transient_npf(dt=[1., 2., 1.], head_prev=previous, ss=1.e-4, sy=.15,
                sfr_forcing=forcing, recharge_rates=[.00012, .0002, .00015], **options)
        else:
            heads, info = model.solve(**options)
        wp.synchronize_device(device)
        elapsed = perf_counter() - start
        steps = info.get('periods', [info])
        if not info['converged']:
            raise RuntimeError(steps[-1]['stop_reason'])
        summary = dict(device=device, cells=x.size, reaches=count, steps=len(steps),
                       solve_seconds=sum(step['seconds'] for step in steps), public_seconds=elapsed,
                       krylov_iterations=sum(step['krylov_iterations'] for step in steps),
                       multigrid_bytes=steps[-1]['multigrid']['allocated_device_bytes'])
        if layout is not None:
            expected = "dense" if layout == "tuned" else layout
            assert all(step["npf_layout"] == expected for step in steps)
            summary.update(layout=layout, construction_s=construction,
                           setup_s=sum(step["setup_seconds"] for step in steps),
                           audit_s=sum(step["independent_acceptance_seconds"] for step in steps),
                           hierarchy_reused=[step["multigrid"]["hierarchy_reused"] for step in steps],
                           outer=sum(step["outer_iterations"] for step in steps),
                           imbalance=max(step["physical_acceptance"]["relative_cell_imbalance"] for step in steps),
                           sparse=sum(step["sparse_recovery_attempts"] for step in steps))
        fields = dict(head=heads)
        if count:
            summary['routing'] = steps[-1]['sfr_routing_work']
            for field in ('stage', 'exchange', 'outlet', 'outflow', 'storage', 'upstream',
                          'kinematic_residual', 'groundwater_rhs'):
                fields[field] = np.stack([getattr(step['sfr_results'][0], field) for step in steps])
        return summary, fields


def compare_layouts(device, baseline="tuned"):
    """Check every groundwater and routed output at the profile tolerances."""
    results = []
    for count, transient in ((0, False), (1500, False), (1500, True)):
        dense, reference = run_case(device=device, count=count, transient=transient, layout=baseline)
        packed, fields = run_case(device=device, count=count, transient=transient, layout="packed")
        packed["diff"] = {k: float(np.max(np.abs(v-reference[k]))) for k, v in fields.items()}
        assert packed["diff"]["head"] < 1.e-6
        if count:
            assert packed["diff"]["exchange"] < 1.e-6
        if transient:
            assert all(packed["hierarchy_reused"][1:])
        for item in (dense, packed):
            item.pop("routing", None)
            results.append(item)
    return results


if __name__ == '__main__':
    wp.init()
    device = 'cuda:0' if wp.is_cuda_available() else 'cpu'
    run_case(device=device, count=96, transient=True, ny=8, nx=16)
    for count, transient in ((0, False), (1500, False), (1500, True)):
        summary, fields = run_case(device=device, count=count, transient=transient)
        print(json.dumps(summary))
