# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inspect large head differences using the physical equations of an MF6 input."""

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import json

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from DARCY_WARP_PACKAGE.mf6_import import _schedules, _serialisable_controls, _stress_period
from DARCY_WARP_PACKAGE.mf6_import import import_simulation, load_mf6_workspace
from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def _head(*, reader, key, model):
    """Get the endpoint state and replace inactive values with solver values."""
    return np.where(model.active, reader.get_data(kstpkper=key), 0.)


def _timesteps(*, model):
    """Get the preceding record and forcing interval for each imported step."""
    timeline = {}
    elapsed, previous = 0., None
    for kper, (transient, lengths) in enumerate(model.periods):
        for kstp, dt in enumerate(lengths):
            key = (kstp, kper)
            timeline[key] = dict(transient=transient, dt=float(dt), previous=previous,
                                 window=(elapsed, elapsed + float(dt)))
            previous = key
            elapsed += float(dt)
    return timeline


def _cell_details(*, cells, head, reference):
    """Get head, residual, exchange and hydraulic connections for selected cells."""
    case = reference.case
    checks, fields = reference.evaluate(head=head, verify_sfr_grounding=False)
    edges = fields["conductance"] > 0.
    graph = sparse.coo_matrix((np.ones(int(edges.sum())), (reference.left[edges], reference.right[edges])),
                              shape=(head.size, head.size)).tocsr()
    _, labels = connected_components(csgraph=graph, directed=False)
    boundary_tangent = fields["boundary_tangent"]
    if fields["sfr_terms"] is not None:
        boundary_tangent = boundary_tangent - fields["sfr_terms"][1]
    anchors = (case.fixed != 0) | (boundary_tangent > 0.)
    storage = fields.get("storage_tangent")
    if storage is not None:
        anchors |= storage > 0.
    anchored_labels = set(labels[anchors.ravel()])
    reaches = {}
    for package in case.sfr_packages:
        mapping = package.network.groundwater_mapping(active=case.active, fixed=case.fixed)
        selected = np.flatnonzero(np.isin(mapping, cells))
        if selected.size:
            route = package.evaluate(head=head, active=case.active, fixed=case.fixed, device="cpu")
            for index in selected:
                reaches.setdefault(mapping[index], []).append(dict(
                    reach=int(index) + 1, stage=route.stage[index], exchange=route.exchange[index]))
    result = []
    for cell in cells:
        index = np.unravel_index(cell, head.shape)
        diagonal = fields["principal_diagonal"][index]
        residual = fields["residual"][index]
        selected = reference.incidence.getrow(cell).indices
        other = np.where(reference.left[selected] == cell, reference.right[selected], reference.left[selected])
        neighbors = []
        for edge, neighbor in zip(selected, other, strict=True):
            loc = np.unravel_index(neighbor, head.shape)
            sign = 1. if reference.left[edge] == cell else -1.
            neighbors.append(dict(cell=[int(i) + 1 for i in loc], head=head[loc],
                conductance=fields["conductance"][edge], outward_flow=sign * fields["flux"][edge],
                vertical_pass_through=abs(loc[0] - index[0]) > 1))
        item = dict(head=head[index], physical_residual=residual, hydraulic_diagonal=diagonal,
            equivalent_head_residual=residual / diagonal if diagonal > 0. else None,
            saturation=fields["saturation"][index], bottom=case.bottoms[index],
            thickness=case.thicknesses[index], source=case.source[index],
            storage=fields["storage_rate"][index] if storage is not None else 0.,
            storage_tangent=storage[index] if storage is not None else 0.,
            boundary_outflow=fields["boundary_exchange"][index],
            boundary_tangent=fields["boundary_tangent"][index],
            boundary_outflows={name: fields[name][index] for name in (
                "drn_outflow", "riv_outflow", "ghb_outflow", "evt_outflow",
                "reducing_wel_outflow") if fields[name] is not None},
            hydraulic_component_has_non_sfr_anchor=bool(labels[cell] in anchored_labels),
            stream_reaches=reaches.get(cell, []), neighbors=neighbors)
        if fields["sfr_terms"] is not None:
            item["sfr_outflow"] = fields["sfr_terms"][0][index]
        result.append(item)
    return checks, result


def diagnose(*, workspace, darcywarp_heads, native_heads, output, top_cells):
    """Rank saved discrepancies and evaluate the worst cells at both endpoints.

    :param workspace: Unchanged physical input workspace.
    :param darcywarp_heads: Accepted DarcyWarp head prefix.
    :param native_heads: Existing native MF6 output.
    :param output: JSON report destination.
    :param top_cells: Number of time and cell records to diagnose.
    :return: None.
    """
    from flopy.utils import HeadFile

    model = import_simulation(load_mf6_workspace(directory=workspace))
    timeline = _timesteps(model=model)
    schedules = _schedules(model)
    maxima = []
    count = 0
    squared = 0.
    inspected = []
    per_step = []
    nz, ny, nx = model.shape
    with (HeadFile(darcywarp_heads, precision="double") as actual,
          HeadFile(native_heads, precision="double") as native,
          WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=model.dx, dy=model.dy, device="cpu",
                            implementation="fast", formulation="mf6_6_6_2_npf") as solver):
        common = set(actual.get_kstpkper()) & set(native.get_kstpkper())
        for key in timeline:
            if key not in common:
                continue
            expected = _head(reader=native, key=key, model=model)
            computed = _head(reader=actual, key=key, model=model)
            valid = model.active & np.isfinite(expected) & np.isfinite(computed)
            valid &= (np.abs(expected) < 1e20) & (np.abs(computed) < 1e20)
            cells = np.flatnonzero(valid)
            delta = (computed - expected).ravel()[cells]
            if not cells.size:
                continue
            count += delta.size
            squared += float(delta @ delta)
            largest = np.argsort(np.abs(delta))[-top_cells:]
            maxima.extend((abs(delta[i]), key, int(cells[i])) for i in largest)
            per_step.append(dict(period=key[1] + 1, timestep=key[0] + 1, count=delta.size,
                                 maximum=np.max(np.abs(delta)), rms=np.sqrt(np.mean(delta ** 2))))
        selected_steps = {}
        for difference, key, cell in sorted(maxima, reverse=True)[:top_cells]:
            selected_steps.setdefault(key, []).append((cell, difference))
        for key, ranked in selected_steps.items():
            step = timeline[key]
            forcing = _stress_period(model=model, schedules=schedules, kper=key[1],
                                     time_window=step["window"])
            solver.build_from_layers(z_interfaces=model.interfaces, kx_field=model.kx, ky_field=model.ky,
                                     kz_field=model.kz, initial_head=model.initial, active=model.active,
                                     pass_through=model.pass_through, **forcing)
            case = case_from_model(model=solver, top=0., cell_type=model.cell_type)
            cells = [cell for cell, _ in ranked]
            details = {}
            for label, reader in (("native", native), ("darcywarp", actual)):
                head = _head(reader=reader, key=key, model=model)
                previous = model.initial
                if step["transient"] and step["previous"] is not None:
                    previous = _head(reader=reader, key=step["previous"], model=model)
                reference = (NPF662TransientReference(case=case, previous=previous, dt=step["dt"],
                                                       ss=model.ss, sy=model.sy) if step["transient"]
                             else NPF662Reference(case=case))
                checks, details[label] = _cell_details(cells=cells, head=head, reference=reference)
                print(f"Period {key[1] + 1} {label} equivalent-head RMS {checks['head_residual_rms']:.8g}",
                      flush=True)
            for (cell, difference), observed, computed in zip(ranked, details["native"], details["darcywarp"],
                                                              strict=True):
                index = np.unravel_index(cell, model.shape)
                barriers = []
                for first, last, value in forcing.get("hfb_entries") or ():
                    if index == first or index == last:
                        barriers.append(dict(first=first, last=last, hydraulic_characteristic=value))
                inspected.append(dict(period=key[1] + 1, timestep=key[0] + 1,
                    cell=[int(i) + 1 for i in index], absolute_head_difference=difference,
                    conductivity=[model.kx[index], model.ky[index], model.kz[index]], hfb=barriers,
                    native=observed, darcywarp=computed))
    report = dict(count=count, steps=per_step, maximum=max((item[0] for item in maxima), default=None),
                  rms=np.sqrt(squared / count) if count else None, length_units=model.length_units,
                  time_units=model.time_units, cells=inspected)
    output.write_text(json.dumps(_serialisable_controls(report), indent=2, allow_nan=False) + "\n")


def compare_saved_face_flows(*, workspace, darcywarp_heads, native_budget, native_grid, native_heads=None):
    """Compare reconstructed DarcyWarp faces with available native FLOW-JA-FACE records.

    :param workspace: Original workspace for NPF conductance and inherited HFB.
    :param darcywarp_heads: Accepted DarcyWarp binary HEAD records.
    :param native_budget: Native groundwater cell-budget file.
    :param native_grid: Native structured DIS binary grid.
    :param native_heads: Optional native heads for reconstructing faces if CBC omitted FLOW-JA-FACE.
    :return: Volumetric flow error metrics for all faces and faces adjacent to a dry cell.
    """
    from flopy.mf6.utils.binarygrid_util import MfGrdFile
    from flopy.utils import CellBudgetFile, HeadFile

    model = import_simulation(load_mf6_workspace(directory=workspace))
    timeline = _timesteps(model=model)
    schedules = _schedules(model)
    grid = MfGrdFile(native_grid)
    ia, ja = grid.ia, grid.ja
    count = model.active.size
    if len(ia) != count + 1 or not np.array_equal(np.diff(ia) > 0, model.active.ravel()):
        raise ValueError("Native FLOW-JA-FACE topology does not match imported active cells")
    row = np.repeat(np.arange(count, dtype=np.int64), np.diff(ia))
    keys = row * count + ja
    order = np.argsort(keys)
    keys = keys[order]
    accumulators = dict(all_faces=dict(count=0, square=0., maximum=0.),
                        adjacent_to_dry=dict(count=0, square=0., maximum=0.))
    records = 0
    reference_source = "FLOW-JA-FACE"
    nz, ny, nx = model.shape
    fallback = (nullcontext() if native_heads is None else HeadFile(native_heads, precision="double"))
    with (HeadFile(darcywarp_heads, precision="double") as actual,
          CellBudgetFile(native_budget, precision="double") as budget,
          fallback as native_head_reader,
          WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=model.dx, dy=model.dy, device="cpu",
                            implementation="fast", formulation="mf6_6_6_2_npf") as solver):
        saved_faces = "FLOW-JA-FACE" in {name.strip() for name in budget.get_unique_record_names(decode=True)}
        if saved_faces:
            common = set(actual.get_kstpkper()) & set(budget.get_kstpkper())
        elif native_head_reader is not None:
            common = set(actual.get_kstpkper()) & set(native_head_reader.get_kstpkper())
            reference_source = "native HEAD evaluated with the imported DarcyWarp face law"
        else:
            common = set()
        current_period = None
        for key, step in timeline.items():
            if key not in common:
                continue
            if saved_faces:
                saved = budget.get_data(kstpkper=key, text="FLOW-JA-FACE")
                if not saved:
                    continue
            if current_period != key[1]:
                forcing = _stress_period(model=model, schedules=schedules, kper=key[1],
                                         time_window=step["window"])
                solver.build_from_layers(z_interfaces=model.interfaces, kx_field=model.kx, ky_field=model.ky,
                    kz_field=model.kz, initial_head=model.initial, active=model.active,
                    pass_through=model.pass_through, **forcing)
                case = case_from_model(model=solver, top=0., cell_type=model.cell_type)
                reference = NPF662Reference(case=case)
                left, right = reference.left, reference.right
                wanted = left.astype(np.int64) * count + right
                indices = np.searchsorted(keys, wanted)
                if np.any(indices >= keys.size) or not np.array_equal(keys[indices], wanted):
                    raise ValueError("A DarcyWarp face has no corresponding native connection")
                positions = order[indices]
                current_period = key[1]
            head = _head(reader=actual, key=key, model=model)
            conductance, _, _, saturation = reference.face_terms(head=head)
            computed = conductance * (head.flat[left] - head.flat[right])
            if saved_faces:
                native = -saved[0].ravel()[positions]
            else:
                head = _head(reader=native_head_reader, key=key, model=model)
                conductance, _, _, _ = reference.face_terms(head=head)
                native = conductance * (head.flat[left] - head.flat[right])
            delta = computed - native
            dry = (saturation.flat[left] == 0.) | (saturation.flat[right] == 0.)
            for name, errors in (("all_faces", delta), ("adjacent_to_dry", delta[dry])):
                stats = accumulators[name]
                stats["count"] += errors.size
                stats["square"] += float(errors @ errors)
                stats["maximum"] = max(stats["maximum"], float(np.max(np.abs(errors), initial=0.)))
            records += 1
    for stats in accumulators.values():
        square = stats.pop("square")
        stats["rms"] = float(np.sqrt(square / stats["count"])) if stats["count"] else None
        if not stats["count"]:
            stats["maximum"] = None
    return dict(saved_timesteps=records, native_flow_source=reference_source, **accumulators)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("darcywarp_heads", type=Path)
    parser.add_argument("native_heads", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top-cells", type=int, default=8)
    arguments = parser.parse_args()
    diagnose(workspace=arguments.workspace, darcywarp_heads=arguments.darcywarp_heads,
             native_heads=arguments.native_heads, output=arguments.output, top_cells=arguments.top_cells)
