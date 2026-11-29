# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write a structured multilayer MODFLOW 6 SFR benchmark using explicit grid sizes."""

import argparse
from pathlib import Path

import numpy as np


def channel_connections(*, count, branching, branch_depth=0):
    """Build native reciprocal connections and receiving-reach fractions.

    :param count: Number of stream reaches.
    :param branching: Use repeated splits and confluences along the network.
    :param branch_depth: Number of simultaneous binary split levels before confluence.
    :return: FloPy connection records and receiving fractions in reach order.
    """
    incoming = [[] for index in range(count)]
    outgoing = [[] for index in range(count)]
    fractions = np.ones(count)
    source = 0
    if branch_depth:
        level = [source]
        available = 1
        for depth in range(branch_depth):
            children = list(range(available, available + 2 * len(level)))
            for index, parent in enumerate(level):
                outgoing[parent] = children[2 * index:2 * index + 2]
            fractions[children] = .5
            available += len(children)
            level = children
        for depth in range(branch_depth):
            downstream = list(range(available, available + len(level) // 2))
            for index, parent in enumerate(level):
                outgoing[parent] = [downstream[index // 2]]
            available += len(downstream)
            level = downstream
        source = level[0]
    while source < count - 1:
        if branching and source + 3 < count:
            first, second, target = source + 1, source + 2, source + 3
            outgoing[source] = [first, second]
            outgoing[first] = [target]
            outgoing[second] = [target]
            fractions[first:second + 1] = 0.5
            source = target
        else:
            outgoing[source] = [source + 1]
            source += 1
    for source, targets in enumerate(outgoing):
        for target in targets:
            incoming[target].append(source)
    records = [(index, *parents, *[-child for child in downstream])
               for index, (parents, downstream) in enumerate(zip(incoming, outgoing, strict=True))]
    return records, fractions


def build_model(*, output, rows, columns, count, branching, transient_steps, branch_depth=0):
    """Write an unmodified reference model for both DarcyWarp and MODFLOW.

    :param output: A new workspace for the generated MF6 inputs.
    :param rows: Number of groundwater rows in each of the two layers.
    :param columns: Number of groundwater columns.
    :param count: Number of SFR reaches connected to distinct free cells.
    :param branching: Use a branching network in place of a single chain.
    :param transient_steps: Number of equally spaced steps after steady initialization.
    :param branch_depth: Number of simultaneous binary split levels before confluence.
    :return: None.
    :raises ValueError: If the requested network does not fit on the grid.
    :raises FileExistsError: If the workspace already exists.
    """
    import flopy

    if (rows < 2 or columns < 3 or not 1 <= count <= rows * (columns - 2) or transient_steps < 0
            or branch_depth < 0 or 3 * (2 ** branch_depth) - 2 > count):
        raise ValueError('Size must provide at least two rows and a free cell for each reach')
    output.mkdir(parents=True, exist_ok=False)
    name = 'sfr_scale'
    cell_size = 20.
    initial = np.broadcast_to(np.linspace(10., 9., columns), (2, rows, columns))
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=output)
    periods = [(1., 1, 1.)]
    if transient_steps:
        periods.append((float(transient_steps), transient_steps, 1.))
    flopy.mf6.ModflowTdis(simulation=sim, time_units='days', nper=len(periods), perioddata=periods)
    flopy.mf6.ModflowIms(simulation=sim, outer_dvclose=1.e-10, inner_dvclose=1.e-11,
                         rcloserecord=[1.e-9, 'STRICT'], outer_maximum=100, inner_maximum=200)
    gwf = flopy.mf6.ModflowGwf(simulation=sim, modelname=name)
    flopy.mf6.ModflowGwfdis(model=gwf, length_units='meters', nlay=2, nrow=rows, ncol=columns,
                           delr=cell_size, delc=cell_size, top=20., botm=[5., 0.])
    flopy.mf6.ModflowGwfic(model=gwf, strt=initial.copy())
    flopy.mf6.ModflowGwfnpf(model=gwf, icelltype=0, k=5.)
    if transient_steps:
        flopy.mf6.ModflowGwfsto(model=gwf, iconvert=0, ss=1.e-4, steady_state={0: True}, transient={1: True})
    boundaries = [((layer, row, column), initial[layer, row, column])
                  for layer in range(2) for row in range(rows) for column in (0, columns - 1)]
    flopy.mf6.ModflowGwfchd(model=gwf, stress_period_data=boundaries)
    connections, fractions = channel_connections(count=count, branching=branching, branch_depth=branch_depth)
    cell_index = np.arange(count)
    reach_rows, column_index = np.divmod(cell_index, columns - 2)
    reach_columns = np.where(reach_rows % 2 == 0, column_index + 1, columns - 2 - column_index)
    slope = min(1.e-4, 1. / (cell_size * count))
    bed_top = 9.8 - slope * cell_size * cell_index
    width, manning, time_conversion, upstream = 3., .03, 86400., 2000.
    data = [(i, (0, int(row), int(column)), cell_size, width, slope, bed_top[i], .5, .0005,
             manning, len(connections[i]) - 1, fractions[i], 0)
            for i, (row, column) in enumerate(zip(reach_rows, reach_columns, strict=True))]
    forcing = {0: [(0, 'INFLOW', upstream)]}
    initial_stages = None
    if transient_steps:
        forcing[1] = [(0, 'INFLOW', upstream * 1.02)]
        depth = (upstream * manning / (width * time_conversion * np.sqrt(slope))) ** .6
        initial_stages = [(i, elevation + depth) for i, elevation in enumerate(bed_top)]
    flopy.mf6.ModflowGwfsfr(model=gwf, pname='stream', nreaches=count, packagedata=data, connectiondata=connections,
                           perioddata=forcing, time_conversion=time_conversion, storage=bool(transient_steps) or None,
                           initialstages=initial_stages, maximum_depth_change=1.e-9, maximum_iterations=150,
                           stage_filerecord='stream.stg', budget_filerecord='stream.cbc', save_flows=True)
    flopy.mf6.ModflowGwfoc(model=gwf, head_filerecord=f'{name}.hds', budget_filerecord=f'{name}.cbc',
                          saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--columns', type=int, required=True)
    parser.add_argument('--reaches', type=int, required=True)
    parser.add_argument('--branching', action='store_true')
    parser.add_argument('--branch-depth', type=int, default=0)
    parser.add_argument('--transient-steps', type=int, default=0)
    arguments = parser.parse_args()
    build_model(output=arguments.output, rows=arguments.rows, columns=arguments.columns,
                count=arguments.reaches, branching=arguments.branching,
                transient_steps=arguments.transient_steps, branch_depth=arguments.branch_depth)
