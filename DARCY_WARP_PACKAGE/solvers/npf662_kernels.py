"""FP64 endpoint-only physical NPF662 faces, derivatives and safeguarded updates."""
import warp as wp


PHYSICAL_METRIC_COUNT = 10
NPFRowMetrics = wp.types.vector(length=PHYSICAL_METRIC_COUNT, dtype=wp.float64)


@wp.func
def saturation_pair(head:wp.float64,bottom:wp.float64,dz:wp.float64,cell_type:int):
    if cell_type==0:
        return wp.vec2d(wp.float64(1.),wp.float64(0.))
    t=wp.clamp((head-bottom)/dz,wp.float64(0.),wp.float64(1.))
    eps=wp.float64(1e-6)
    a=wp.float64(1.)/(wp.float64(1.)-eps)
    sat=wp.float64(1.);derivative=wp.float64(0.)
    if t<eps:
        sat=a*wp.float64(.5)*t*t/eps
        derivative=a*t/eps/dz
    elif t<wp.float64(1.)-eps:
        sat=a*t+wp.float64(.5)*(wp.float64(1.)-a)
        derivative=a/dz
    elif t<wp.float64(1.):
        sat=wp.float64(1.)-a*wp.float64(.5)*(wp.float64(1.)-t)*(wp.float64(1.)-t)/eps
        derivative=a*(wp.float64(1.)-t)/eps/dz
    return wp.vec2d(sat,derivative)


@wp.kernel(enable_backward=False)
def confined_right_derivative(c0: wp.array2d(dtype=wp.float64), dr: wp.array2d(dtype=wp.float64)):
    """Cache the derivative with respect to the other end of a linear face."""
    i = wp.tid()
    for axis in range(3):
        dr[i, axis] = -c0[i, axis]


@wp.kernel(enable_backward=False)
def confined_fluxes(head: wp.array(dtype=wp.float64), right: wp.array2d(dtype=wp.int32),
                    c0: wp.array2d(dtype=wp.float64), flux: wp.array2d(dtype=wp.float64),
                    active_rows: wp.array(dtype=wp.int32)):
    """Update the three owned fluxes while retaining the saturated Jacobian."""
    slot = wp.tid()
    i = slot
    if active_rows.shape[0]:
        i = active_rows[slot]
    centre = head[i]
    for axis in range(3):
        j = right[i, axis]
        rate = wp.float64(0.)
        if j >= 0 and c0[i, axis] > wp.float64(0.):
            rate = c0[i, axis] * (centre - head[j])
        flux[i, axis] = rate


@wp.kernel(enable_backward=False)
def physical_faces(head:wp.array(dtype=wp.float64),bottom:wp.array(dtype=wp.float64),
    types:wp.array(dtype=wp.int32),right:wp.array2d(dtype=wp.int32),c0:wp.array2d(dtype=wp.float64),
    flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    dl:wp.array2d(dtype=wp.float64),dr:wp.array2d(dtype=wp.float64),thickness:wp.array(dtype=wp.float64),linearize:int,
    active_rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    i = slot
    if active_rows.shape[0] > 0:
        i = active_rows[slot]
    for axis in range(3):
        j=right[i,axis]
        C=c0[i,axis]
        left_derivative=wp.float64(0.);right_derivative=wp.float64(0.);q=wp.float64(0.)
        if j>=0 and C>wp.float64(0.):
            donor=j
            if head[i]>head[j] or (head[i]==head[j] and axis==1):donor=i
            variable=axis!=2 and (types[i]!=0 or types[j]!=0)
            extra=wp.float64(0.)
            if variable:
                pair=saturation_pair(head[donor],bottom[donor],thickness[donor],types[donor])
                extra=C*pair[1]*(head[i]-head[j])
                C=C*pair[0]
            q=C*(head[i]-head[j])
            left_derivative=C;right_derivative=-C
            if donor==i:left_derivative+=extra
            else:right_derivative+=extra
        flux[i,axis]=q
        conductance[i,axis]=C
        if linearize!=0:
            dl[i,axis]=left_derivative;dr[i,axis]=right_derivative


@wp.kernel
def storage_terms(head:wp.array(dtype=wp.float64),previous:wp.array(dtype=wp.float64),
    bottom:wp.array(dtype=wp.float64),thickness:wp.array(dtype=wp.float64),types:wp.array(dtype=wp.int32),
    ss:wp.array(dtype=wp.float64),sy:wp.array(dtype=wp.float64),free:wp.array(dtype=wp.int32),
    rate:wp.array(dtype=wp.float64),tangent:wp.array(dtype=wp.float64),factor:wp.float64,
    rows:wp.array(dtype=wp.int32)):
    slot=wp.tid()
    i=slot
    if rows.shape[0]>0:
        i=rows[slot]
    rate[i]=wp.float64(0.);tangent[i]=wp.float64(0.)
    if free[i]==0:return
    pair=saturation_pair(head[i],bottom[i],thickness[i],types[i])
    old=saturation_pair(previous[i],bottom[i],thickness[i],types[i])
    change=pair[0]-old[0]
    yield_coefficient=wp.float64(0.)
    if types[i]!=0:yield_coefficient=sy[i]
    elastic=ss[i]*thickness[i]*(pair[0]*(head[i]-previous[i])+
        change*(previous[i]-bottom[i]-wp.float64(.5)*thickness[i]*(pair[0]+old[0])))
    rate[i]=factor*(elastic+yield_coefficient*thickness[i]*change)
    tangent[i]=factor*(ss[i]*thickness[i]*(pair[0]+pair[1]*(head[i]-bottom[i]-thickness[i]*pair[0]))+
        yield_coefficient*thickness[i]*pair[1])


@wp.kernel
def roundoff_rows(head:wp.array(dtype=wp.float64), source:wp.array(dtype=wp.float64),
    residual:wp.array(dtype=wp.float64), free:wp.array(dtype=wp.int32),
    left:wp.array2d(dtype=wp.int32), right:wp.array2d(dtype=wp.int32),
    conductance:wp.array2d(dtype=wp.float64), ghb_conductance:wp.array(dtype=wp.float64),
    ghb_head:wp.array(dtype=wp.float64), storage:wp.array(dtype=wp.float64),
    tangent:wp.array(dtype=wp.float64), previous:wp.array(dtype=wp.float64),
    previous_tangent:wp.array(dtype=wp.float64), types:wp.array(dtype=wp.int32),
    bottom:wp.array(dtype=wp.float64), thickness:wp.array(dtype=wp.float64),
    partials:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if free[i]==0:return
    scale=wp.abs(source[i])+wp.abs(storage[i])
    coordinates=wp.abs(head[i])+wp.abs(previous[i])
    # Convertible STO subtracts layer-referenced saturations. Small absolute
    # heads do not imply small operands in that subtraction.
    if types[i]!=0:coordinates+=wp.float64(2.)*(wp.abs(bottom[i])+thickness[i])
    scale+=(wp.abs(tangent[i])+wp.abs(previous_tangent[i]))*coordinates
    for axis in range(3):
        j=right[i,axis]
        if j>=0:scale+=conductance[i,axis]*(wp.abs(head[i])+wp.abs(head[j]))
        j=left[i,axis]
        if j>=0:scale+=conductance[j,axis]*(wp.abs(head[i])+wp.abs(head[j]))
    if ghb_conductance[i]>wp.float64(0.):
        scale+=ghb_conductance[i]*(wp.abs(head[i])+wp.abs(ghb_head[i]))
    allowance=wp.float64(7.105427357601002e-15)*scale  # 32 * FP64 eps
    ratio=wp.float64(0.)
    if not wp.isfinite(allowance) or allowance<wp.float64(0.) or not wp.isfinite(residual[i]):
        ratio=wp.float64(wp.inf)
    elif allowance>wp.float64(0.):ratio=wp.abs(residual[i])/allowance
    elif residual[i]!=wp.float64(0.):ratio=wp.float64(wp.inf)
    wp.atomic_max(partials,i/256,ratio)


@wp.func
def reducing_wel_flow(head: wp.float64, entry: wp.vec3d):
    """MF6 6.6.2 cubic WEL withdrawal and its analytical tangent.

    :param head: Current groundwater head.
    :param entry: Requested positive withdrawal, upper and lower thresholds.
    """
    if head >= entry[1]:
        return wp.vec2d(entry[0], wp.float64(0.))
    if head <= entry[2]:
        return wp.vec2d(wp.float64(0.), wp.float64(0.))
    width = entry[1] - entry[2]
    fraction = (head - entry[2]) / width
    withdrawal = entry[0] * fraction * fraction * (wp.float64(3.) - wp.float64(2.) * fraction)
    tangent = entry[0] * (wp.float64(6.) * fraction * (wp.float64(1.) - fraction)) / width
    return wp.vec2d(withdrawal, tangent)


@wp.func
def reducing_wel_cell(head: wp.float64, cell: int, offsets: wp.array(dtype=wp.int32),
                      entries: wp.array(dtype=wp.vec3d)):
    """Sum the independent well withdrawals and tangents in one cell.

    :param head: Current cell head.
    :param cell: Flat owning cell index.
    :param offsets: CSR offsets, empty if there are no reducing wells.
    :param entries: Per-well inputs to :func:`reducing_wel_flow`.
    """
    terms = wp.vec2d(wp.float64(0.), wp.float64(0.))
    if offsets.shape[0] != 0:
        for entry in range(offsets[cell], offsets[cell + 1]):
            terms += reducing_wel_flow(head, entries[entry])
    return terms


@wp.kernel
def reducing_wel_budget(head: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
                        entries: wp.array(dtype=wp.vec3d), realised: wp.array(dtype=wp.float64),
                        totals: wp.array(dtype=wp.float64)):
    """Record realised entry rates from accepted heads and reduce two totals.

    :param head: Accepted groundwater head grid, flattened.
    :param cells: Owning cell index for each entry.
    :param entries: Per-well inputs to :func:`reducing_wel_flow`.
    :param realised: Realised outward rate per entry, written in place.
    :param totals: Requested and realised outflow sums, accumulated in place.
    """
    index = wp.tid()
    entry = entries[index]
    flow = reducing_wel_flow(head[cells[index]], entry)[0]
    realised[index] = flow
    wp.atomic_add(totals, 0, entry[0])
    wp.atomic_add(totals, 1, flow)


@wp.struct
class EvtData:
    cell_offsets: wp.array(dtype=wp.int32)
    parameters: wp.array(dtype=wp.vec4d)
    knot_offsets: wp.array(dtype=wp.int32)
    knots: wp.array(dtype=wp.vec2d)


@wp.func
def evt_flow(head: wp.float64, index: int, data: EvtData):
    """Evaluate the active MF6 EVT segment and its exact derivative.

    :param head: Current cell head.
    :param index: Index of the independently evaluated EVT entry.
    :param data: Device parameter and segmented-curve arrays.
    """
    parameters = data.parameters[index]
    rate = parameters[0]
    surface = parameters[1]
    extinction = parameters[2]
    surface_fraction = parameters[3]
    if head >= surface:
        return wp.vec2d(rate * surface_fraction, wp.float64(0.))
    depth = surface - head
    if depth >= extinction:
        return wp.vec2d(wp.float64(0.), wp.float64(0.))
    start = data.knot_offsets[index]
    stop = data.knot_offsets[index + 1]
    if start == stop:
        tangent = rate / extinction
        return wp.vec2d(rate - tangent * depth, tangent)
    above = wp.vec2d(wp.float64(0.), surface_fraction)
    for knot_index in range(start, stop):
        below = data.knots[knot_index]
        if depth <= below[0] * extinction:
            tangent = rate * (above[1] - below[1]) / ((below[0] - above[0]) * extinction)
            return wp.vec2d(rate * above[1] - tangent * (depth - above[0] * extinction), tangent)
        above = below
    tangent = rate * above[1] / ((wp.float64(1.) - above[0]) * extinction)
    return wp.vec2d(rate * above[1] - tangent * (depth - above[0] * extinction), tangent)


@wp.func
def evt_cell_flow(head: wp.float64, cell: int, data: EvtData):
    """Sum signed EVT flow, its derivative, gross inflow and gross outflow.

    :param head: Current cell head.
    :param cell: Owning cell index.
    :param data: Device EVT entries and curve tables.
    """
    terms = wp.vec4d(wp.float64(0.))
    if data.cell_offsets.shape[0] != 0:
        for index in range(data.cell_offsets[cell], data.cell_offsets[cell + 1]):
            pair = evt_flow(head, index, data)
            terms += wp.vec4d(pair[0], pair[1], wp.max(-pair[0], wp.float64(0.)),
                              wp.max(pair[0], wp.float64(0.)))
    return terms


@wp.kernel
def evt_budget(head: wp.array(dtype=wp.float64), cells: wp.array(dtype=wp.int32),
               data: EvtData, rates: wp.array(dtype=wp.float64), totals: wp.array(dtype=wp.float64)):
    """Record realised EVT exchanges from accepted heads.

    :param head: Accepted groundwater heads.
    :param cells: Owning cell index per EVT entry.
    :param data: Device EVT parameter and curve arrays.
    :param rates: Signed outward per-entry rates, written in place.
    :param totals: Gross inflow and gross outflow, accumulated in place.
    """
    index = wp.tid()
    rate = evt_flow(head[cells[index]], index, data)[0]
    rates[index] = rate
    wp.atomic_add(totals, 0, wp.max(-rate, wp.float64(0.)))
    wp.atomic_add(totals, 1, wp.max(rate, wp.float64(0.)))


@wp.kernel
def roundoff_rows_drn_riv(head:wp.array(dtype=wp.float64), source:wp.array(dtype=wp.float64),
    residual:wp.array(dtype=wp.float64), free:wp.array(dtype=wp.int32),
    left:wp.array2d(dtype=wp.int32), right:wp.array2d(dtype=wp.int32),
    conductance:wp.array2d(dtype=wp.float64), ghb_conductance:wp.array(dtype=wp.float64),
    ghb_head:wp.array(dtype=wp.float64), storage:wp.array(dtype=wp.float64),
    tangent:wp.array(dtype=wp.float64), previous:wp.array(dtype=wp.float64),
    previous_tangent:wp.array(dtype=wp.float64), types:wp.array(dtype=wp.int32),
    bottom:wp.array(dtype=wp.float64), thickness:wp.array(dtype=wp.float64),
    drn_offsets:wp.array(dtype=wp.int32), drn_c:wp.array(dtype=wp.float64),
    drn_elevation:wp.array(dtype=wp.float64),
    riv_offsets:wp.array(dtype=wp.int32), riv_c:wp.array(dtype=wp.float64),
    riv_stage:wp.array(dtype=wp.float64), riv_bottom:wp.array(dtype=wp.float64),
    well_offsets:wp.array(dtype=wp.int32), well_entries:wp.array(dtype=wp.vec3d),
    evt: EvtData,
    partials:wp.array(dtype=wp.float64)):
    """Reduce equation-row rounding bounds including every CSR package entry.

    :param head: Current groundwater heads.
    :param source: Cell source rates.
    :param residual: Independently evaluated physical residuals.
    :param free: Free-cell indicators.
    :param left: Neighbor indices on negative coordinate faces.
    :param right: Neighbor indices on positive coordinate faces.
    :param conductance: Integrated intercell conductances.
    :param ghb_conductance: Integrated GHB conductances.
    :param ghb_head: GHB reference heads.
    :param storage: Physical storage residual contribution.
    :param tangent: Current storage tangent.
    :param previous: Previous accepted heads.
    :param previous_tangent: Previous-state restraint diagonal.
    :param types: Cell formulation codes.
    :param bottom: Cell bottoms.
    :param thickness: Cell thicknesses.
    :param drn_offsets: CSR drain entry offsets per cell.
    :param drn_c: Integrated drain entry conductances.
    :param drn_elevation: Drain entry elevations.
    :param riv_offsets: CSR river entry offsets per cell.
    :param riv_c: Integrated river entry conductances.
    :param riv_stage: River entry stages.
    :param riv_bottom: River entry bed bottoms.
    :param well_offsets: CSR offsets for flow-reducing wells.
    :param well_entries: Per-entry withdrawal and reduction thresholds.
    :param evt: Device groundwater EVT entries and curve data.
    :param partials: Per-block maximum scaled row errors, updated in place.
    :return: None; this Warp kernel updates ``partials`` in place.
    """
    i=wp.tid()
    if free[i]==0:return
    scale=wp.abs(source[i])+wp.abs(storage[i])
    coordinates=wp.abs(head[i])+wp.abs(previous[i])
    if types[i]!=0:coordinates+=wp.float64(2.)*(wp.abs(bottom[i])+thickness[i])
    scale+=(wp.abs(tangent[i])+wp.abs(previous_tangent[i]))*coordinates
    for axis in range(3):
        j=right[i,axis]
        if j>=0:scale+=conductance[i,axis]*(wp.abs(head[i])+wp.abs(head[j]))
        j=left[i,axis]
        if j>=0:scale+=conductance[j,axis]*(wp.abs(head[i])+wp.abs(head[j]))
    if ghb_conductance[i]>wp.float64(0.):
        scale+=ghb_conductance[i]*(wp.abs(head[i])+wp.abs(ghb_head[i]))
    for entry in range(drn_offsets[i],drn_offsets[i+1]):
        if drn_c[entry]>wp.float64(0.) and head[i]>drn_elevation[entry]:
            scale+=drn_c[entry]*(wp.abs(head[i])+wp.abs(drn_elevation[entry]))
    for entry in range(riv_offsets[i],riv_offsets[i+1]):
        if riv_c[entry]>wp.float64(0.):
            reference_head=wp.max(head[i],riv_bottom[entry])
            scale+=riv_c[entry]*(wp.abs(reference_head)+wp.abs(riv_stage[entry]))
    if well_offsets.shape[0] != 0:
        for index in range(well_offsets[i], well_offsets[i + 1]):
            well_input = well_entries[index]
            well = reducing_wel_flow(head[i], well_input)
            scale += well[0] + well[1] * (wp.abs(head[i]) + wp.abs(well_input[1]) + wp.abs(well_input[2]))
    if evt.cell_offsets.shape[0] != 0:
        for index in range(evt.cell_offsets[i], evt.cell_offsets[i + 1]):
            flow = evt_flow(head[i], index, evt)
            parameters = evt.parameters[index]
            scale += wp.abs(flow[0]) + wp.abs(flow[1]) * (
                wp.abs(head[i]) + wp.abs(parameters[1]) + parameters[2])
    allowance=wp.float64(7.105427357601002e-15)*scale
    ratio=wp.float64(0.)
    if not wp.isfinite(allowance) or allowance<wp.float64(0.) or not wp.isfinite(residual[i]):
        ratio=wp.float64(wp.inf)
    elif allowance>wp.float64(0.):ratio=wp.abs(residual[i])/allowance
    elif residual[i]!=wp.float64(0.):ratio=wp.float64(wp.inf)
    wp.atomic_max(partials,i/256,ratio)


@wp.kernel
def combine_roundoff(partials:wp.array(dtype=wp.float64), maximum:wp.array(dtype=wp.float64)):
    i=wp.tid()
    wp.atomic_max(maximum,0,partials[i])


@wp.func
def physical_row_metrics_base(i:int,head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),
    q_ghb:wp.float64,q_drn:wp.float64,q_riv:wp.float64,q_wel:wp.float64,q_evt:wp.float64,boundary_c:wp.float64,
    boundary_gross:wp.float64,source_gross:wp.float64,physical_tolerance:wp.float64):
    """Assemble one physical row with per-package gross exchange accounting.

    The residual uses the signed boundary sum while inflow and outflow keep
    every package contribution separate, so opposing exchanges cannot mask
    local equation errors in the throughput metrics.

    :param q_ghb: Signed GHB exchange, positive out of the aquifer.
    :param q_drn: Outward DRN discharge.
    :param q_riv: Signed RIV exchange, positive out of the aquifer.
    :param q_wel: Realised outward flow from reducing WEL entries.
    :param q_evt: Signed outward groundwater evapotranspiration.
    :param boundary_c: Combined active boundary tangent for the row diagonal.
    """
    metrics = NPFRowMetrics(wp.float64(0.))
    invalid=not wp.isfinite(head[i]) or ((free[i]!=0 or fixed[i]!=0) and wp.abs(head[i])>=wp.float64(1e20)) or not wp.isfinite(scale[i]) or scale[i]<=wp.float64(0.)
    for axis in range(3):
        if not wp.isfinite(flux[i,axis]) or not wp.isfinite(conductance[i,axis]):invalid=True
    if invalid:metrics[6]=wp.float64(1.)
    if free[i]==0:
        residual[i]=wp.float64(0.);rhs[i]=wp.float64(0.)
        return metrics
    divergence=wp.float64(0.);diagonal=wp.float64(0.);inflow=wp.float64(0.);outflow=wp.float64(0.)
    fixed_link = False
    for axis in range(3):
        j=right[i,axis]
        if j>=0:
            q=flux[i,axis];divergence+=q;diagonal+=conductance[i,axis]
            if fixed[j]!=0:
                fixed_link = fixed_link or conductance[i,axis] > wp.float64(0.)
                inflow+=wp.max(-q,wp.float64(0.));outflow+=wp.max(q,wp.float64(0.))
        j=left[i,axis]
        if j>=0:
            q=-flux[j,axis];divergence+=q;diagonal+=conductance[j,axis]
            if fixed[j]!=0:
                fixed_link = fixed_link or conductance[j,axis] > wp.float64(0.)
                inflow+=wp.max(-q,wp.float64(0.));outflow+=wp.max(q,wp.float64(0.))
    diagonal+=storage_tangent[i]+boundary_c
    r=source[i]-divergence-storage[i]-q_ghb-q_drn-q_riv-q_wel-q_evt
    inflow+=wp.max(-q_ghb,wp.float64(0.))+wp.max(-q_drn,wp.float64(0.))+wp.max(-q_riv,wp.float64(0.))+wp.max(-q_evt,wp.float64(0.))
    outflow+=wp.max(q_ghb,wp.float64(0.))+wp.max(q_drn,wp.float64(0.))+wp.max(q_riv,wp.float64(0.))+q_wel+wp.max(q_evt,wp.float64(0.))
    equivalent=wp.float64(0.)
    if diagonal>wp.float64(0.):equivalent=r/diagonal
    elif r!=wp.float64(0.):equivalent=wp.float64(wp.inf)
    residual[i]=r;rhs[i]=r/scale[i]
    metrics[0]=r*r;metrics[1]=wp.abs(r)
    metrics[2]=equivalent*equivalent
    negligible = (source[i] == wp.float64(0.) and source_gross == wp.float64(0.)
                  and boundary_gross == wp.float64(0.) and boundary_c == wp.float64(0.)
                  and storage[i] == wp.float64(0.) and storage_tangent[i] == wp.float64(0.)
                  and not fixed_link and diagonal > wp.float64(0.) and wp.abs(r) <= physical_tolerance)
    if not negligible:
        metrics[9] = metrics[2]
    metrics[3]=wp.abs(source[i])+inflow+outflow+wp.abs(storage[i])
    metrics[4]=inflow;metrics[5]=outflow
    if not wp.isfinite(r) or not wp.isfinite(diagonal):metrics[6]+=wp.float64(1.)
    metrics[7]=rhs[i]*rhs[i];metrics[8]=r
    return metrics


@wp.func
def physical_row_metrics(i:int,head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),
    source_gross:wp.float64,physical_tolerance:wp.float64):
    return physical_row_metrics_base(i,head,source,free,fixed,left,right,flux,conductance,
        scale,residual,rhs,storage,storage_tangent,wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),
        wp.float64(0.),source_gross,physical_tolerance)


@wp.func
def ghb_flow_at(i:int,head:wp.array(dtype=wp.float64),conductance:wp.array(dtype=wp.float64),
    boundary_head:wp.array(dtype=wp.float64)):
    value=wp.float64(0.)
    if conductance[i]>wp.float64(0.):value=conductance[i]*(head[i]-boundary_head[i])
    return value


@wp.func
def drn_flow_pair(head: wp.float64, conductance: wp.float64, elevation: wp.float64):
    """Evaluate drain discharge and its active-branch derivative.

    :param head: Groundwater head.
    :param conductance: Integrated drain conductance, in L²/T.
    :param elevation: Drain elevation.
    :return: ``(discharge, derivative)`` with discharge positive out of the aquifer.
    """
    flow = wp.float64(0.0)
    tangent = wp.float64(0.0)
    if conductance > wp.float64(0.0) and head > elevation:
        flow = conductance * (head - elevation)
        tangent = conductance
    return wp.vec2d(flow, tangent)


@wp.func
def riv_flow_pair(head: wp.float64, conductance: wp.float64, stage: wp.float64,
    bottom: wp.float64):
    """Evaluate river exchange and its active-branch derivative.

    :param head: Groundwater head.
    :param conductance: Integrated river conductance, in L²/T.
    :param stage: River stage.
    :param bottom: Riverbed bottom elevation.
    :return: ``(discharge, derivative)`` with discharge positive out of the aquifer.
    """
    flow = wp.float64(0.0)
    tangent = wp.float64(0.0)
    if conductance > wp.float64(0.0):
        reference_head = wp.max(head, bottom)
        flow = conductance * (reference_head - stage)
        if head > bottom:
            tangent = conductance
    return wp.vec2d(flow, tangent)


@wp.func
def trial_face_flow(i: int, j: int, axis: int, saturated: wp.float64, row_head: wp.float64,
                  trial: wp.array(dtype=wp.float64), bottom: wp.array(dtype=wp.float64),
                  thickness: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32)):
    neighbour_head = trial[j]
    coefficient = saturated
    if axis != 2 and (types[i] != 0 or types[j] != 0):
        if row_head >= neighbour_head:
            coefficient *= saturation_pair(row_head, bottom[i], thickness[i], types[i])[0]
        else:
            coefficient *= saturation_pair(neighbour_head, bottom[j], thickness[j], types[j])[0]
    return coefficient*(row_head-neighbour_head)


@wp.func
def trial_row_residual(i: int, row_head: wp.float64, trial: wp.array(dtype=wp.float64),
                 bottom: wp.array(dtype=wp.float64), thickness: wp.array(dtype=wp.float64),
                 types: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
                 right: wp.array2d(dtype=wp.int32), c0: wp.array2d(dtype=wp.float64),
                 source: wp.array(dtype=wp.float64), ghb_c: wp.array(dtype=wp.float64),
                 ghb_h: wp.array(dtype=wp.float64), drn_offsets: wp.array(dtype=wp.int32),
                 drn_c: wp.array(dtype=wp.float64), elevation: wp.array(dtype=wp.float64),
                 riv_offsets: wp.array(dtype=wp.int32), riv_c: wp.array(dtype=wp.float64),
                 stage: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
                 well_offsets: wp.array(dtype=wp.int32), well_entries: wp.array(dtype=wp.vec3d), evt: EvtData):
    r = source[i] - ghb_c[i]*(row_head-ghb_h[i])
    for axis in range(3):
        neighbour = right[i, axis]
        if neighbour >= 0:
            r -= trial_face_flow(i, neighbour, axis, c0[i, axis], row_head, trial, bottom, thickness, types)
        neighbour = left[i, axis]
        if neighbour >= 0:
            r -= trial_face_flow(i, neighbour, axis, c0[neighbour, axis], row_head, trial, bottom, thickness, types)
    if drn_offsets.shape[0] != 0:
        for entry in range(drn_offsets[i], drn_offsets[i + 1]):
            r -= drn_flow_pair(row_head, drn_c[entry], elevation[entry])[0]
    if riv_offsets.shape[0] != 0:
        for entry in range(riv_offsets[i], riv_offsets[i + 1]):
            r -= riv_flow_pair(row_head, riv_c[entry], stage[entry], bed[entry])[0]
    return r - reducing_wel_cell(row_head, i, well_offsets, well_entries)[0] - evt_cell_flow(row_head, i, evt)[0]


@wp.kernel
def rebalance_drain_trial(head: wp.array(dtype=wp.float64), trial: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=wp.float64), trial_residual: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), bottom: wp.array(dtype=wp.float64),
    thickness: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32),
    left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32),
    c0: wp.array2d(dtype=wp.float64), source: wp.array(dtype=wp.float64),
    ghb_c: wp.array(dtype=wp.float64), ghb_h: wp.array(dtype=wp.float64),
    drn_offsets: wp.array(dtype=wp.int32), drn_c: wp.array(dtype=wp.float64),
    elevation: wp.array(dtype=wp.float64), riv_offsets: wp.array(dtype=wp.int32),
    riv_c: wp.array(dtype=wp.float64), stage: wp.array(dtype=wp.float64),
    bed: wp.array(dtype=wp.float64), well_offsets: wp.array(dtype=wp.int32),
    well_entries: wp.array(dtype=wp.vec3d), evt: EvtData, flow_scale: wp.float64,
    corrected: wp.array(dtype=wp.float64), changed: wp.array(dtype=wp.int32)):
    """Resolve the newly active drain branches with trial neighbour heads held."""
    i = wp.tid()
    corrected[i] = trial[i]
    if free[i] == 0 or trial[i] <= head[i]:
        return
    if -trial_residual[i] <= wp.max(wp.abs(residual[i]), flow_scale):
        return
    opened = bool(False)
    for entry in range(drn_offsets[i], drn_offsets[i + 1]):
        if drn_c[entry] > wp.float64(0.) and head[i] <= elevation[entry] and trial[i] > elevation[entry]:
            opened = True
    if not opened:
        return

    # With neighbours held, face, drain and river outflows are monotone
    # in the cell head. Search only within the proposed head displacement.
    low = head[i]
    high = trial[i]
    for iteration in range(40):
        middle = low + wp.float64(.5) * (high - low)
        if middle == low or middle == high:
            break
        r = trial_row_residual(i, middle, trial, bottom, thickness, types, left, right,
            c0, source, ghb_c, ghb_h, drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed,
            well_offsets, well_entries, evt)
        if r < wp.float64(0.):
            high = middle
        else:
            low = middle
    corrected[i] = low + wp.float64(.5) * (high - low)
    if corrected[i] != trial[i]:
        wp.atomic_add(changed, 0, 1)


@wp.func
def wetting_neighbourhood_merit(i: int, row_head: wp.float64, trial: wp.array(dtype=wp.float64),
                trial_residual: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                bottom: wp.array(dtype=wp.float64), thickness: wp.array(dtype=wp.float64),
                types: wp.array(dtype=wp.int32), left: wp.array2d(dtype=wp.int32),
                right: wp.array2d(dtype=wp.int32), c0: wp.array2d(dtype=wp.float64),
                trial_flux: wp.array2d(dtype=wp.float64), source: wp.array(dtype=wp.float64),
                ghb_c: wp.array(dtype=wp.float64), ghb_h: wp.array(dtype=wp.float64),
                drn_offsets: wp.array(dtype=wp.int32), drn_c: wp.array(dtype=wp.float64),
                elevation: wp.array(dtype=wp.float64),
                riv_offsets: wp.array(dtype=wp.int32), riv_c: wp.array(dtype=wp.float64),
                stage: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
                well_offsets: wp.array(dtype=wp.int32), well_entries: wp.array(dtype=wp.vec3d), evt: EvtData):
    """Measure the squared residual of the cell and its free neighbours.

    :param row_head: Proposed replacement for the owning cell's trial head.
    :param trial_residual: Residuals at the unmodified trial heads.
    :param trial_flux: Face flows at the unmodified trial heads.
    """
    r = trial_row_residual(i, row_head, trial, bottom, thickness, types, left, right,
        c0, source, ghb_c, ghb_h, drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed,
        well_offsets, well_entries, evt)
    value = r * r
    for axis in range(3):
        neighbour = right[i, axis]
        if neighbour >= 0 and free[neighbour] != 0:
            flux = trial_face_flow(i, neighbour, axis, c0[i, axis], row_head, trial, bottom, thickness, types)
            # Replace the old inward flux in the neighbour's balance.
            adjusted = trial_residual[neighbour] + flux - trial_flux[i, axis]
            value += adjusted * adjusted
        neighbour = left[i, axis]
        if neighbour >= 0 and free[neighbour] != 0:
            flux = trial_face_flow(i, neighbour, axis, c0[neighbour, axis], row_head, trial, bottom, thickness, types)
            adjusted = trial_residual[neighbour] + flux + trial_flux[neighbour, axis]
            value += adjusted * adjusted
    return value


@wp.kernel
def rebalance_wetting_trial(head: wp.array(dtype=wp.float64), trial: wp.array(dtype=wp.float64),
                         residual: wp.array(dtype=wp.float64), trial_residual: wp.array(dtype=wp.float64),
                         free: wp.array(dtype=wp.int32), bottom: wp.array(dtype=wp.float64),
                         thickness: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32),
                         left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32),
                         c0: wp.array2d(dtype=wp.float64), c: wp.array2d(dtype=wp.float64),
                         trial_c: wp.array2d(dtype=wp.float64), flux: wp.array2d(dtype=wp.float64),
                         trial_flux: wp.array2d(dtype=wp.float64), dl: wp.array2d(dtype=wp.float64),
                         dr: wp.array2d(dtype=wp.float64), source: wp.array(dtype=wp.float64),
                         ghb_c: wp.array(dtype=wp.float64), ghb_h: wp.array(dtype=wp.float64),
                         drn_offsets: wp.array(dtype=wp.int32), drn_c: wp.array(dtype=wp.float64),
                         elevation: wp.array(dtype=wp.float64), riv_offsets: wp.array(dtype=wp.int32),
                         riv_c: wp.array(dtype=wp.float64), stage: wp.array(dtype=wp.float64),
                         bed: wp.array(dtype=wp.float64), well_offsets: wp.array(dtype=wp.int32),
                         well_entries: wp.array(dtype=wp.vec3d), evt: EvtData, flow_scale: wp.float64,
                         out: wp.array(dtype=wp.float64), changed: wp.array(dtype=wp.int32)):
    """Bound excessive trial wetting while retaining the trial gradients.

    :param dl: Derivative of the accepted outward flux in the owning cell head.
    :param dr: Derivative of the accepted outward flux in the neighbour head.
    :param flow_scale: Physical residual scale for selecting adverse rows.
    """
    i = wp.tid()
    out[i] = trial[i]
    if free[i] == 0 or trial[i] <= head[i] or -trial_residual[i] <= wp.max(wp.abs(residual[i]), flow_scale):
        return
    transitioned = bool(False)
    change = trial[i] - head[i]
    for axis in range(2):
        neighbour = right[i, axis]
        if neighbour >= 0 and trial_c[i, axis] > c[i, axis] and trial[i] > trial[neighbour]:
            neighbour_change = trial[neighbour] - head[neighbour]
            predicted = flux[i, axis] + dl[i, axis] * change + dr[i, axis] * neighbour_change
            if trial_flux[i, axis] > wp.max(predicted, wp.float64(0.)):
                transitioned = True
        neighbour = left[i, axis]
        if neighbour >= 0 and trial_c[neighbour, axis] > c[neighbour, axis] and trial[i] > trial[neighbour]:
            neighbour_change = trial[neighbour] - head[neighbour]
            predicted = -(flux[neighbour, axis] + dl[neighbour, axis] * neighbour_change
                          + dr[neighbour, axis] * change)
            if -trial_flux[neighbour, axis] > wp.max(predicted, wp.float64(0.)):
                transitioned = True
    if not transitioned:
        return
    # Search on the proposed segment with all other trial heads held.
    # Rechecking the original head and the unmodified trial covers endpoints
    # when the wetting kink lies outside the selected interior interval.
    low = head[i]
    high = trial[i]
    for iteration in range(72):
        left_head = low + (high - low)/wp.float64(3.)
        right_head = high - (high - low)/wp.float64(3.)
        if left_head == low or right_head == high:
            break
        left_value = wetting_neighbourhood_merit(i, left_head, trial, trial_residual, free, bottom, thickness,
                                 types, left, right, c0, trial_flux, source, ghb_c, ghb_h,
                                 drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed, well_offsets, well_entries, evt)
        right_value = wetting_neighbourhood_merit(i, right_head, trial, trial_residual, free, bottom, thickness,
                                  types, left, right, c0, trial_flux, source, ghb_c, ghb_h,
                                  drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed, well_offsets, well_entries, evt)
        if left_value <= right_value:
            high = right_head
        else:
            low = left_head
    bounded = low + wp.float64(.5)*(high-low)
    initial_value = wetting_neighbourhood_merit(i, trial[i], trial, trial_residual, free, bottom, thickness,
                                types, left, right, c0, trial_flux, source, ghb_c, ghb_h,
                                drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed, well_offsets, well_entries, evt)
    final_value = wetting_neighbourhood_merit(i, bounded, trial, trial_residual, free, bottom, thickness,
                              types, left, right, c0, trial_flux, source, ghb_c, ghb_h,
                              drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed, well_offsets, well_entries, evt)
    start_value = wetting_neighbourhood_merit(i, head[i], trial, trial_residual, free, bottom, thickness,
        types, left, right, c0, trial_flux, source, ghb_c, ghb_h,
        drn_offsets, drn_c, elevation, riv_offsets, riv_c, stage, bed, well_offsets, well_entries, evt)
    if start_value < final_value:
        bounded = head[i]
        final_value = start_value
    if final_value < initial_value:
        out[i] = bounded
    if out[i] != trial[i]:
        wp.atomic_add(changed, 0, 1)


@wp.kernel
def check_local_balance(head: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                        fixed: wp.array(dtype=wp.int32), source: wp.array(dtype=wp.float64),
                        left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32),
                        flux: wp.array2d(dtype=wp.float64), conductance: wp.array2d(dtype=wp.float64),
                        storage: wp.array(dtype=wp.float64), tangent: wp.array(dtype=wp.float64),
                        residual: wp.array(dtype=wp.float64), has_ghb: int,
                        ghb_c: wp.array(dtype=wp.float64), ghb_head: wp.array(dtype=wp.float64),
                        component_anchor: wp.array(dtype=wp.float64), has_component_anchor: int,
                        absolute_tolerance: wp.float64, relative_tolerance: wp.float64,
                        anchored_head_tolerance: wp.float64, failed: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if free[i] == 0:
        return
    throughput = wp.abs(source[i]) + wp.abs(storage[i])
    anchor = tangent[i]
    roundoff = wp.float64(0.0)
    eps = wp.float64(2.220446049250313e-16)
    if has_ghb != 0:
        anchor += ghb_c[i]
        throughput += wp.abs(ghb_flow_at(i, head, ghb_c, ghb_head))
    for axis in range(3):
        for side in range(2):
            j = right[i, axis]
            owner = i
            if side == 1:
                j = left[i, axis]
                owner = j
            if j >= 0:
                c = conductance[owner, axis]
                q = flux[owner, axis]
                throughput += wp.abs(q)
                if fixed[j] != 0:
                    anchor += c
                if q != wp.float64(0.0):
                    roundoff += (eps * wp.abs(head[i]) + eps * wp.abs(head[j])) * c
    if has_component_anchor != 0 and component_anchor[i] > wp.float64(0.0):
        anchor = component_anchor[i]
    allowance = wp.max(absolute_tolerance, relative_tolerance * throughput)
    if anchor > wp.float64(0.0):
        allowance = anchor * anchored_head_tolerance
    allowance += roundoff
    if not wp.isfinite(allowance) or wp.abs(residual[i]) > allowance:
        wp.atomic_max(failed, 0, wp.float64(1.0))


@wp.kernel(enable_backward=False)
def physical_rows_ghb(head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    metrics:wp.array2d(dtype=wp.float64),storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),
    block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64,ghb_conductance:wp.array(dtype=wp.float64),ghb_head:wp.array(dtype=wp.float64),
    span: int):
    block = wp.tid()
    start = block * span
    total = NPFRowMetrics(wp.float64(0.))
    for i in range(start, wp.min(start + span, head.shape[0])):
        q=ghb_flow_at(i,head,ghb_conductance,ghb_head)
        values=physical_row_metrics_base(i,head,source,free,fixed,left,right,flux,conductance,
            scale,residual,rhs,storage,storage_tangent,q,wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),
            ghb_conductance[i],wp.abs(q),source_gross[i],physical_tolerance)
        total += values
    for metric in range(PHYSICAL_METRIC_COUNT):
        if span == block_size:
            metrics[block, metric] = total[metric]
        elif total[metric] != wp.float64(0.):
            wp.atomic_add(metrics, start // block_size, metric, total[metric])


@wp.func
def cell_boundary_flow(head: wp.float64, offsets: wp.array(dtype=wp.int32),
    c: wp.array(dtype=wp.float64), first_level: wp.array(dtype=wp.float64),
    second_level: wp.array(dtype=wp.float64), third_level: wp.array(dtype=wp.float64),
    package: int, cell: int, entry_rate: wp.array(dtype=wp.float64)) -> wp.vec4d:
    """Sum every CSR entry's own flux for one cell.

    :param head: Current groundwater head at the cell.
    :param offsets: CSR entry offsets of shape (n + 1).
    :param c: Integrated entry conductances.
    :param first_level: Drain elevations (unused for RIV).
    :param second_level: River stages (unused for DRN).
    :param third_level: Riverbed bottoms (unused for DRN).
    :param package: Zero for DRN, one for RIV.
    :param cell: Owning cell index.
    :param entry_rate: Per-entry discharge output, positive out of the aquifer.
    :return: Signed flow, tangent, gross inflow and gross outflow for the entries.
    """
    if c.shape[0] == 0:
        return wp.vec4d(wp.float64(0.))
    flow = wp.float64(0.0)
    tangent = wp.float64(0.0)
    inflow = wp.float64(0.0)
    outflow = wp.float64(0.0)
    for entry in range(offsets[cell], offsets[cell + 1]):
        if package == 0:
            pair = drn_flow_pair(head, c[entry], first_level[entry])
        else:
            pair = riv_flow_pair(head, c[entry], second_level[entry], third_level[entry])
        flow = flow + pair[0]
        tangent = tangent + pair[1]
        entry_rate[entry] = pair[0]
        inflow += wp.max(-pair[0], wp.float64(0.0))
        outflow += wp.max(pair[0], wp.float64(0.0))
    return wp.vec4d(flow, tangent, inflow, outflow)


@wp.func
def stream_cell(i: int, sfr: wp.array(dtype=wp.vec4d), slots: wp.array(dtype=wp.int32)):
    """Read a shared exchange accumulator, or zero away from the stream."""
    if slots.shape[0] == 0:
        return sfr[i]
    slot = slots[i]
    if slot >= 0:
        return sfr[slot]
    return wp.vec4d(wp.float64(0.))


@wp.kernel(enable_backward=False)
def physical_rows_drn_riv(head:wp.array(dtype=wp.float64), source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32), fixed:wp.array(dtype=wp.int32),
    left:wp.array2d(dtype=wp.int32), right:wp.array2d(dtype=wp.int32),
    flux:wp.array2d(dtype=wp.float64), conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64), residual:wp.array(dtype=wp.float64), rhs:wp.array(dtype=wp.float64),
    metrics:wp.array2d(dtype=wp.float64), storage:wp.array(dtype=wp.float64),
    storage_tangent:wp.array(dtype=wp.float64), block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64,
    ghb_c:wp.array(dtype=wp.float64), ghb_head:wp.array(dtype=wp.float64),
    drn_offsets:wp.array(dtype=wp.int32), drn_c:wp.array(dtype=wp.float64),
    drn_elevation:wp.array(dtype=wp.float64),
    riv_offsets:wp.array(dtype=wp.int32), riv_c:wp.array(dtype=wp.float64),
    riv_stage:wp.array(dtype=wp.float64), riv_bottom:wp.array(dtype=wp.float64),
    drn_entry_rate:wp.array(dtype=wp.float64), riv_entry_rate:wp.array(dtype=wp.float64),
    well_offsets:wp.array(dtype=wp.int32), well_entries:wp.array(dtype=wp.vec3d),
    evt: EvtData, sfr: wp.array(dtype=wp.vec4d), sfr_slots: wp.array(dtype=wp.int32),
    boundary_throughput:wp.array(dtype=wp.float64),
    boundary_tangent:wp.array(dtype=wp.float64), operator_tangent:wp.array(dtype=wp.float64),
    span: int):
    """Evaluate physical rows with CSR DRN/RIV entries per cell.

    Each entry's physical flux is evaluated independently before the cell
    contributions sum, so multiple reaches or drains in one cell keep the
    exact piecewise-linear package law.

    :param head: Current or trial groundwater heads.
    :param source: Cell source rates.
    :param free: Free-cell indicators.
    :param fixed: Prescribed-head indicators.
    :param left: Neighbor indices on negative coordinate faces.
    :param right: Neighbor indices on positive coordinate faces.
    :param flux: Physical intercell fluxes.
    :param conductance: Integrated intercell conductances.
    :param scale: Fixed equation row scales.
    :param residual: Physical residual output.
    :param rhs: Assembled right-hand-side values.
    :param metrics: Per-block physical solver metrics.
    :param storage: Storage residual contribution.
    :param storage_tangent: Storage tangent contribution.
    :param block_size: Number of rows per metric block.
    :param ghb_c: Integrated GHB conductances.
    :param ghb_head: GHB reference heads.
    :param drn_offsets: CSR drain entry offsets per cell.
    :param drn_c: Integrated drain entry conductances.
    :param drn_elevation: Drain entry elevations.
    :param riv_offsets: CSR river entry offsets per cell.
    :param riv_c: Integrated river entry conductances.
    :param riv_stage: River entry stages.
    :param riv_bottom: River entry bed bottoms.
    :param drn_entry_rate: Per-entry drain discharge output.
    :param riv_entry_rate: Per-entry river discharge output.
    :param well_offsets: CSR offsets for flow-reducing wells.
    :param well_entries: Per-entry withdrawal and reduction thresholds.
    :param evt: Device groundwater evapotranspiration inputs.
    :param sfr_slots: Optional map from groundwater rows to stream accumulators.
    :param sfr: Routed SFR flux, tangent and gross exchange by cell.
    :param boundary_throughput: Combined GHB/DRN/RIV discharge output.
    :param boundary_tangent: Combined boundary tangent output.
    :param operator_tangent: Storage plus boundary diagonal output.
    :param span: Cells per lane. CPU groups contiguous rows in summation order.
    :return: None; outputs are written in place.
    """
    block = wp.tid()
    start = block * span
    total = NPFRowMetrics(wp.float64(0.))
    for i in range(start, wp.min(start + span, head.shape[0])):
        drain = cell_boundary_flow(head[i], drn_offsets, drn_c, drn_elevation, drn_elevation,
            drn_elevation, 0, i, drn_entry_rate)
        river = cell_boundary_flow(head[i], riv_offsets, riv_c, riv_stage, riv_stage,
            riv_bottom, 1, i, riv_entry_rate)
        ghb_flow = ghb_flow_at(i, head, ghb_c, ghb_head)
        well = reducing_wel_cell(head[i], i, well_offsets, well_entries)
        et = evt_cell_flow(head[i], i, evt)
        if sfr.shape[0] > 0:
            et = et + stream_cell(i, sfr, sfr_slots)
        combined_tangent = ghb_c[i] + drain[1] + river[1] + well[1] + et[1]
        boundary_throughput[i] = wp.abs(ghb_flow) + drain[2] + drain[3] + river[2] + river[3] + well[0] + et[2] + et[3]
        boundary_tangent[i] = combined_tangent
        operator_tangent[i] = storage_tangent[i] + combined_tangent
        values = physical_row_metrics_base(i, head, source, free, fixed, left, right, flux, conductance,
            scale, residual, rhs, storage, storage_tangent,
            ghb_flow, drain[0], river[0], well[0], et[0], combined_tangent,
            boundary_throughput[i], source_gross[i], physical_tolerance)
        if free[i] != 0:
            extra_in = drain[2] + river[2] + et[2] - wp.max(-drain[0], wp.float64(0.0)) - wp.max(-river[0], wp.float64(0.0)) - wp.max(-et[0], wp.float64(0.0))
            extra_out = drain[3] + river[3] + et[3] - wp.max(drain[0], wp.float64(0.0)) - wp.max(river[0], wp.float64(0.0)) - wp.max(et[0], wp.float64(0.0))
            values[3] += extra_in + extra_out
            values[4] += extra_in
            values[5] += extra_out
        total += values
    for metric in range(PHYSICAL_METRIC_COUNT):
        if span == block_size:
            metrics[block, metric] = total[metric]
        elif total[metric] != wp.float64(0.):
            wp.atomic_add(metrics, start // block_size, metric, total[metric])


@wp.kernel
def physical_rows_drn_riv_tiled(head:wp.array(dtype=wp.float64), source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32), fixed:wp.array(dtype=wp.int32),
    left:wp.array2d(dtype=wp.int32), right:wp.array2d(dtype=wp.int32),
    flux:wp.array2d(dtype=wp.float64), conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64), residual:wp.array(dtype=wp.float64), rhs:wp.array(dtype=wp.float64),
    metrics:wp.array(dtype=wp.float64), storage:wp.array(dtype=wp.float64),
    storage_tangent:wp.array(dtype=wp.float64), block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64,
    ghb_c:wp.array(dtype=wp.float64), ghb_head:wp.array(dtype=wp.float64),
    drn_offsets:wp.array(dtype=wp.int32), drn_c:wp.array(dtype=wp.float64),
    drn_elevation:wp.array(dtype=wp.float64),
    riv_offsets:wp.array(dtype=wp.int32), riv_c:wp.array(dtype=wp.float64),
    riv_stage:wp.array(dtype=wp.float64), riv_bottom:wp.array(dtype=wp.float64),
    drn_entry_rate:wp.array(dtype=wp.float64), riv_entry_rate:wp.array(dtype=wp.float64),
    well_offsets:wp.array(dtype=wp.int32), well_entries:wp.array(dtype=wp.vec3d),
    evt: EvtData, sfr: wp.array(dtype=wp.vec4d), sfr_slots: wp.array(dtype=wp.int32),
    boundary_throughput:wp.array(dtype=wp.float64),
    boundary_tangent:wp.array(dtype=wp.float64), operator_tangent:wp.array(dtype=wp.float64),
    active_rows: wp.array(dtype=wp.int32)):
    """Tiled equivalent of :func:`physical_rows_drn_riv`.

    :param head: Current or trial groundwater heads.
    :param source: Cell source rates.
    :param free: Free-cell indicators.
    :param fixed: Prescribed-head indicators.
    :param left: Neighbor indices on negative coordinate faces.
    :param right: Neighbor indices on positive coordinate faces.
    :param flux: Physical intercell fluxes.
    :param conductance: Integrated intercell conductances.
    :param scale: Fixed equation row scales.
    :param residual: Physical residual output.
    :param rhs: Assembled right-hand-side values.
    :param metrics: Per-block physical solver metrics.
    :param storage: Storage residual contribution.
    :param storage_tangent: Storage tangent contribution.
    :param block_size: Number of rows per metric block.
    :param ghb_c: Integrated GHB conductances.
    :param ghb_head: GHB reference heads.
    :param drn_offsets: CSR drain entry offsets per cell.
    :param drn_c: Integrated drain entry conductances.
    :param drn_elevation: Drain entry elevations.
    :param riv_offsets: CSR river entry offsets per cell.
    :param riv_c: Integrated river entry conductances.
    :param riv_stage: River entry stages.
    :param riv_bottom: River entry bed bottoms.
    :param drn_entry_rate: Per-entry drain discharge output.
    :param riv_entry_rate: Per-entry river discharge output.
    :param well_offsets: CSR offsets for flow-reducing wells.
    :param well_entries: Per-entry withdrawal and reduction thresholds.
    :param evt: Device groundwater evapotranspiration inputs.
    :param sfr_slots: Optional map from groundwater rows to stream accumulators.
    :param sfr: Routed SFR flux, tangent and gross exchange by cell.
    :param boundary_throughput: Combined GHB/DRN/RIV discharge output.
    :param boundary_tangent: Combined boundary tangent output.
    :param operator_tangent: Storage plus boundary diagonal output.
    :param active_rows: Optional flattened active-row worklist for a sparse grid.
    :return: None; outputs are written in place.
    """
    slot = wp.tid()
    i = slot
    if active_rows.shape[0] > 0:
        i = active_rows[slot]
    drain = cell_boundary_flow(head[i], drn_offsets, drn_c, drn_elevation, drn_elevation,
        drn_elevation, 0, i, drn_entry_rate)
    river = cell_boundary_flow(head[i], riv_offsets, riv_c, riv_stage, riv_stage,
        riv_bottom, 1, i, riv_entry_rate)
    ghb_flow = ghb_flow_at(i, head, ghb_c, ghb_head)
    well = reducing_wel_cell(head[i], i, well_offsets, well_entries)
    et = evt_cell_flow(head[i], i, evt)
    if sfr.shape[0] > 0:
        et = et + stream_cell(i, sfr, sfr_slots)
    combined_tangent = ghb_c[i] + drain[1] + river[1] + well[1] + et[1]
    boundary_throughput[i] = wp.abs(ghb_flow) + drain[2] + drain[3] + river[2] + river[3] + well[0] + et[2] + et[3]
    boundary_tangent[i] = combined_tangent
    operator_tangent[i] = storage_tangent[i] + combined_tangent
    values = physical_row_metrics_base(i, head, source, free, fixed, left, right, flux, conductance,
        scale, residual, rhs, storage, storage_tangent,
        ghb_flow, drain[0], river[0], well[0], et[0], combined_tangent,
        boundary_throughput[i], source_gross[i], physical_tolerance)
    if free[i] != 0:
        extra_in = drain[2] + river[2] + et[2] - wp.max(-drain[0], wp.float64(0.0)) - wp.max(-river[0], wp.float64(0.0)) - wp.max(-et[0], wp.float64(0.0))
        extra_out = drain[3] + river[3] + et[3] - wp.max(drain[0], wp.float64(0.0)) - wp.max(river[0], wp.float64(0.0)) - wp.max(et[0], wp.float64(0.0))
        values[3] += extra_in + extra_out
        values[4] += extra_in
        values[5] += extra_out
    for metric in range(PHYSICAL_METRIC_COUNT):
        wp.tile_store(metrics, wp.tile_sum(wp.tile(values[metric])), offset=(slot / block_size) * PHYSICAL_METRIC_COUNT + metric)


@wp.kernel
def check_local_balance_drn_riv(head: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
    fixed: wp.array(dtype=wp.int32), source: wp.array(dtype=wp.float64),
    left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32),
    flux: wp.array2d(dtype=wp.float64), conductance: wp.array2d(dtype=wp.float64),
    storage: wp.array(dtype=wp.float64), storage_tangent: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=wp.float64), boundary_throughput: wp.array(dtype=wp.float64),
    boundary_tangent: wp.array(dtype=wp.float64), component_anchor: wp.array(dtype=wp.float64), absolute_tolerance: wp.float64,
    relative_tolerance: wp.float64, anchored_head_tolerance: wp.float64, failed: wp.array(dtype=wp.float64)):
    """Check independently assembled cell balances including package flow.

    :param head: Accepted or trial groundwater heads.
    :param free: Free-cell indicators.
    :param fixed: Prescribed-head indicators.
    :param source: Cell source rates.
    :param left: Neighbor indices on negative coordinate faces.
    :param right: Neighbor indices on positive coordinate faces.
    :param flux: Physical intercell fluxes.
    :param conductance: Integrated intercell conductances.
    :param storage: Physical storage residual contribution.
    :param storage_tangent: Storage tangent contribution.
    :param residual: Independently evaluated physical residuals.
    :param boundary_throughput: Gross accepted DRN/RIV/GHB entry throughput.
    :param boundary_tangent: Combined active boundary tangent.
    :param absolute_tolerance: Absolute cell balance tolerance.
    :param relative_tolerance: Throughput-relative balance tolerance.
    :param anchored_head_tolerance: Head-equivalent allowance for hydraulically anchored cells.
    :param failed: Scalar failure flag, updated in place.
    :return: None; ``failed`` is set when any free-cell balance fails.
    """
    i = wp.tid()
    if free[i] == 0:
        return
    throughput = wp.abs(source[i]) + wp.abs(storage[i]) + boundary_throughput[i]
    anchor = storage_tangent[i] + boundary_tangent[i]
    roundoff = wp.float64(0.0)
    eps = wp.float64(2.220446049250313e-16)
    for axis in range(3):
        for side in range(2):
            j = right[i, axis]
            owner = i
            if side == 1:
                j = left[i, axis]
                owner = j
            if j >= 0:
                c = conductance[owner, axis]
                q = flux[owner, axis]
                throughput += wp.abs(q)
                if fixed[j] != 0:
                    anchor += c
                if q != wp.float64(0.0):
                    roundoff += (eps * wp.abs(head[i]) + eps * wp.abs(head[j])) * c
    allowance = wp.max(absolute_tolerance, relative_tolerance * throughput)
    if component_anchor[i] > wp.float64(0.0):
        anchor = component_anchor[i]
    if anchor > wp.float64(0.0):
        allowance = anchor * anchored_head_tolerance
    allowance += roundoff
    if not wp.isfinite(allowance) or wp.abs(residual[i]) > allowance:
        wp.atomic_max(failed, 0, wp.float64(1.0))


@wp.kernel
def sum_component_restraint(labels: wp.array(dtype=wp.int32), weights: wp.array(dtype=wp.float64),
    storage: wp.array(dtype=wp.float64), boundary: wp.array(dtype=wp.float64),
    sums: wp.array(dtype=wp.float64)):
    """Average actual external derivatives within each physical component."""
    i = wp.tid()
    wp.atomic_add(sums, labels[i], weights[i] * (storage[i] + boundary[i]))


@wp.kernel
def share_component_restraint(labels: wp.array(dtype=wp.int32), sums: wp.array(dtype=wp.float64),
    anchor: wp.array(dtype=wp.float64)):
    """Broadcast each component's common-head restraint to its local checks."""
    i = wp.tid()
    anchor[i] = sums[labels[i]]


@wp.kernel
def detect_connectivity_change(conductance: wp.array2d(dtype=wp.float64),
    right: wp.array2d(dtype=wp.int32), cached: wp.array2d(dtype=wp.int32),
    changed: wp.array(dtype=wp.int32)):
    """Update the conducting-face mask and reduce any change to one scalar."""
    i, axis = wp.tid()
    current = wp.int32(0)
    if right[i, axis] >= 0 and conductance[i, axis] > wp.float64(0.):
        current = wp.int32(1)
    if cached[i, axis] != current:
        cached[i, axis] = current
        wp.atomic_max(changed, 0, wp.int32(1))


@wp.kernel
def drn_riv_budget(head: wp.array(dtype=wp.float64),
    drn_offsets: wp.array(dtype=wp.int32), drn_c: wp.array(dtype=wp.float64),
    drn_elevation: wp.array(dtype=wp.float64),
    riv_offsets: wp.array(dtype=wp.int32), riv_c: wp.array(dtype=wp.float64),
    riv_stage: wp.array(dtype=wp.float64), riv_bottom: wp.array(dtype=wp.float64),
    drn_entry_rate: wp.array(dtype=wp.float64), riv_entry_rate: wp.array(dtype=wp.float64),
    drn_rate: wp.array(dtype=wp.float64), riv_rate: wp.array(dtype=wp.float64),
    totals: wp.array(dtype=wp.float64), rows: wp.array(dtype=wp.int32)):
    """Evaluate accepted entry rates, cell sums and gross exchange totals.

    Every entry keeps its own discharge so multiple reaches or drains in one
    cell retain separate physical budgets.

    :param head: Accepted groundwater heads.
    :param drn_offsets: CSR drain entry offsets per cell.
    :param drn_c: Integrated drain entry conductances.
    :param drn_elevation: Drain entry elevations.
    :param riv_offsets: CSR river entry offsets per cell.
    :param riv_c: Integrated river entry conductances.
    :param riv_stage: River entry stages.
    :param riv_bottom: River entry bed bottoms.
    :param drn_entry_rate: Per-entry drain discharge output.
    :param riv_entry_rate: Per-entry river discharge output.
    :param drn_rate: Per-cell drain discharge output, positive out of aquifer.
    :param riv_rate: Per-cell river discharge output, positive out of aquifer.
    :param totals: Gross inflow/outflow totals, accumulated in place.
    :param rows: Sorted union of cells with a drain or river entry.
    :return: None; outputs are written in place.
    """
    slot = wp.tid()
    i = rows[slot]
    drain = cell_boundary_flow(head[i], drn_offsets, drn_c, drn_elevation, drn_elevation,
        drn_elevation, 0, i, drn_entry_rate)
    river = cell_boundary_flow(head[i], riv_offsets, riv_c, riv_stage, riv_stage,
        riv_bottom, 1, i, riv_entry_rate)
    drn_rate[i] = drain[0]
    riv_rate[i] = river[0]
    wp.atomic_add(totals, 0, drain[2])
    wp.atomic_add(totals, 1, drain[3])
    wp.atomic_add(totals, 2, river[2])
    wp.atomic_add(totals, 3, river[3])


@wp.kernel
def physical_rows_ghb_tiled(head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    metrics:wp.array(dtype=wp.float64),storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),
    block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64,ghb_conductance:wp.array(dtype=wp.float64),ghb_head:wp.array(dtype=wp.float64)):
    i=wp.tid()
    q=ghb_flow_at(i,head,ghb_conductance,ghb_head)
    values=physical_row_metrics_base(i,head,source,free,fixed,left,right,flux,conductance,
        scale,residual,rhs,storage,storage_tangent,q,wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),
        ghb_conductance[i],wp.abs(q),source_gross[i],physical_tolerance)
    for metric in range(PHYSICAL_METRIC_COUNT):
        wp.tile_store(metrics,wp.tile_sum(wp.tile(values[metric])),offset=(i/block_size)*PHYSICAL_METRIC_COUNT+metric)


@wp.kernel
def ghb_diagonal(storage:wp.array(dtype=wp.float64),conductance:wp.array(dtype=wp.float64),
    result:wp.array(dtype=wp.float64)):
    i=wp.tid()
    result[i]=storage[i]+conductance[i]


@wp.kernel
def mark_sfr_failure(failed: wp.array(dtype=wp.int32), metrics: wp.array(dtype=wp.float64)):
    """Merge the stream convergence flag into the groundwater acceptance metrics.

    :param failed: Nonzero when a reach iteration failed.
    :param metrics: Reduced groundwater metrics, including the nonfinite row count.
    :return: None.
    """
    metrics[6] += wp.float64(failed[0])


@wp.kernel
def previous_restraint_diagonal(storage_tangent:wp.array(dtype=wp.float64),
    activation_tangent:wp.array(dtype=wp.float64), ghb_c:wp.array(dtype=wp.float64), drn_offsets:wp.array(dtype=wp.int32),
    drn_c:wp.array(dtype=wp.float64), drn_elevation:wp.array(dtype=wp.float64),
    riv_offsets:wp.array(dtype=wp.int32), riv_c:wp.array(dtype=wp.float64),
    riv_stage:wp.array(dtype=wp.float64), riv_bottom:wp.array(dtype=wp.float64),
    well_offsets:wp.array(dtype=wp.int32), well_entries:wp.array(dtype=wp.vec3d),
    evt: EvtData, sfr: wp.array(dtype=wp.vec4d), sfr_slots: wp.array(dtype=wp.int32),
    previous:wp.array(dtype=wp.float64), has_ghb:int, has_entries:int,
    result:wp.array(dtype=wp.float64)):
    """Combine every previous-state restraint into one preconditioner diagonal.

    Systems constrained only by an active drain or a connected river must keep
    a nonsingular approximate preconditioner without touching the physical
    residual or Newton Jacobian.

    :param storage_tangent: Physical storage tangent at the previous state.
    :param activation_tangent: Actual storage tangent at the numerical activation
        guess; its maximum with the previous tangent safeguards only the
        approximate preconditioner and never enters the physical residual.
    :param drn_offsets: Authoritative CSR drain offsets by groundwater cell.
    :param riv_offsets: Authoritative CSR river offsets by groundwater cell.
    :param ghb_c: Integrated GHB conductances.
    :param drn_c: Integrated drain conductances.
    :param drn_elevation: Drain elevations.
    :param riv_c: Integrated river conductances.
    :param riv_stage: River stages.
    :param riv_bottom: Riverbed bottoms.
    :param well_offsets: CSR offsets for flow-reducing wells.
    :param well_entries: Per-entry withdrawal and reduction thresholds.
    :param evt: Device groundwater evapotranspiration inputs.
    :param sfr_slots: Optional map from groundwater rows to stream accumulators.
    :param sfr: Routed SFR flux and tangent at the activation heads.
    :param previous: Previous accepted heads used to test branch activation.
    :param has_ghb: One when GHB arrays carry real fields.
    :param has_entries: One when CSR offsets are allocated.
    :param result: Combined previous-state restraint diagonal, written in place.
    :return: None; ``result`` is modified in place.
    """
    i=wp.tid()
    tangent = wp.max(storage_tangent[i], activation_tangent[i])
    if has_ghb != 0:
        tangent = tangent + ghb_c[i]
    if has_entries != 0:
        for entry in range(drn_offsets[i], drn_offsets[i + 1]):
            drain = drn_flow_pair(previous[i], drn_c[entry], drn_elevation[entry])
            tangent = tangent + drain[1]
        for entry in range(riv_offsets[i], riv_offsets[i + 1]):
            river = riv_flow_pair(previous[i], riv_c[entry], riv_stage[entry], riv_bottom[entry])
            tangent = tangent + river[1]
        tangent += reducing_wel_cell(previous[i], i, well_offsets, well_entries)[1]
        tangent += wp.max(wp.float64(0.), evt_cell_flow(previous[i], i, evt)[1])
    if sfr.shape[0] > 0:
        tangent += wp.max(wp.float64(0.0), stream_cell(i, sfr, sfr_slots)[1])
    result[i] = tangent


@wp.kernel
def add_cell_rates(rates:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64)):
    """Add one dense volumetric rate field into the resident source.

    :param rates: Signed per-cell volumetric rates [L³/T] to add.
    :param source: Resident cell source, updated in place.
    :return: None; ``source`` is modified in place.
    """
    i=wp.tid()
    source[i]=source[i]+rates[i]


@wp.kernel
def chd_budget(fixed: wp.array(dtype=wp.int32), source: wp.array(dtype=wp.float64),
               left: wp.array2d(dtype=wp.int32),
               right: wp.array2d(dtype=wp.int32), flux: wp.array2d(dtype=wp.float64),
               totals: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if fixed[i] != 0:
        rate = -source[i]
        for axis in range(3):
            if right[i, axis] >= 0:
                rate += flux[i, axis]
            j = left[i, axis]
            if j >= 0:
                rate -= flux[j, axis]
        wp.atomic_add(totals, 0, wp.max(rate, wp.float64(0.0)))
        wp.atomic_add(totals, 1, wp.max(-rate, wp.float64(0.0)))


@wp.kernel
def ghb_budget(head:wp.array(dtype=wp.float64),conductance:wp.array(dtype=wp.float64),
    boundary_head:wp.array(dtype=wp.float64),result:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if conductance[i]>wp.float64(0.):
        q=ghb_flow_at(i,head,conductance,boundary_head)
        wp.atomic_add(result,0,wp.max(-q,wp.float64(0.)))
        wp.atomic_add(result,1,wp.max(q,wp.float64(0.)))


@wp.kernel(enable_backward=False)
def physical_rows(head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    metrics:wp.array2d(dtype=wp.float64),storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64,
    span: int):
    block = wp.tid()
    start = block * span
    total = NPFRowMetrics(wp.float64(0.))
    for i in range(start, wp.min(start + span, head.shape[0])):
        values=physical_row_metrics(i,head,source,free,fixed,left,right,flux,conductance,scale,residual,rhs,storage,storage_tangent,source_gross[i],physical_tolerance)
        total += values
    for metric in range(PHYSICAL_METRIC_COUNT):
        if span == block_size:
            metrics[block, metric] = total[metric]
        elif total[metric] != wp.float64(0.):
            wp.atomic_add(metrics, start // block_size, metric, total[metric])


@wp.kernel
def physical_rows_tiled(head:wp.array(dtype=wp.float64),source:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    right:wp.array2d(dtype=wp.int32),flux:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    scale:wp.array(dtype=wp.float64),residual:wp.array(dtype=wp.float64),rhs:wp.array(dtype=wp.float64),
    metrics:wp.array(dtype=wp.float64),storage:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64),block_size:int, source_gross:wp.array(dtype=wp.float64), physical_tolerance:wp.float64):
    i=wp.tid()
    values=physical_row_metrics(i,head,source,free,fixed,left,right,flux,conductance,scale,residual,rhs,storage,storage_tangent,source_gross[i],physical_tolerance)
    for metric in range(PHYSICAL_METRIC_COUNT):
        wp.tile_store(metrics,wp.tile_sum(wp.tile(values[metric])),offset=(i/block_size)*PHYSICAL_METRIC_COUNT+metric)


@wp.kernel
def combine_scalar_tiled(partials:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),count:int):
    lane=wp.tid()
    value=wp.float64(0.)
    for index in range(lane,count,256):
        value+=partials[index]
    wp.tile_store(out,wp.tile_sum(wp.tile(value)),offset=0)


@wp.kernel
def combine_metrics_tiled(partials:wp.array2d(dtype=wp.float64),out:wp.array(dtype=wp.float64),count:int):
    thread=wp.tid()
    metric=thread/256
    lane=thread%256
    value=wp.float64(0.)
    for index in range(lane,count,256):
        value+=partials[index,metric]
    wp.tile_store(out,wp.tile_sum(wp.tile(value)),offset=metric)


@wp.kernel
def combine_physical_metrics(partials:wp.array2d(dtype=wp.float64),
    metrics:wp.array(dtype=wp.float64),count:int):
    metric=wp.tid()
    value=wp.float64(0.)
    for block in range(count):
        value+=partials[block,metric]
    metrics[metric]=value


@wp.kernel(enable_backward=False)
def mark_grounded_components(labels: wp.array(dtype=wp.int32), free: wp.array(dtype=wp.int32),
    fixed: wp.array(dtype=wp.int32), storage: wp.array(dtype=wp.float64),
    boundary: wp.array(dtype=wp.float64), has_boundary: bool, sfr: wp.array(dtype=wp.vec4d),
    sfr_slots: wp.array(dtype=wp.int32), grounded: wp.array(dtype=wp.float64)):
    """Mark wet components with a prescribed head or positive physical tangent.

    :param labels: Current hydraulic component indices by cell.
    :param free: Active free rows.
    :param fixed: Prescribed-head rows.
    :param storage: Accepted storage tangent.
    :param boundary: Current boundary tangent when present.
    :param has_boundary: Whether the boundary array covers the active grid.
    :param sfr_slots: Optional map from groundwater rows to stream accumulators.
    :param sfr: Per-cell SFR rate, tangent and gross exchange.
    :param grounded: Per-component flag, with 1 for SFR alone and 2 for other restraint.
    :return: None.
    """
    i = wp.tid()
    local_boundary = wp.float64(0.0)
    if has_boundary:
        local_boundary = boundary[i]
    sfr_tangent = wp.float64(0.0)
    if sfr.shape[0] > 0:
        sfr_tangent = stream_cell(i, sfr, sfr_slots)[1]
    if free[i] != 0 or fixed[i] != 0:
        if fixed[i] != 0 or storage[i] > wp.float64(0.0) or local_boundary - sfr_tangent > wp.float64(0.0):
            wp.atomic_max(grounded, labels[i], wp.float64(2.0))
        elif sfr_tangent > wp.float64(0.0):
            wp.atomic_max(grounded, labels[i], wp.float64(1.0))


@wp.kernel(enable_backward=False)
def load_resident_heads(previous: wp.array(dtype=wp.float64), prescribed: wp.array(dtype=wp.float64),
                        free: wp.array(dtype=wp.int32), fixed: wp.array(dtype=wp.int32),
                        head: wp.array(dtype=wp.float64)):
    """Seed an equation from an accepted device head in structured grid order.

    :param previous: Previously accepted head, validated by the device certificate.
    :param prescribed: Current prescribed values.
    :param free: Current active free rows.
    :param fixed: Current prescribed rows.
    :param head: Current initial head, with inactive cells zeroed.
    :return: None.
    """
    i = wp.tid()
    value = wp.float64(0.0)
    if fixed[i] != 0:
        value = prescribed[i]
    elif free[i] != 0:
        value = previous[i]
    head[i] = value


@wp.kernel(enable_backward=False)
def final_storage_certificate(head:wp.array(dtype=wp.float64),prescribed:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),fixed:wp.array(dtype=wp.int32),storage_tangent:wp.array(dtype=wp.float64),
    dl:wp.array2d(dtype=wp.float64),dr:wp.array2d(dtype=wp.float64),
    labels: wp.array(dtype=wp.int32), grounded: wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    """Reduce accepted head validity and grounding checks.

    :param head: Candidate heads in groundwater solver order.
    :param prescribed: Prescribed-head values.
    :param free: Active free rows.
    :param fixed: Prescribed-head rows.
    :param storage_tangent: Accepted storage tangent.
    :param dl: Left face derivatives.
    :param dr: Right face derivatives.
    :param labels: Current hydraulic component indices.
    :param grounded: Physical restraint flags per component.
    :param out: Reduced certificate scalars.
    :return: None.
    """
    i=wp.tid()
    if fixed[i]!=0:
        error=wp.abs(head[i]-prescribed[i])
        if not wp.isfinite(error):error=wp.float64(wp.inf)
        wp.atomic_max(out,0,error)
    if free[i]!=0 and storage_tangent[i]<=wp.float64(0.):
        wp.atomic_add(out,1,wp.float64(1.))
    invalid=not wp.isfinite(storage_tangent[i]) or storage_tangent[i]<wp.float64(0.)
    if free[i] != 0:
        flag = grounded[labels[i]]
        if flag == wp.float64(0.):
            wp.atomic_add(out,3,wp.float64(1.0))
        elif flag == wp.float64(1.):
            wp.atomic_add(out,5,wp.float64(1.0))
    if (free[i] != 0 or fixed[i] != 0) and (not wp.isfinite(head[i]) or wp.abs(head[i]) >= wp.float64(1.0e20)):
        wp.atomic_add(out,4,wp.float64(1.0))
    for axis in range(3):
        if not wp.isfinite(dl[i,axis]) or not wp.isfinite(dr[i,axis]):invalid=True
    if invalid:wp.atomic_add(out,2,wp.float64(1.))


@wp.kernel
def jacobian_action(x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64),z:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),right:wp.array2d(dtype=wp.int32),
    dl:wp.array2d(dtype=wp.float64),dr:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    c0:wp.array2d(dtype=wp.float64),scale:wp.array(dtype=wp.float64),mode:wp.array(dtype=wp.int32),counter:wp.array(dtype=wp.int64),
    alpha:wp.float64,beta:wp.float64,storage_tangent:wp.array(dtype=wp.float64),
    rows:wp.array(dtype=wp.int32), slots:wp.array(dtype=wp.int32), compact:bool):
    slot=wp.tid()
    i=slot
    if compact:i=rows[slot]
    if slot==0 and mode[0]==1:wp.atomic_add(counter,0,wp.int64(1))
    centre=x[slot]
    value=centre
    if free[i]!=0:
        value=wp.float64(0.)
        for axis in range(3):
            j=right[i,axis]
            if j>=0:
                a=dl[i,axis];b=dr[i,axis]
                if mode[0]==0:a=conductance[i,axis];b=-a
                if mode[0]==2:a=c0[i,axis];b=-a
                value+=a*centre
                if free[j]!=0:
                    neighbor=j
                    if compact:neighbor=slots[j]
                    value+=b*x[neighbor]
            j=left[i,axis]
            if j>=0:
                a=dl[j,axis];b=dr[j,axis]
                if mode[0]==0:a=conductance[j,axis];b=-a
                if mode[0]==2:a=c0[j,axis];b=-a
                value-=b*centre
                if free[j]!=0:
                    neighbor=j
                    if compact:neighbor=slots[j]
                    value-=a*x[neighbor]
        value=(value+storage_tangent[i]*centre)/scale[i]
    old=wp.float64(0.)
    if beta!=wp.float64(0.):old=beta*y[slot]
    z[slot]=alpha*value+old


@wp.kernel
def diagonal_action(x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64),z:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),right:wp.array2d(dtype=wp.int32),
    dl:wp.array2d(dtype=wp.float64),dr:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),
    c0:wp.array2d(dtype=wp.float64),scale:wp.array(dtype=wp.float64),mode:wp.array(dtype=wp.int32),alpha:wp.float64,beta:wp.float64,
    storage_tangent:wp.array(dtype=wp.float64)):
    i=wp.tid();diag=wp.float64(0.)
    if free[i]!=0:
        for axis in range(3):
            if right[i,axis]>=0:
                if mode[0]==2:diag+=c0[i,axis]
                elif mode[0]==0:diag+=conductance[i,axis]
                else:diag+=dl[i,axis]
            j=left[i,axis]
            if j>=0:
                if mode[0]==2:diag+=c0[j,axis]
                elif mode[0]==0:diag+=conductance[j,axis]
                else:diag-=dr[j,axis]
        diag+=storage_tangent[i]
    if diag==wp.float64(0.):diag=scale[i]
    old=wp.float64(0.)
    if beta!=wp.float64(0.):old=beta*y[i]
    z[i]=alpha*x[i]*scale[i]/wp.abs(diag)+old


@wp.func
def has_vertical_connection(cell: int, left: wp.array2d(dtype=wp.int32),
                            c0: wp.array2d(dtype=wp.float64)) -> bool:
    """Default NPF vertical faces retain full conductance even for dry cells."""
    if c0[cell, 2] > wp.float64(0.):
        return True
    above = left[cell, 2]
    if above >= 0:
        return c0[above, 2] > wp.float64(0.)
    return False


@wp.func
def candidate_value(i: int, head:wp.array(dtype=wp.float64),delta:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),alpha:wp.float64,
    bottom:wp.array(dtype=wp.float64),types:wp.array(dtype=wp.int32),damp_drying:int,
    right:wp.array2d(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    c0:wp.array2d(dtype=wp.float64),source:wp.array(dtype=wp.float64)) -> wp.float64:
    candidate = head[i]
    if free[i]!=0:
        candidate=head[i]+alpha*delta[i]
        if types[i] > 0 and candidate <= bottom[i]:
            if damp_drying != 0:
                # MF6 follows the column down to its lowest connected bottom.
                relaxation_bottom = bottom[i]
                below = right[i, 2]
                while below >= 0 and bottom[below] < relaxation_bottom:
                    relaxation_bottom = bottom[below]
                    below = right[below, 2]
                if candidate < relaxation_bottom:
                    candidate = relaxation_bottom + wp.float64(0.1) * (head[i] - relaxation_bottom)
            if (candidate == bottom[i] and head[i] > bottom[i] and source[i] > wp.float64(0.)
                    and not has_vertical_connection(i, left, c0)):
                # An exact bottom head closes a previously wet recharge outlet.
                # The one-tenth step can itself round to bottom.
                candidate = bottom[i] + wp.float64(0.1) * (head[i] - bottom[i])
                if candidate == bottom[i]:
                    candidate = head[i]
    return candidate


@wp.kernel
def candidate_head(head:wp.array(dtype=wp.float64),delta:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),trial:wp.array(dtype=wp.float64),alpha:wp.float64,
    bottom:wp.array(dtype=wp.float64),types:wp.array(dtype=wp.int32),damp_drying:int,
    right:wp.array2d(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    c0:wp.array2d(dtype=wp.float64),source:wp.array(dtype=wp.float64)):
    i = wp.tid()
    trial[i] = candidate_value(i,head,delta,free,alpha,bottom,types,damp_drying,right,left,c0,source)


@wp.kernel
def capped_candidate_head(head:wp.array(dtype=wp.float64),delta:wp.array(dtype=wp.float64),
    free:wp.array(dtype=wp.int32),trial:wp.array(dtype=wp.float64),search:wp.array(dtype=wp.float64),
    bottom:wp.array(dtype=wp.float64),types:wp.array(dtype=wp.int32),damp_drying:int,
    right:wp.array2d(dtype=wp.int32),left:wp.array2d(dtype=wp.int32),
    c0:wp.array2d(dtype=wp.float64),source:wp.array(dtype=wp.float64)):
    i = wp.tid()
    alpha = search[PHYSICAL_METRIC_COUNT + 1]
    if alpha == wp.float64(0.):
        trial[i] = head[i]
    else:
        trial[i] = candidate_value(i,head,delta,free,alpha,bottom,types,damp_drying,right,left,c0,source)


@wp.kernel
def initial_trial_length(correction: wp.array(dtype=wp.float64), routed: bool,
                         limit: wp.float64, report: wp.array(dtype=wp.float64)):
    maximum = correction[0]
    cap = maximum
    if routed:
        cap = correction[1]
    alpha = wp.float64(0.)
    if maximum > wp.float64(0.) and wp.isfinite(maximum):
        alpha = wp.float64(1.)
        if cap > limit:
            alpha = limit / cap
    report[PHYSICAL_METRIC_COUNT] = maximum
    report[PHYSICAL_METRIC_COUNT + 1] = alpha


@wp.kernel
def initial_trial_merit(report: wp.array(dtype=wp.float64), count: int,
                        current_flow: wp.float64, current_head: wp.float64):
    merit = wp.float64(wp.inf)
    if (report[6] == wp.float64(0.) and wp.isfinite(report[0]) and wp.isfinite(report[1])
            and wp.isfinite(report[3]) and wp.isfinite(report[4]) and wp.isfinite(report[5])
            and wp.isfinite(report[7]) and wp.isfinite(report[8])):
        flow = wp.sqrt(report[0] / wp.float64(count)) / wp.max(current_flow, wp.float64(1.e-12))
        head = wp.float64(0.)
        if wp.isfinite(current_head):
            head = wp.sqrt(report[9] / wp.float64(count)) / wp.max(current_head, wp.float64(1.e-6))
        ratio = wp.max(flow, head)
        merit = ratio * ratio
    report[PHYSICAL_METRIC_COUNT + 2] = merit


@wp.kernel
def shift_linear_diagonal(physical: wp.array(dtype=wp.float64),
                          scale: wp.array(dtype=wp.float64), shift: wp.float64,
                          typical_scale: wp.float64, linear: wp.array(dtype=wp.float64)):
    i = wp.tid()
    weight = wp.float64(1.)
    if typical_scale > wp.float64(0.):
        weight = wp.max(weight, scale[i] / typical_scale)
    linear[i] = physical[i] + shift * weight


@wp.kernel
def project_dry_trial(head: wp.array(dtype=wp.float64), bottom: wp.array(dtype=wp.float64),
                      types: wp.array(dtype=wp.int32), free: wp.array(dtype=wp.int32),
                      source: wp.array(dtype=wp.float64), ghb: wp.array(dtype=wp.float64),
                      head_tolerance: wp.float64, trial: wp.array(dtype=wp.float64),
                      left: wp.array2d(dtype=wp.int32), c0: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    trial[i] = head[i]
    if (free[i] != 0 and types[i] > 0 and source[i] == wp.float64(0.)
            and ghb[i] == wp.float64(0.) and not has_vertical_connection(i,left,c0)):
        if wp.abs(head[i] - bottom[i]) <= head_tolerance:
            trial[i] = bottom[i]


@wp.kernel
def backtrack_head(head: wp.array(dtype=wp.float64), trial: wp.array(dtype=wp.float64),
                   factor: wp.float64, maximum: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if factor != wp.float64(1.):
        trial[i] = head[i] + factor * (trial[i] - head[i])
    wp.atomic_max(maximum, 0, wp.abs(trial[i] - head[i]))


@wp.kernel
def hold_disconnected_dry_head(head: wp.array(dtype=wp.float64), bottom: wp.array(dtype=wp.float64),
                               types: wp.array(dtype=wp.int32), free: wp.array(dtype=wp.int32),
                               source: wp.array(dtype=wp.float64), residual: wp.array(dtype=wp.float64),
                               tangent: wp.array(dtype=wp.float64), left: wp.array2d(dtype=wp.int32),
                               dl: wp.array2d(dtype=wp.float64), dr: wp.array2d(dtype=wp.float64),
                               delta: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if (delta[i] == wp.float64(0.) or free[i] == 0 or types[i] == 0 or head[i] != bottom[i]
            or source[i] != wp.float64(0.) or residual[i] != wp.float64(0.) or tangent[i] != wp.float64(0.)):
        return
    for axis in range(3):
        if dl[i, axis] != wp.float64(0.) or dr[i, axis] != wp.float64(0.):
            return
        neighbour = left[i, axis]
        if neighbour >= 0 and (dl[neighbour, axis] != wp.float64(0.) or dr[neighbour, axis] != wp.float64(0.)):
            return
    # The physical equation and its Jacobian row and column vanish here.
    # Keep the dry head until forcing or a neighbouring face reconnects it.
    delta[i] = wp.float64(0.)


@wp.kernel
def correction_max(delta:wp.array(dtype=wp.float64),maximum:wp.array(dtype=wp.float64)):
    i=wp.tid()
    wp.atomic_max(maximum,0,wp.abs(delta[i]))


@wp.kernel
def correction_limits(delta: wp.array(dtype=wp.float64), head: wp.array(dtype=wp.float64),
                      bottom: wp.array(dtype=wp.float64), types: wp.array(dtype=wp.int32),
                      maximum: wp.array(dtype=wp.float64)):
    """Measure the raw correction and the maximum outside persistently dry cells."""
    i = wp.tid()
    magnitude = wp.abs(delta[i])
    wp.atomic_max(maximum, 0, magnitude)
    if types[i] <= 0 or head[i] > bottom[i] or head[i] + delta[i] > bottom[i]:
        wp.atomic_max(maximum, 1, magnitude)


@wp.kernel
def impossible_linear_rows(rhs:wp.array(dtype=wp.float64),free:wp.array(dtype=wp.int32),
    left:wp.array2d(dtype=wp.int32),right:wp.array2d(dtype=wp.int32),dl:wp.array2d(dtype=wp.float64),
    dr:wp.array2d(dtype=wp.float64),conductance:wp.array2d(dtype=wp.float64),c0:wp.array2d(dtype=wp.float64),
    mode:int,count:wp.array(dtype=wp.float64),storage_tangent:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if free[i]==0 or rhs[i]==wp.float64(0.):return
    diag=wp.float64(0.);off=wp.float64(0.)
    for axis in range(3):
        j=right[i,axis]
        if j>=0:
            a=dl[i,axis];b=dr[i,axis]
            if mode==0:a=conductance[i,axis];b=-a
            if mode==2:a=c0[i,axis];b=-a
            diag+=a
            if free[j]!=0:off+=wp.abs(b)
        j=left[i,axis]
        if j>=0:
            a=dl[j,axis];b=dr[j,axis]
            if mode==0:a=conductance[j,axis];b=-a
            if mode==2:a=c0[j,axis];b=-a
            diag-=b
            if free[j]!=0:off+=wp.abs(a)
    diag+=storage_tangent[i]
    if wp.abs(diag)+off==wp.float64(0.):wp.atomic_add(count,0,wp.float64(1.))
@wp.kernel
def previous_storage_scale(principal: wp.array(dtype=wp.float64),
    storage: wp.array(dtype=wp.float64), scale: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = principal[i]+storage[i]
    if not wp.isfinite(storage[i]) or storage[i] < wp.float64(0.):
        wp.atomic_max(invalid, 0, wp.float64(1.))
    scale[i] = wp.float64(1.)
    if value > wp.float64(0.):
        scale[i] = value


@wp.kernel
def store_head_increment(head: wp.array(dtype=wp.float64), previous: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), increment: wp.array(dtype=wp.float64)):
    i = wp.tid()
    increment[i] = wp.float64(0.)
    if free[i] != 0:
        increment[i] = head[i]-previous[i]


@wp.kernel
def predict_timestep_head(head: wp.array(dtype=wp.float64), increment: wp.array(dtype=wp.float64),
    older: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64),
    ratio: wp.float64, quadratic: int):
    i = wp.tid()
    out[i] = head[i]
    if free[i] != 0:
        change = ratio*increment[i]
        if quadratic != 0:
            change = wp.float64(2.)*increment[i]-older[i]
        out[i] = head[i]+change


@wp.kernel
def scale_period_source(base: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64), factor: wp.float64):
    i = wp.tid()
    source[i] = base[i]*factor


@wp.kernel
def add_surface_recharge(receivers: wp.array(dtype=wp.int32), rates: wp.array(dtype=wp.float64),
    column_count: int, area: wp.float64, areas: wp.array(dtype=wp.float64), uniform: int, scalar_rate: wp.float64,
    source: wp.array(dtype=wp.float64)):
    """Add areal recharge to the single eligible source cell in each column."""
    cell = receivers[wp.tid()]
    rate = scalar_rate
    if uniform == 0:
        rate = rates[cell % column_count]
    cell_area = area
    if area == wp.float64(0.):
        cell_area = areas[wp.tid()]
    source[cell] += rate * cell_area


@wp.kernel
def add_gross_source_metrics(source: wp.array(dtype=wp.float64),
    gross: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
    partials: wp.array2d(dtype=wp.float64), block_size: int):
    """Add physical source throughput omitted by signed source cancellation.

    :param source: Signed numerical source field.
    :param gross: Independently assembled gross physical source field.
    :param free: Free groundwater cells.
    :param partials: Existing per-block physical metrics, modified in place.
    :param block_size: Cells per partial metric block.
    :return: None; the signed residual and head gates remain unchanged.
    """
    i = wp.tid()
    if free[i] != 0:
        correction = gross[i] - wp.abs(source[i])
        if correction > wp.float64(0.0):
            wp.atomic_add(partials, i / block_size, 3, correction)


@wp.kernel
def add_sparse_period_wells(cells: wp.array(dtype=wp.int32), rates: wp.array(dtype=wp.float64),
    gross_rates: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
    source_gross: wp.array(dtype=wp.float64), has_gross: int):
    """Add unique sparse cell rates without full-grid WEL uploads or atomics.

    :param cells: Unique flat groundwater cell indices.
    :param rates: Stably accumulated signed WEL rates.
    :param gross_rates: Gross per-cell WEL throughput.
    :param source: Resident signed source, updated in place.
    :param source_gross: Optional resident physical throughput field.
    :param has_gross: One when the gross field is present.
    :return: None.
    """
    entry = wp.tid()
    cell = cells[entry]
    source[cell] += rates[entry]
    if has_gross != 0:
        source_gross[cell] += gross_rates[entry]


@wp.kernel
def gross_source_correction(source: wp.array(dtype=wp.float64), gross: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), correction: wp.array(dtype=wp.float64)):
    """Retain gross source reporting separately from equation acceptance."""
    i = wp.tid()
    if free[i] != 0:
        wp.atomic_add(correction, 0, gross[i] - wp.abs(source[i]))


@wp.kernel
def add_surface_recharge_gross(receivers: wp.array(dtype=wp.int32),
    rates: wp.array(dtype=wp.float64), column_count: int, area: wp.float64, areas: wp.array(dtype=wp.float64),
    uniform: int, scalar_rate: wp.float64, source_gross: wp.array(dtype=wp.float64)):
    """Add absolute surface recharge with the existing receiving-cell convention.

    :param receivers: Actual flat recharge receiving cells.
    :param rates: Optional nonuniform depth field.
    :param column_count: Horizontal cell count.
    :param area: Horizontal cell area.
    :param uniform: One for scalar recharge.
    :param scalar_rate: Uniform signed depth rate.
    :param source_gross: Resident gross physical source field.
    :return: None.
    """
    index = wp.tid()
    cell = receivers[index]
    rate = scalar_rate
    if uniform == 0:
        rate = rates[cell % column_count]
    cell_area = area
    if area == wp.float64(0.):
        cell_area = areas[index]
    source_gross[cell] += wp.abs(rate) * cell_area
