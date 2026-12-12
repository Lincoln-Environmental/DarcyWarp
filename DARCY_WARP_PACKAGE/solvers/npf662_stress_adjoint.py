# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local NPF package pullbacks. Every exchange is positive out of groundwater."""
import warp as wp

from . import npf662_kernels as physical


@wp.func
def _evt_slope(h: wp.float64, j: int, evt: physical.EvtData):
    p = evt.parameters[j]
    rate, surface, depth, top = p[0], p[1], p[2], p[3]
    response = physical.evt_flow(h, j, evt)
    slopes = wp.vec4d(wp.float64(0.))
    if h >= surface:
        slopes[0] = top
        slopes[3] = rate
    elif surface-h < depth:
        fraction = (surface-h)/depth
        slopes[1] = -response[1]
        slopes[2] = response[1]*fraction
        # Evaluate the active fraction even at zero maximum ET. The linear
        # extinction law has a unit intercept regardless of the top fraction.
        start, stop = evt.knot_offsets[j], evt.knot_offsets[j+1]
        slopes[0] = wp.float64(1.)-fraction
        if stop != start:
            x0, y0 = wp.float64(0.), top
            x1, y1 = wp.float64(1.), wp.float64(0.)
            for m in range(start, stop):
                point = evt.knots[m]
                if surface-h <= point[0]*depth:
                    x1 = point[0]
                    y1 = point[1]
                    break
                x0 = point[0]
                y0 = point[1]
            t = (fraction-x0)/(x1-x0)
            slopes[0] = y0+t*(y1-y0)
            if x0 == wp.float64(0.):
                slopes[3] = rate*(wp.float64(1.)-t)
    return response[1], slopes


@wp.kernel(enable_backward=False)
def _records(mode: int, kind: int, h: wp.array(dtype=wp.float64),
             offsets: wp.array(dtype=wp.int32), c: wp.array(dtype=wp.float64),
             level: wp.array(dtype=wp.float64), bed: wp.array(dtype=wp.float64),
             evt: physical.EvtData, controls: wp.array2d(dtype=wp.float64),
             state: wp.array(dtype=wp.float64), flows: wp.array(dtype=wp.float64)):
    i = wp.tid()
    for j in range(offsets[i], offsets[i+1]):
        # 0 = drain, 1 = river, 2 = evapotranspiration.
        dh = wp.float64(0.)
        slopes = wp.vec4d(wp.float64(0.))
        if kind == 0:
            dh = physical.drn_flow_pair(h[i], c[j], level[j])[1]
            slopes[0] = wp.max(h[i]-level[j], wp.float64(0.))
            slopes[1] = -dh
        elif kind == 1:
            dh = physical.riv_flow_pair(h[i], c[j], level[j], bed[j])[1]
            slopes[0] = wp.max(h[i], bed[j])-level[j]
            slopes[1] = -c[j]
            slopes[2] = c[j]-dh
        else:
            dh, slopes = _evt_slope(h[i], j, evt)
        if mode < 2:
            direct = wp.float64(0.)
            for column in range(controls.shape[1]):
                direct += controls[j, column]*slopes[column]
            if mode == 0:
                state[i] -= direct
            else:
                flows[j] = direct+dh*state[i]
        else:
            v = -state[i]
            if mode == 2:
                v = flows[j]
                state[i] += dh*v
            for column in range(controls.shape[1]):
                controls[j, column] += slopes[column]*v


@wp.kernel(enable_backward=False)
def _ghb(h: wp.array(dtype=wp.float64), c: wp.array(dtype=wp.float64), level: wp.array(dtype=wp.float64),
         dc: wp.array(dtype=wp.float64), dl: wp.array(dtype=wp.float64), state: wp.array(dtype=wp.float64),
         flow: wp.array(dtype=wp.float64), reverse: int):
    i = wp.tid()
    if reverse == 0:
        flow[i] = (h[i]-level[i])*dc[i]+c[i]*(state[i]-dl[i])
    else:
        state[i] += c[i]*flow[i]
        dc[i] += (h[i]-level[i])*flow[i]
        dl[i] -= c[i]*flow[i]


class StressActions:
    """Records follow the native stable cell sort and retain duplicates."""

    def __init__(self, op):
        w = op.w
        self.records = {}
        self.flows = {}
        for name in ("drn", "riv", "evt"):
            op.fields.pop(name, None)
        if w.has_drn_riv and w.drn_entry_c.size:
            self.records["drn"] = (0, w.drn_offsets, w.drn_entry_c, w.drn_entry_elev, w.drn_entry_elev)
        if w.has_drn_riv and w.riv_entry_c.size:
            self.records["riv"] = (1, w.riv_offsets, w.riv_entry_c, w.riv_entry_stage, w.riv_entry_bottom)
        if w.has_evt:
            self.records["evt"] = (2, w.evt.cell_offsets, op.empty, op.empty, op.empty)
        for name, args in self.records.items():
            n = w.evt.parameters.size if name == "evt" else args[2].size
            op.fields[name] = wp.zeros((n, 2+args[0]), dtype=wp.float64, device=w.device)
            self.flows[name] = wp.empty(n, dtype=wp.float64, device=w.device)

    def apply(self, op, mode, state, *, forcing=None, device=False):
        if mode == 2 and forcing is None:
            return
        head = op.balance_inputs[3]
        c, level = op.balance_inputs[-2:]
        if c.size and mode in (1, 2) and "ghb" not in self.flows:
            self.flows["ghb"] = wp.empty_like(head)
        keys = self.records if mode in (0, 3) else self.flows
        if mode == 2:
            if set(forcing).difference(keys):
                raise ValueError("Unavailable NPF boundary flux")
            keys = forcing
        result = {}
        for name in keys:
            flow = self.flows[name]
            if mode == 2:
                op._set(flow, forcing[name], packed=True)
            if name == "ghb":
                if not c.size:
                    raise ValueError("No GHB entries at this step")
                wp.launch(_ghb, dim=op.n, device=op.device, inputs=[head, c, level,
                    op.fields["ghb_conductance"], op.fields["ghb_head"], state, flow, mode-1])
            else:
                kind, offsets, cond, stage, bed = self.records[name]
                wp.launch(_records, dim=op.n, device=op.device, inputs=[mode, kind, head, offsets, cond,
                    stage, bed, op.w.evt, op.fields[name], state, flow])
            if mode == 1:
                result[name] = op._get(flow, device, packed=True)
        return result
