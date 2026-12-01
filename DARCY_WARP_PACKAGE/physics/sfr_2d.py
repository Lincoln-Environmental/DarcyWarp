# SPDX-License-Identifier: AGPL-3.0-or-later
"""Connect MF6 SFR routing to the native volumetric 2D groundwater residual."""

from dataclasses import replace

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.nonlinear import kernels
from DARCY_WARP_PACKAGE.physics.budgets_2d import _free_components
from DARCY_WARP_PACKAGE.physics.sfr import ChannelState, SFRPackage, audit_stream_endpoint, sfr_routed_restraint
from DARCY_WARP_PACKAGE.physics.sfr_kernels import (
    SFRRouter, check_assembled_cell_exchange, sum_audited_cell_exchange,
)


class StreamState2D:
    """Ordered SFR settings and immutable accepted channel states for a 2D model."""

    def __init__(self, *, packages, previous=None):
        self.packages = tuple(packages)
        if any(not isinstance(package, SFRPackage) for package in self.packages):
            raise TypeError("2D SFR requires SFRPackage settings")
        self.states = tuple(package.initial_state() if package.storage_weight is not None else None
                            for package in self.packages)
        if previous is not None:
            old = {}
            for package, state in zip(previous.packages, previous.states, strict=True):
                old.setdefault(package.network, []).append(state)
            networks = [package.network for package in self.packages]
            restored = list(self.states)
            for index, network in enumerate(networks):
                if restored[index] is None:
                    continue
                matches = old.get(network, ())
                if len(matches) == networks.count(network) == 1:
                    restored[index] = matches[0] or restored[index]
                elif index < len(previous.packages) and previous.packages[index].network is network:
                    restored[index] = previous.states[index] or restored[index]
            self.states = tuple(restored)

    def restore(self, *, states):
        """Restore accepted discharges from a checkpoint of the same ordered networks.

        :param states: Per-package :class:`ChannelState` values or None for steady routing.
        :return: None.
        """
        states = tuple(states)
        for package, state in zip(self.packages, states, strict=True):
            if package.storage_weight is None and state is None:
                continue
            if (package.storage_weight is None or not isinstance(state, ChannelState)
                    or state.network_id != package.network.fingerprint
                    or state.upstream.size != len(package.network.reaches)):
                raise ValueError("SFR checkpoint does not match the ordered 2D networks or storage options")
        self.states = states

    def prepare(self, *, timestep):
        """Bind the accepted channel history to one physical trial timestep.

        :param timestep: Routing duration, or None for steady flow.
        :return: SFR settings for all trial evaluations during the step.
        """
        return tuple(replace(package, previous=state, timestep=timestep) if state is not None else package
                     for package, state in zip(self.packages, self.states, strict=True))

    def accepted_endpoints(self, *, packages, results):
        """Build a checkpoint from the endpoint for the caller to commit.

        :param packages: Settings used during the step.
        :param results: Accepted reach flows in the same order.
        :return: Endpoint channel states in package order.
        """
        accepted = []
        for package, result in zip(packages, results, strict=True):
            state = package.previous
            if state is not None:
                upstream = state.upstream
                if package.timestep is not None:
                    upstream = np.where(package.reach_status == 1, result.upstream, upstream)
                state = ChannelState(upstream=upstream, downstream=result.outflow,
                                     network_id=package.network.fingerprint)
            accepted.append(state)
        return tuple(accepted)


class StreamCoupling2D:
    """Own scratch for a coupled solve and keep SFR quantities in [L³/T]."""

    def __init__(self, *, model, conductivity, packages, budget_relative, head_tolerance):
        self.device = model.device_str
        self.shape = (1, int(model.ny), int(model.nx))
        self.active = (model.active_host != 0)[None, ...]
        self.fixed = (model.bc_mask_host != 0)[None, ...]
        self.packages = packages
        self.source_budget = None
        self.routers = []
        self.mappings = []
        positive = self.active[0] & (conductivity > 0.)
        east = positive[:, :-1] & positive[:, 1:]
        south = positive[:-1, :] & positive[1:, :]
        self.labels, count = _free_components(self.active[0] & ~self.fixed[0], east, south)
        if model.wel_entries is not None:
            from DARCY_WARP_PACKAGE.physics.wel import signed_rate_budget

            free = self.labels != 0
            recharge = np.asarray(model._recharge_input_host)[free] * model.dx ** 2
            wells = model.wel_entries
            well_rates = wells.rates[free[tuple(wells.cells.T)]]
            self.source_budget = (
                signed_rate_budget(rates=recharge), signed_rate_budget(rates=well_rates))
        size = self.active.size
        self.fp64_heads = wp.empty(size, dtype=wp.float64, device=self.device) if kernels.WP_FLOAT != wp.float64 else None
        self.rows = kernels.StreamRows()
        self.rows.enabled = 1
        self.rows.exchange = wp.zeros(size, dtype=wp.vec4d, device=self.device)
        self.rows.labels = wp.array(data=self.labels.ravel(), dtype=wp.int32, device=self.device)
        self.rows.components = wp.zeros(count + 1, dtype=wp.vec4d, device=self.device)
        self.rows.invalid = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.rows.failed = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.rows.cell_flows = wp.zeros((size, 7), dtype=wp.float64, device=self.device)
        self.rows.relative = budget_relative
        self.rows.head_tolerance = head_tolerance
        self.rows.epsilon = np.finfo(model.T_field_host.dtype).eps
        self.audited_exchange = wp.zeros(size, dtype=wp.vec3d, device=self.device)
        self.audit_error = wp.zeros(2, dtype=wp.float64, device=self.device)
        for package in packages:
            mapping = package.network.groundwater_mapping(active=self.active, fixed=self.fixed)
            points, offsets = package.packed_sections()
            inputs = package.router_inputs(mapping=mapping, section_points=points, section_offsets=offsets,
                                           edge_weights=package.connection_weights())
            router = SFRRouter(device=self.device, use_graph=package.use_graph, **inputs)
            if package.routing_backend == 'cpu' and router.device.is_cuda:
                router.enable_host_routing(router=SFRRouter(device='cpu', use_graph=False, **inputs))
            router.update_channel(previous=package.previous, timestep=package.timestep)
            self.routers.append(router)
            self.mappings.append(mapping)

    def evaluate(self, *, head):
        """Route one candidate and reset the balance buffers for its residual.

        :param head: Trial or current groundwater head array on the solve device.
        :return: None.
        """
        self.rows.exchange.zero_()
        self.rows.components.zero_()
        self.rows.invalid.zero_()
        self.rows.failed.zero_()
        routed_head = head.flatten()
        if self.fp64_heads is not None:
            wp.launch(kernel=kernels.stream_heads_fp64, dim=head.size, device=self.device,
                      inputs=[routed_head, self.fp64_heads])
            routed_head = self.fp64_heads
        for router in self.routers:
            router.assemble(head=routed_head, cells=self.rows.exchange, failed=self.rows.failed)

    def check_groundwater(self, *, head):
        """Read device reductions and verify exceptional SFR-only restraints.

        :param head: Device head array for the evaluated endpoint.
        :return: Groundwater volumetric balance and acceptance diagnostics.
        """
        components = self.rows.components.numpy()[1:]
        net, gross, operand, external = components.T
        limits = np.maximum(.5 * self.rows.relative * gross,
                            32. * self.rows.epsilon * (.5 * gross + operand))
        local = not bool(self.rows.invalid.numpy()[0])
        routed = not bool(self.rows.failed.numpy()[0])
        exceptional = set()
        for package, mapping in zip(self.packages, self.mappings, strict=True):
            eligible = (mapping >= 0) & (package.reach_status != 0) & (package.hydraulic_geometry()[:, 4] > 0.)
            labels = self.labels.ravel()[mapping[eligible]]
            exceptional.update(labels[external[labels - 1] == 0.])
        floating = set()
        if exceptional and local and routed:
            restraint = sfr_routed_restraint(packages=self.packages, head=head.numpy().reshape(self.shape),
                active=self.active, fixed=self.fixed, labels=self.labels, candidate_labels=exceptional,
                device=self.device)
            floating = exceptional - restraint.restrained
        accepted = bool(local and routed and not floating and np.all(np.isfinite(components))
                        and np.all(np.abs(net) <= limits))
        return dict(accepted=accepted, balance_accepted=accepted, local_balance_accepted=local,
                    in_minus_out=-float(net.sum()), physical_throughflow=float(.5 * gross.sum()),
                    component_count=len(net), ungrounded_sfr_components=len(floating),
                    component_balance_maximum=float(np.max(np.abs(net), initial=0.)),
                    relative_tolerance=float(self.rows.relative))

    def check_streams(self):
        """Verify reach physics and mapped groundwater exchange without re-routing.

        :return: Per-package stream checks and the maximum assembled exchange error.
        """
        absolute = 1e-12
        relative = 1e-8
        self.audited_exchange.zero_()
        self.audit_error.zero_()
        for router in self.routers:
            router.enqueue_endpoint_check(absolute=absolute, relative=relative)
            wp.launch(kernel=sum_audited_cell_exchange, dim=router.count, device=self.device,
                      inputs=[router.mapping, router.exchange, self.audited_exchange])
        wp.launch(kernel=check_assembled_cell_exchange, dim=self.active.size, device=self.device,
                  inputs=[self.audited_exchange, self.rows.exchange, absolute, relative, self.audit_error])
        failed, error = self.audit_error.numpy()
        checks = tuple(router.endpoint_check() for router in self.routers)
        return bool(failed == 0. and np.isfinite(error) and all(check["accepted"] for check in checks)), checks, error

    def results(self):
        """Return audited reach arrays and volumetric exchange at the current endpoint."""
        return tuple(router.read_result(package=package, head_shape=self.shape)
                     for router, package in zip(self.routers, self.packages, strict=True))

    def budget(self, *, groundwater):
        """Read the endpoint's production groundwater budget in volumetric units."""
        from pandas import DataFrame
        from DARCY_WARP_PACKAGE.physics.budgets_2d import modflow_percent_discrepancy

        totals = wp.zeros((7, 2), dtype=wp.float64, device=self.device)
        wp.launch(kernel=kernels.stream_groundwater_budget, dim=self.active.size, device=self.device,
                  inputs=[self.rows, totals])
        flows = totals.numpy()
        report = {}
        for name, (inflow, outflow) in zip(("rcha", "ghb", "drn", "riv", "storage", "chd", "sfr"),
                                         flows, strict=True):
            report[f"{name}_in"] = float(inflow)
            report[f"{name}_out"] = float(outflow)
        if self.source_budget is not None:
            recharge, wells = self.source_budget
            report.update(rcha_in=recharge["inflow"], rcha_out=recharge["outflow"],
                          wel_in=wells["inflow"], wel_out=wells["outflow"])
        incoming = sum(value for name, value in report.items() if name.endswith("_in"))
        outgoing = sum(value for name, value in report.items() if name.endswith("_out"))
        report.update(total_in=float(incoming), total_out=float(outgoing),
                      total_in_with_storage=float(incoming), total_out_with_storage=float(outgoing),
                      in_minus_out=groundwater["in_minus_out"],
                      percent_discrepancy=modflow_percent_discrepancy(inflow=incoming, outflow=outgoing))
        return DataFrame([report])

    def boundary_discharge(self):
        """Return the evaluated drain and river volumetric outflow fields."""
        rates = self.rows.cell_flows.numpy()[:, 2:4]
        return tuple(rate.reshape(self.shape[1:]).copy() for rate in rates.T)

    def cell_rates(self, *, results):
        """Reduce accepted reach exchange to outward rate, slope, inflow and outflow grids."""
        rates = np.zeros((4, *self.shape[1:]))
        for mapping, result in zip(self.mappings, results, strict=True):
            wet = mapping >= 0
            cells = mapping[wet]
            exchange = result.exchange[wet]
            np.add.at(rates[0].ravel(), cells, exchange)
            if result.tangent is not None:
                np.add.at(rates[1].ravel(), cells, result.tangent[wet])
            np.add.at(rates[2].ravel(), cells, np.maximum(-exchange, 0.))
            np.add.at(rates[3].ravel(), cells, np.maximum(exchange, 0.))
        return rates

    def independently_verify(self, *, head, results):
        """Verify the device reach equations independently and assemble CPU groundwater rates."""
        head = head.reshape(self.shape)
        checks = tuple(audit_stream_endpoint(package=package, result=result, head=head,
            active=self.active, fixed=self.fixed, absolute=1e-12, relative=1e-8)
            for package, result in zip(self.packages, results, strict=True))
        routed = tuple(package.evaluate(head=head, active=self.active, fixed=self.fixed, device='cpu', linearize=True)
                       for package in self.packages)
        return checks, self.cell_rates(results=routed)
