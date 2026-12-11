# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model-facing access to installed native transport implementations.

Receipt ownership is checked by the model before conversion. Recording must be
enabled before the native solve; these helpers never reconstruct a missing
accepted flow history from final heads.
"""


class NativeTransportMethods:
    """Shared native convenience methods for 2D and 3D groundwater models."""

    def transport_grid(
        self, *, head, info, row_order="increasing_y", horizontal_origin=(0.0, 0.0)
    ):
        """Build transport geometry from this model's accepted water state.

        :param head: Accepted head returned by the model or an accepted history step.
        :param info: Matching accepted solve/history information.
        :param row_order: Native row orientation, increasing_y or decreasing_y.
        :param horizontal_origin: Physical minimum x/y coordinates in metres.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_transport_grid

        receipt = self.accepted_water_receipt(head=head, info=info)
        return darcywarp_transport_grid(
            receipt, row_order=row_order, horizontal_origin=horizontal_origin
        )

    def particle_interval(
        self,
        grid,
        *,
        head,
        info,
        effective_porosity,
        start_time,
        time_unit_seconds,
        **options,
    ):
        """Convert a model-owned accepted state to an ordinary particle interval.

        :param grid: Matching native transport grid.
        :param head: Accepted native head.
        :param info: Matching accepted information/token.
        :param effective_porosity: Independent mobile porosity in native cell order.
        :param start_time: Tracking interval start in seconds.
        :param time_unit_seconds: Seconds per native model time unit.
        :param options: Additional darcywarp_particle_interval keyword arguments.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_particle_interval

        return darcywarp_particle_interval(
            grid,
            self.accepted_water_receipt(head=head, info=info),
            effective_porosity=effective_porosity,
            start_time=start_time,
            time_unit_seconds=time_unit_seconds,
            **options,
        )

    def solute_interval(
        self,
        grid,
        *,
        head,
        info,
        effective_porosity,
        start_time,
        time_unit_seconds,
        **options,
    ):
        """Convert an accepted state satisfying physical mobile-water continuity.

        :param grid: Fixed orthogonal saturated transport grid.
        :param head: Accepted native head.
        :param info: Matching accepted information/token.
        :param effective_porosity: Independent mobile porosity in native cell order.
        :param start_time: Transport interval start in seconds.
        :param time_unit_seconds: Seconds per native model time unit.
        :param options: Dispersion, source concentrations and other native conversion options.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_transport_interval

        return darcywarp_transport_interval(
            grid,
            self.accepted_water_receipt(head=head, info=info),
            effective_porosity=effective_porosity,
            start_time=start_time,
            time_unit_seconds=time_unit_seconds,
            **options,
        )

    def random_walk_interval(
        self,
        grid,
        *,
        head,
        info,
        effective_porosity,
        storage_convention,
        start_time,
        time_unit_seconds,
        **options,
    ):
        """Convert accepted flow with explicit mobile-pore-volume solute storage.

        :param grid: Matching structured or layered transport grid.
        :param head: Accepted native head.
        :param info: Matching accepted information/token.
        :param effective_porosity: Independent mobile porosity in native cell order.
        :param storage_convention: Required explicit mobile_pore_volume choice.
        :param start_time: Transport interval start in seconds.
        :param time_unit_seconds: Seconds per native model time unit.
        :param options: Dispersion, source concentrations and other native conversion options.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_random_walk_interval

        return darcywarp_random_walk_interval(
            grid,
            self.accepted_water_receipt(head=head, info=info),
            effective_porosity=effective_porosity,
            storage_convention=storage_convention,
            start_time=start_time,
            time_unit_seconds=time_unit_seconds,
            **options,
        )

    def channel_network(self, *, head, info):
        """Build the accepted native SFR reach network.

        :param head: Accepted native head.
        :param info: Matching accepted information/token.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_channel_network

        return darcywarp_channel_network(
            self.accepted_water_receipt(head=head, info=info)
        )

    def channel_interval(
        self, network, *, head, info, start_time, time_unit_seconds, **options
    ):
        """Convert this model's accepted SFR routing allocations to channel paths.

        :param network: Matching native SFR channel network.
        :param head: Accepted native head.
        :param info: Matching accepted information/token.
        :param start_time: Channel interval start in seconds.
        :param time_unit_seconds: Seconds per native model time unit.
        :param options: Steady duration and row-order conversion options.
        """
        from DARCY_WARP_PACKAGE.transport.native import darcywarp_channel_interval

        return darcywarp_channel_interval(
            network,
            self.accepted_water_receipt(head=head, info=info),
            start_time=start_time,
            time_unit_seconds=time_unit_seconds,
            **options,
        )
