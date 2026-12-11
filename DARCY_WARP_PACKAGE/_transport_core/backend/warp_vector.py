"""Reusable Warp vector primitives and deterministic weighted reductions.

The reduction baseline favours reproducibility over peak throughput: each
logical block accumulates a fixed contiguous range in a fixed order, then the
partial array is reduced recursively.  It avoids atomics and keeps all field
data on the selected device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .warp_backend import require_warp

wp = require_warp()

_REDUCTION_CHUNK = 256


@wp.kernel
def _fill_f32(values: wp.array(dtype=wp.float32), value: float):
    values[wp.tid()] = value


@wp.kernel
def _fill_f64(values: wp.array(dtype=wp.float64), value: wp.float64):
    values[wp.tid()] = value


@wp.kernel
def _copy_f32(
    source: wp.array(dtype=wp.float32), destination: wp.array(dtype=wp.float32)
):
    destination[wp.tid()] = source[wp.tid()]


@wp.kernel
def _copy_f64(
    source: wp.array(dtype=wp.float64), destination: wp.array(dtype=wp.float64)
):
    destination[wp.tid()] = source[wp.tid()]


@wp.kernel
def _scale_f32(values: wp.array(dtype=wp.float32), factor: float):
    index = wp.tid()
    values[index] = factor * values[index]


@wp.kernel
def _scale_f64(values: wp.array(dtype=wp.float64), factor: wp.float64):
    index = wp.tid()
    values[index] = factor * values[index]


@wp.kernel
def _axpy_f32(
    source: wp.array(dtype=wp.float32),
    factor: float,
    destination: wp.array(dtype=wp.float32),
):
    index = wp.tid()
    destination[index] = destination[index] + factor * source[index]


@wp.kernel
def _axpy_f64(
    source: wp.array(dtype=wp.float64),
    factor: wp.float64,
    destination: wp.array(dtype=wp.float64),
):
    index = wp.tid()
    destination[index] = destination[index] + factor * source[index]


@wp.kernel
def _linear_combination_f32(
    left: wp.array(dtype=wp.float32),
    left_factor: float,
    right: wp.array(dtype=wp.float32),
    right_factor: float,
    output: wp.array(dtype=wp.float32),
):
    index = wp.tid()
    output[index] = left_factor * left[index] + right_factor * right[index]


@wp.kernel
def _linear_combination_f64(
    left: wp.array(dtype=wp.float64),
    left_factor: wp.float64,
    right: wp.array(dtype=wp.float64),
    right_factor: wp.float64,
    output: wp.array(dtype=wp.float64),
):
    index = wp.tid()
    output[index] = left_factor * left[index] + right_factor * right[index]


@wp.kernel
def _multiply_f32(
    left: wp.array(dtype=wp.float32),
    right: wp.array(dtype=wp.float32),
    output: wp.array(dtype=wp.float32),
):
    index = wp.tid()
    output[index] = left[index] * right[index]


@wp.kernel
def _multiply_f64(
    left: wp.array(dtype=wp.float64),
    right: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    index = wp.tid()
    output[index] = left[index] * right[index]


@wp.kernel
def _masked_axpy_f32(
    source: wp.array(dtype=wp.float32),
    factor: float,
    active: wp.array(dtype=wp.int32),
    destination: wp.array(dtype=wp.float32),
):
    index = wp.tid()
    if active[index] != 0:
        destination[index] = destination[index] + factor * source[index]


@wp.kernel
def _masked_axpy_f64(
    source: wp.array(dtype=wp.float64),
    factor: wp.float64,
    active: wp.array(dtype=wp.int32),
    destination: wp.array(dtype=wp.float64),
):
    index = wp.tid()
    if active[index] != 0:
        destination[index] = destination[index] + factor * source[index]


@wp.kernel
def _weighted_dot_partial_f32_f32(
    left: wp.array(dtype=wp.float32),
    right: wp.array(dtype=wp.float32),
    weights: wp.array(dtype=wp.float32),
    active: wp.array(dtype=wp.int32),
    count: int,
    partials: wp.array(dtype=wp.float32),
):
    block = wp.tid()
    start = block * _REDUCTION_CHUNK
    end = wp.min(start + _REDUCTION_CHUNK, count)
    total = wp.float32(0.0)
    for index in range(start, end):
        if active[index] != 0:
            total = total + weights[index] * left[index] * right[index]
    partials[block] = total


@wp.kernel
def _weighted_dot_partial_f32_f64(
    left: wp.array(dtype=wp.float32),
    right: wp.array(dtype=wp.float32),
    weights: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    count: int,
    partials: wp.array(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _REDUCTION_CHUNK
    end = wp.min(start + _REDUCTION_CHUNK, count)
    total = wp.float64(0.0)
    for index in range(start, end):
        if active[index] != 0:
            total = total + weights[index] * wp.float64(left[index]) * wp.float64(
                right[index]
            )
    partials[block] = total


@wp.kernel
def _weighted_dot_partial_f64(
    left: wp.array(dtype=wp.float64),
    right: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32),
    count: int,
    partials: wp.array(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _REDUCTION_CHUNK
    end = wp.min(start + _REDUCTION_CHUNK, count)
    total = wp.float64(0.0)
    for index in range(start, end):
        if active[index] != 0:
            total = total + weights[index] * left[index] * right[index]
    partials[block] = total


@wp.kernel
def _sum_partial_f32(
    source: wp.array(dtype=wp.float32),
    count: int,
    partials: wp.array(dtype=wp.float32),
):
    block = wp.tid()
    start = block * _REDUCTION_CHUNK
    end = wp.min(start + _REDUCTION_CHUNK, count)
    total = wp.float32(0.0)
    for index in range(start, end):
        total = total + source[index]
    partials[block] = total


@wp.kernel
def _sum_partial_f64(
    source: wp.array(dtype=wp.float64),
    count: int,
    partials: wp.array(dtype=wp.float64),
):
    block = wp.tid()
    start = block * _REDUCTION_CHUNK
    end = wp.min(start + _REDUCTION_CHUNK, count)
    total = wp.float64(0.0)
    for index in range(start, end):
        total = total + source[index]
    partials[block] = total


@wp.kernel
def _sqrt_scalar_f32(
    source: wp.array(dtype=wp.float32),
    output: wp.array(dtype=wp.float32),
):
    output[0] = wp.sqrt(wp.max(source[0], wp.float32(0.0)))


@wp.kernel
def _sqrt_scalar_f64(
    source: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    output[0] = wp.sqrt(wp.max(source[0], wp.float64(0.0)))


@wp.kernel
def _all_finite_f32(
    values: wp.array(dtype=wp.float32),
    count: int,
    result: wp.array(dtype=wp.int32),
):
    total = int(1)
    for index in range(count):
        if not wp.isfinite(values[index]):
            total = int(0)
    result[0] = total


@wp.kernel
def _all_finite_f64(
    values: wp.array(dtype=wp.float64),
    count: int,
    result: wp.array(dtype=wp.int32),
):
    total = int(1)
    for index in range(count):
        if not wp.isfinite(values[index]):
            total = int(0)
    result[0] = total


class WarpVectorOps:
    """Typed, device-resident vector operations for one fixed vector length.

    :param device: Warp device identifier or device object.
    :param dtype: Storage dtype, either FP32 or FP64.
    :param size: Number of flat vector entries.
    :param reduction_dtype: FP32 or FP64 scalar accumulation precision.
    """

    def __init__(
        self,
        *,
        device: Any,
        dtype: Any,
        size: int,
        reduction_dtype: Any | None = None,
    ) -> None:
        self.device = wp.get_device(device)
        self.dtype = np.dtype(dtype)
        self.reduction_dtype = np.dtype(
            self.dtype if reduction_dtype is None else reduction_dtype
        )
        self.size = int(size)
        if self.size <= 0:
            raise ValueError("size must be positive.")
        if self.reduction_dtype.itemsize < self.dtype.itemsize:
            raise ValueError("reduction_dtype must be at least as precise as dtype.")
        if self.dtype == np.dtype(np.float32):
            self.wp_dtype = wp.float32
            self._fill_kernel = _fill_f32
            self._copy_kernel = _copy_f32
            self._scale_kernel = _scale_f32
            self._axpy_kernel = _axpy_f32
            self._linear_combination_kernel = _linear_combination_f32
            self._multiply_kernel = _multiply_f32
            self._masked_axpy_kernel = _masked_axpy_f32
            self._finite_kernel = _all_finite_f32
        elif self.dtype == np.dtype(np.float64):
            self.wp_dtype = wp.float64
            self._fill_kernel = _fill_f64
            self._copy_kernel = _copy_f64
            self._scale_kernel = _scale_f64
            self._axpy_kernel = _axpy_f64
            self._linear_combination_kernel = _linear_combination_f64
            self._multiply_kernel = _multiply_f64
            self._masked_axpy_kernel = _masked_axpy_f64
            self._finite_kernel = _all_finite_f64
        else:
            raise ValueError("Warp vector storage supports only float32 and float64.")
        if self.reduction_dtype == np.dtype(np.float32):
            if self.dtype != np.dtype(np.float32):
                raise ValueError("FP32 reduction requires FP32 storage.")
            self.wp_reduction_dtype = wp.float32
            self._dot_kernel = _weighted_dot_partial_f32_f32
            self._sum_kernel = _sum_partial_f32
            self._sqrt_kernel = _sqrt_scalar_f32
        elif self.reduction_dtype == np.dtype(np.float64):
            self.wp_reduction_dtype = wp.float64
            self._dot_kernel = (
                _weighted_dot_partial_f32_f64
                if self.dtype == np.dtype(np.float32)
                else _weighted_dot_partial_f64
            )
            self._sum_kernel = _sum_partial_f64
            self._sqrt_kernel = _sqrt_scalar_f64
        else:
            raise ValueError("Warp reductions support only float32 and float64.")
        self.partial_size = max(
            1, (self.size + _REDUCTION_CHUNK - 1) // _REDUCTION_CHUNK
        )
        self.partials_a = wp.zeros(
            self.partial_size, dtype=self.wp_reduction_dtype, device=self.device
        )
        self.partials_b = wp.zeros(
            self.partial_size, dtype=self.wp_reduction_dtype, device=self.device
        )
        self.scalar = wp.zeros(1, dtype=self.wp_reduction_dtype, device=self.device)
        self.finite = wp.zeros(1, dtype=wp.int32, device=self.device)

    def empty(self) -> Any:
        """Allocate one flat storage-precision vector on this device."""
        return wp.empty(self.size, dtype=self.wp_dtype, device=self.device)

    def zeros(self) -> Any:
        """Allocate one zero-filled flat storage-precision vector on this device."""
        return wp.zeros(self.size, dtype=self.wp_dtype, device=self.device)

    def _validate(self, values: Any, name: str) -> None:
        if not isinstance(values, wp.array):
            raise TypeError(f"{name} must be a Warp array.")
        if values.size != self.size or values.ndim != 1:
            raise ValueError(
                f"{name} must be a flat Warp array with {self.size} entries."
            )
        if values.dtype != self.wp_dtype:
            raise TypeError(
                f"{name} has dtype {values.dtype}; expected {self.wp_dtype}."
            )
        if values.device != self.device:
            raise ValueError(f"{name} is on {values.device}; expected {self.device}.")

    def _validate_auxiliary(self, values: Any, name: str, dtype: Any) -> None:
        """Validate non-storage vectors such as masks and volume weights."""
        if not isinstance(values, wp.array):
            raise TypeError(f"{name} must be a Warp array.")
        if values.size != self.size or values.ndim != 1:
            raise ValueError(
                f"{name} must be a flat Warp array with {self.size} entries."
            )
        if values.dtype != dtype:
            raise TypeError(f"{name} has dtype {values.dtype}; expected {dtype}.")
        if values.device != self.device:
            raise ValueError(f"{name} is on {values.device}; expected {self.device}.")

    def fill(self, values: Any, value: float) -> None:
        """Fill a device vector in place.

        :param values: Device vector to modify.
        :param value: Scalar fill value.
        """
        self._validate(values, "values")
        wp.launch(
            self._fill_kernel,
            dim=self.size,
            inputs=[values, value],
            device=self.device,
        )

    def copy(self, source: Any, destination: Any) -> None:
        """Copy one device vector to another.

        :param source: Device vector to read.
        :param destination: Device vector to overwrite.
        """
        self._validate(source, "source")
        self._validate(destination, "destination")
        wp.launch(
            self._copy_kernel,
            dim=self.size,
            inputs=[source],
            outputs=[destination],
            device=self.device,
        )

    def scale(self, values: Any, factor: float) -> None:
        """Scale a device vector in place.

        :param values: Device vector to modify.
        :param factor: Scalar multiplier.
        """
        self._validate(values, "values")
        wp.launch(
            self._scale_kernel,
            dim=self.size,
            inputs=[values, factor],
            device=self.device,
        )

    def axpy(self, source: Any, factor: float, destination: Any) -> None:
        """Update ``destination += factor * source`` on device.

        :param source: Device vector multiplied by ``factor``.
        :param factor: Scalar source multiplier.
        :param destination: Device vector updated in place.
        """
        self._validate(source, "source")
        self._validate(destination, "destination")
        wp.launch(
            self._axpy_kernel,
            dim=self.size,
            inputs=[source, factor],
            outputs=[destination],
            device=self.device,
        )

    def linear_combination(
        self,
        left: Any,
        left_factor: float,
        right: Any,
        right_factor: float,
        output: Any,
    ) -> None:
        """Set ``output = left_factor * left + right_factor * right``.

        :param left: First device input vector.
        :param left_factor: First scalar multiplier.
        :param right: Second device input vector.
        :param right_factor: Second scalar multiplier.
        :param output: Device output vector; aliasing inputs is supported.
        """
        self._validate(left, "left")
        self._validate(right, "right")
        self._validate(output, "output")
        wp.launch(
            self._linear_combination_kernel,
            dim=self.size,
            inputs=[left, left_factor, right, right_factor],
            outputs=[output],
            device=self.device,
        )

    def multiply(self, left: Any, right: Any, output: Any) -> None:
        """Set ``output = left * right`` elementwise.

        :param left: First device input vector.
        :param right: Second device input vector.
        :param output: Device output vector.
        """
        self._validate(left, "left")
        self._validate(right, "right")
        self._validate(output, "output")
        wp.launch(
            self._multiply_kernel,
            dim=self.size,
            inputs=[left, right],
            outputs=[output],
            device=self.device,
        )

    def masked_axpy(
        self, source: Any, factor: float, active: Any, destination: Any
    ) -> None:
        """Update active entries of ``destination += factor * source``.

        :param source: Device vector multiplied by ``factor``.
        :param factor: Scalar source multiplier.
        :param active: Integer device mask selecting updated entries.
        :param destination: Device vector updated in place.
        """
        self._validate(source, "source")
        self._validate(destination, "destination")
        self._validate_auxiliary(active, "active", wp.int32)
        wp.launch(
            self._masked_axpy_kernel,
            dim=self.size,
            inputs=[source, factor, active],
            outputs=[destination],
            device=self.device,
        )

    def dot_device(self, left: Any, right: Any, weights: Any, active: Any) -> Any:
        """Return a reusable reduction-precision scalar for a weighted dot product.

        :param left: First storage-precision device vector.
        :param right: Second storage-precision device vector.
        :param weights: Reduction-precision device weights.
        :param active: Integer device mask.
        """
        self._validate(left, "left")
        self._validate(right, "right")
        self._validate_auxiliary(weights, "weights", self.wp_reduction_dtype)
        self._validate_auxiliary(active, "active", wp.int32)
        count = self.size
        wp.launch(
            self._dot_kernel,
            dim=(count + _REDUCTION_CHUNK - 1) // _REDUCTION_CHUNK,
            inputs=[left, right, weights, active, count],
            outputs=[self.partials_a],
            device=self.device,
        )
        source = self.partials_a
        destination = self.partials_b
        count = (count + _REDUCTION_CHUNK - 1) // _REDUCTION_CHUNK
        while count > 1:
            next_count = (count + _REDUCTION_CHUNK - 1) // _REDUCTION_CHUNK
            wp.launch(
                self._sum_kernel,
                dim=next_count,
                inputs=[source, count],
                outputs=[destination],
                device=self.device,
            )
            source, destination = destination, source
            count = next_count
        if source.ptr != self.scalar.ptr:
            wp.copy(self.scalar, source, count=1)
        return self.scalar

    def norm_device(self, values: Any, weights: Any, active: Any) -> Any:
        """Return a reusable reduction-precision weighted-L2 scalar.

        :param values: Storage-precision device vector.
        :param weights: Reduction-precision device weights.
        :param active: Integer device mask.
        """
        squared = self.dot_device(values, values, weights, active)
        wp.launch(
            self._sqrt_kernel,
            dim=1,
            inputs=[squared],
            outputs=[self.scalar],
            device=self.device,
        )
        return self.scalar

    def scalar_to_host(self, scalar: Any) -> float:
        """Explicitly synchronize and copy one reduction-precision scalar.

        :param scalar: Length-one reduction-precision device array.
        """
        if (
            not isinstance(scalar, wp.array)
            or scalar.size != 1
            or scalar.dtype != self.wp_reduction_dtype
        ):
            raise TypeError(
                "scalar must be a length-one reduction-precision Warp array."
            )
        return float(scalar.numpy()[0])

    def dot(self, left: Any, right: Any, weights: Any, active: Any) -> float:
        """Compute a weighted dot product with one explicit scalar transfer.

        :param left: First storage-precision device vector.
        :param right: Second storage-precision device vector.
        :param weights: Reduction-precision device weights.
        :param active: Integer device mask.
        """
        return self.scalar_to_host(self.dot_device(left, right, weights, active))

    def norm(self, values: Any, weights: Any, active: Any) -> float:
        """Compute a weighted norm with one explicit scalar transfer.

        :param values: Storage-precision device vector.
        :param weights: Reduction-precision device weights.
        :param active: Integer device mask.
        """
        return self.scalar_to_host(self.norm_device(values, weights, active))

    def all_finite(self, values: Any) -> bool:
        """Return whether all entries are finite using one scalar transfer.

        :param values: Storage-precision device vector to inspect.
        """
        self._validate(values, "values")
        wp.launch(
            self._finite_kernel,
            dim=1,
            inputs=[values, self.size],
            outputs=[self.finite],
            device=self.device,
        )
        return bool(self.finite.numpy()[0])
