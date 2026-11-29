# SPDX-License-Identifier: AGPL-3.0-or-later
"""CUDA direct factorisation for the checked NPF sparse recovery."""

from contextlib import contextmanager


class CudaSparseMemoryError(RuntimeError):
    """The CUDA sparse correction could not be allocated."""


class CudaSparseUnavailableError(RuntimeError):
    """The optional CUDA sparse solver could not be imported."""


@contextmanager
def factor_cuda_correction(*, device, matrix, rhs):
    """Factor one equilibrated Newton matrix on CUDA for its correction solves.

    :param device: CUDA Warp device that owns the nonlinear solve.
    :param matrix: Equilibrated, potentially nonsymmetric SciPy CSR Jacobian.
    :param rhs: Initial equilibrated right-hand side.
    :yields: A function that solves for a new equilibrated right-hand side.
    :raises CudaSparseMemoryError: If the device cannot accommodate the sparse solve.
    :raises CudaSparseUnavailableError: If the optional CUDA sparse solver is absent.
    :raises RuntimeError: If GPU sparse recovery fails.
    """
    try:
        from cuda.core import CUDAError, CUDAOutOfMemoryError
        from nvmath.bindings.cudss import Status, cuDSSError
        from nvmath.sparse.advanced import DirectSolver, ExecutionCUDA
    except (ImportError, OSError) as error:
        raise CudaSparseUnavailableError('CUDA sparse recovery requires nvmath-python and NVIDIA cuDSS') from error

    execution = ExecutionCUDA(device_id=device.ordinal,
        hybrid_memory_mode_options={'hybrid_memory_mode': False})
    try:
        with DirectSolver(a=matrix, b=rhs, execution=execution) as solver:
            plan = solver.plan()
            required = int(plan.memory_estimates['peak_device_memory'])
            available = device.free_memory
            if required > available:
                raise CudaSparseMemoryError(f'cuDSS estimates {required} bytes for sparse recovery '
                                            f'with {available} bytes free on the GPU')
            solver.factorize()
            initial_rhs = rhs

            def solve(*, rhs):
                if rhs is not initial_rhs:
                    solver.reset_operands(b=rhs)
                return solver.solve()

            yield solve
    except CUDAOutOfMemoryError as error:
        raise CudaSparseMemoryError(f'CUDA ran out of memory: {error}') from error
    except cuDSSError as error:
        if error.status == Status.ALLOC_FAILED:
            raise CudaSparseMemoryError(f'cuDSS could not allocate sparse solver memory: {error}') from error
        raise RuntimeError(f'cuDSS sparse recovery failed: {error}') from error
    except (CUDAError, MemoryError, OSError) as error:
        raise RuntimeError(f'cuDSS sparse recovery failed: {error}') from error
