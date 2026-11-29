# SPDX-License-Identifier: AGPL-3.0-or-later
"""CUDA direct factorisation for the checked NPF sparse recovery."""

from contextlib import contextmanager


@contextmanager
def factor_cuda_correction(*, device, matrix, rhs):
    """Factor one equilibrated Newton matrix on CUDA for its correction solves.

    :param device: CUDA Warp device that owns the nonlinear solve.
    :param matrix: Equilibrated, potentially nonsymmetric SciPy CSR Jacobian.
    :param rhs: Initial equilibrated right-hand side.
    :yields: A function that solves for a new equilibrated right-hand side.
    :raises RuntimeError: If GPU sparse recovery is unavailable or fails.
    """
    try:
        from cuda.core import CUDAError
        from nvmath.bindings.cudss import cuDSSError
        from nvmath.sparse.advanced import DirectSolver, ExecutionCUDA
    except (ImportError, OSError) as error:
        raise RuntimeError('CUDA sparse recovery requires nvmath-python and NVIDIA cuDSS') from error

    execution = ExecutionCUDA(device_id=device.ordinal,
        hybrid_memory_mode_options={'hybrid_memory_mode': False})
    try:
        with DirectSolver(a=matrix, b=rhs, execution=execution) as solver:
            plan = solver.plan()
            required = int(plan.memory_estimates['peak_device_memory'])
            available = device.free_memory
            if required > available:
                raise RuntimeError(f'cuDSS estimates {required} bytes for GPU sparse recovery '
                                   f'with {available} bytes free')
            solver.factorize()
            initial_rhs = rhs

            def solve(*, rhs):
                if rhs is not initial_rhs:
                    solver.reset_operands(b=rhs)
                return solver.solve()

            yield solve
    except (CUDAError, cuDSSError, MemoryError, OSError) as error:
        raise RuntimeError(f'cuDSS sparse recovery failed: {error}') from error
