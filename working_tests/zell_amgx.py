"""Optional frozen-system comparison using NVIDIA AmgX's public C API."""

from contextlib import ExitStack
import ctypes as ct
import json
from time import perf_counter

import numpy as np
import warp as wp

from working_tests.zell_boomeramg import address


def run_amgx(*, matrix, rhs, library, config, device, restart, budget, tolerance):
    """Run AmgX FGMRES with an upstream AMG configuration and return its correction."""
    lib = ct.CDLL(str(library))
    config = json.loads(config.read_text())
    config["solver"].update(max_iters=budget, gmres_n_restart=restart, tolerance=tolerance,
                            monitor_residual=1, store_res_history=1)

    def call(name, *arguments):
        result = getattr(lib, f"AMGX_{name}")(*arguments)
        if result:
            message = ct.create_string_buffer(1024)
            lib.AMGX_get_error_string(result, message, len(message))
            raise RuntimeError(f"AMGX_{name}: {message.value.decode(errors='replace')}")

    started = perf_counter()
    with ExitStack() as resources:
        def create(*, kind, arguments):
            handle = ct.c_void_p()
            call(f"{kind}_create", ct.byref(handle), *arguments)
            resources.callback(call, f"{kind}_destroy", handle)
            return handle

        call("initialize")
        resources.callback(call, "finalize")
        config_handle = create(kind="config", arguments=(json.dumps(config).encode(),))
        gpu = wp.get_device(ident=device)
        device_id = ct.c_int(gpu.ordinal)
        amgx_resources = create(kind="resources", arguments=(config_handle, None, 1, ct.byref(device_id)))
        mode = 8193  # AMGX_mode_dDDI in amgx_config.h
        a = create(kind="matrix", arguments=(amgx_resources, mode))
        b = create(kind="vector", arguments=(amgx_resources, mode))
        x = create(kind="vector", arguments=(amgx_resources, mode))
        solver = create(kind="solver", arguments=(amgx_resources, mode, config_handle))
        indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
        row_offsets = np.ascontiguousarray(matrix.indptr, dtype=np.int32)
        values = np.ascontiguousarray(matrix.data, dtype=np.float64)
        rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        size = rhs.size
        call("matrix_upload_all", a, size, matrix.nnz, 1, 1, address(array=row_offsets),
             address(array=indices), address(array=values), None)
        call("vector_upload", b, size, 1, address(array=rhs))
        call("vector_set_zero", x, size, 1)
        call("solver_setup", solver, a)
        wp.synchronize_device(device=device)
        setup_seconds = perf_counter() - started
        started = perf_counter()
        call("solver_solve_with_0_initial_guess", solver, b, x)
        correction = np.empty_like(rhs)
        call("vector_download", x, address(array=correction))
        wp.synchronize_device(device=device)
        solve_seconds = perf_counter() - started
        iterations, status = ct.c_int(), ct.c_int()
        call("solver_get_iterations_number", solver, ct.byref(iterations))
        call("solver_get_status", solver, ct.byref(status))
        return correction, dict(setup_seconds=setup_seconds, solve_seconds=solve_seconds,
            iterations=iterations.value, amgx_status=status.value)
