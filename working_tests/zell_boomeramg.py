"""Optional diagnostic bindings to an FP64 serial hypre build with 32-bit indices."""

from contextlib import ExitStack
import ctypes as ct

import numpy as np


def address(*, array):
    """Return a C pointer to a live contiguous NumPy array."""
    return ct.c_void_p(array.ctypes.data)


class HyprePreconditioner:
    """Expose one BoomerAMG V-cycle or ILU(0) triangular solve."""

    def __init__(self, *, library, matrix, method, strength_threshold):
        self.lib = ct.CDLL(str(library))
        self.method = method
        self.resources = ExitStack()
        self.indices = np.arange(matrix.shape[0], dtype=np.int32)
        self.zero = np.zeros(matrix.shape[0])
        self.call("Initialize")
        self.resources.callback(self.call, "Finalize")
        try:
            n = matrix.shape[0]
            self.matrix = ct.c_void_p()
            self.call("IJMatrixCreate", 0, 0, n - 1, 0, n - 1, ct.byref(self.matrix))
            self.resources.callback(self.call, "IJMatrixDestroy", self.matrix)
            self.call("IJMatrixSetObjectType", self.matrix, 5555)  # HYPRE_PARCSR
            self.call("IJMatrixInitialize", self.matrix)
            counts = np.ascontiguousarray(np.diff(matrix.indptr), dtype=np.int32)
            columns = np.ascontiguousarray(matrix.indices, dtype=np.int32)
            values = np.ascontiguousarray(matrix.data, dtype=np.float64)
            self.call("IJMatrixSetValues", self.matrix, n, address(array=counts), address(array=self.indices),
                      address(array=columns), address(array=values))
            self.call("IJMatrixAssemble", self.matrix)
            self.par_matrix, self.solver = ct.c_void_p(), ct.c_void_p()
            self.call("IJMatrixGetObject", self.matrix, ct.byref(self.par_matrix))
            self.rhs, self.par_rhs = self.create_vector()
            self.solution, self.par_solution = self.create_vector()
            self.call(f"{method}Create", ct.byref(self.solver))
            self.resources.callback(self.call, f"{method}Destroy", self.solver)
            self.call(f"{method}SetTol", self.solver, ct.c_double(0.))
            self.call(f"{method}SetMaxIter", self.solver, 1)
            if method == "BoomerAMG":
                self.call("BoomerAMGSetStrongThreshold", self.solver, ct.c_double(strength_threshold))
            else:
                self.call("ILUSetType", self.solver, 0)
                self.call("ILUSetLevelOfFill", self.solver, 0)
            self.call(f"{method}Setup", self.solver, self.par_matrix, self.par_rhs, self.par_solution)
        except Exception:
            self.close()
            raise

    def call(self, name, *arguments):
        code = getattr(self.lib, f"HYPRE_{name}")(*arguments)
        if code:
            self.lib.HYPRE_ClearAllErrors()
            raise RuntimeError(f"HYPRE_{name} returned {code}")

    def create_vector(self):
        vector, par = ct.c_void_p(), ct.c_void_p()
        self.call("IJVectorCreate", 0, 0, self.indices.size - 1, ct.byref(vector))
        self.resources.callback(self.call, "IJVectorDestroy", vector)
        self.call("IJVectorSetObjectType", vector, 5555)
        self.call("IJVectorInitialize", vector)
        self.call("IJVectorSetValues", vector, self.indices.size,
                  address(array=self.indices), address(array=self.zero))
        self.call("IJVectorAssemble", vector)
        self.call("IJVectorGetObject", vector, ct.byref(par))
        return vector, par

    def apply(self, vector):
        """Apply one preconditioner cycle with a zero initial correction."""
        vector = np.ascontiguousarray(vector, dtype=np.float64)
        for target, values in ((self.rhs, vector), (self.solution, self.zero)):
            self.call("IJVectorSetValues", target, self.indices.size, address(array=self.indices),
                      address(array=values))
        self.call(f"{self.method}Solve", self.solver, self.par_matrix, self.par_rhs, self.par_solution)
        result = np.empty_like(vector)
        self.call("IJVectorGetValues", self.solution, self.indices.size, address(array=self.indices),
                  address(array=result))
        return result

    def close(self):
        self.resources.close()
