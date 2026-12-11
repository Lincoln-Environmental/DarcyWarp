"""Common-subspace tensor factors for reversible random-walk diffusion."""

import numpy as np


def prepare_dispersion(
    tensor: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Factor PSD tensors, rejecting spatially incompatible diffusion subspaces.

    Eigenvalues at roundoff relative to their local tensor norm are treated as
    zero; no positive diagonal jitter is added to singular tensors.
    """
    values = np.asarray(tensor, dtype=np.float64).reshape(-1, 3, 3)
    factor = np.zeros_like(values)
    inverse = np.zeros_like(values)
    logdet = np.zeros(len(values))
    ranks = np.zeros(len(values), dtype=np.int32)
    reference = None
    reference_rank = 0
    for cell in np.flatnonzero(active):
        eigenvalues, vectors = np.linalg.eigh(values[cell])
        scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        positive = eigenvalues > 256.0 * np.finfo(float).eps * scale
        rank = int(np.count_nonzero(positive))
        if rank == 0:
            continue
        basis = vectors[:, positive]
        projector = basis @ basis.T
        if reference is None:
            reference = projector
            reference_rank = rank
        elif rank != reference_rank or not np.allclose(
            projector, reference, rtol=0.0, atol=2e-11
        ):
            raise ValueError(
                "Nonzero random-walk dispersion tensors must share a diffusion rank and "
                "subspace; spatially changing nullspaces are unsupported."
            )
        spectrum = eigenvalues[positive]
        factor[cell, :, :rank] = basis * np.sqrt(spectrum)
        inverse[cell] = (basis / spectrum) @ basis.T
        logdet[cell] = np.sum(np.log(spectrum))
        ranks[cell] = rank
    if np.any(~np.isfinite(inverse)):
        raise ValueError("Dispersion inverse is not representable in FP64.")
    for array in (factor, inverse, logdet, ranks):
        array.flags.writeable = False
    return factor, inverse, logdet, ranks
