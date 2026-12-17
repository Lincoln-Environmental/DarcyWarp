# SPDX-License-Identifier: AGPL-3.0-only
import numpy as np


def stress_coefficient(smd_mm: np.ndarray, raw_mm: np.ndarray, paw_mm: np.ndarray) -> np.ndarray:
    """Linear ET stress coefficient ks [-].

    .. code:: text

        ks = 1                              SMD <= RAW
        ks = (PAW - SMD) / (PAW - RAW)      RAW < SMD < PAW
        ks = 0                              SMD >= PAW

    :param smd_mm: soil moisture deficit [mm].
    :param raw_mm: readily available water [mm].
    :param paw_mm: plant available water [mm].
    :return: stress coefficient in [0, 1].
    """
    smd = np.asarray(smd_mm, dtype=np.float64)
    raw = np.asarray(raw_mm, dtype=np.float64)
    paw = np.asarray(paw_mm, dtype=np.float64)
    ks = np.ones_like(smd)
    stressed = smd > raw
    denom = paw - raw  # > 0 except raw == paw, where ks stays 1 by definition
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    ks = np.where(stressed, np.clip((paw - smd) / safe_denom, 0.0, 1.0), ks)
    ks = np.where(smd >= paw, 0.0, ks)
    return ks
