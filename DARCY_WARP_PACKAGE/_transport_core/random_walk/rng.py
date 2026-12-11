"""Explicit counter-based random numbers shared by CPU and Warp algorithms."""

import math

_MASK = (1 << 64) - 1


def uniform(seed: int, particle_id: int, step_index: int, draw: int) -> float:
    """Return a reproducible uniform variate strictly between zero and one."""
    key = (
        int(seed)
        ^ (((int(particle_id) + 1) * 0x9E3779B97F4A7C15) & _MASK)
        ^ (((int(step_index) + 1) * 0xD1B54A32D192ED03) & _MASK)
        ^ (((int(draw) + 1) * 0x94D049BB133111EB) & _MASK)
    )
    value = (key + 0x9E3779B97F4A7C15) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    value ^= value >> 31
    return (float(value >> 12) + 0.5) * (2.0**-52)


def normal3(seed: int, particle_id: int, step_index: int) -> tuple[float, float, float]:
    """Return three standard normal variates using explicit Box-Muller pairs."""
    radius = math.sqrt(-2.0 * math.log(uniform(seed, particle_id, step_index, 0)))
    angle = 2.0 * math.pi * uniform(seed, particle_id, step_index, 1)
    radius_two = math.sqrt(-2.0 * math.log(uniform(seed, particle_id, step_index, 2)))
    angle_two = 2.0 * math.pi * uniform(seed, particle_id, step_index, 3)
    return (
        radius * math.cos(angle),
        radius * math.sin(angle),
        radius_two * math.cos(angle_two),
    )
