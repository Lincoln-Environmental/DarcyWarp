"""Combine the temporal K adjoint and forcing sensitivities and check the transpose."""

import numpy as np

from joint_adjoint import CACHE, seed
from joint_physics import SCALE, Joint, Targets, tangent


def kpass(path):
    dom = Joint()
    t = Targets(dom)
    dom.set_field(seed(dom), np.zeros(len(SCALE)))
    D = np.load(CACHE / "space.npz")["D"]
    a = np.load(CACHE / "gradient.npz")
    x = tangent(dom, t, np.load(path, mmap_mode="r"), D, False)
    ref = a["g"].T @ D
    diff = np.linalg.norm(ref - a["q"].T @ (t.w[:, None] * x["J"])) / np.linalg.norm(
        ref
    )
    print("transpose", diff)
    if not diff < 1e-7:
        raise ArithmeticError(diff)
    np.savez(CACHE / "kpass.npz", transpose=diff, **x)


if __name__ == "__main__":
    import sys

    kpass(sys.argv[1] if len(sys.argv) > 1 else "cache/continuous/second_states.npy")
