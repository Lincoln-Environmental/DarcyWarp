"""Extract active heads for the benchmark restarts from the DW run."""

from pathlib import Path

import numpy as np

from run_dw import saved_head, setup


def snapshots():
    if not Path("dw_output/p247.npy").is_file():
        raise FileNotFoundError("Run DW first")
    a = setup().model.active
    periods = sorted(set(range(0, 258, 13)) | {127, 128, 210})
    np.savez_compressed(
        "restarts.npz", active=a, **{f"p{p}": saved_head(p)[a] for p in periods}
    )


if __name__ == "__main__":
    snapshots()
