"""Retrieve only the pinned archive, original observations and licence."""

import shutil
import subprocess
from pathlib import Path

COMMIT = "1e76483203312c3666c8fc54b441df96a1f33a8d"
REPO = "https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model.git"
FILE = "targets_and_sensitive_sites/processed_data/optimisation_hds_targets-optimisation_period.p"


def fetch():
    if Path("source").exists():
        raise FileExistsError(
            "Use a fresh working directory. The source folder already exists."
        )

    def git(*args):
        subprocess.run(["git", "-C", "source", *args], check=True)

    Path("source").mkdir()
    git("init", "-q")
    git("remote", "add", "origin", REPO)
    git("fetch", "--depth=1", "--filter=blob:none", "origin", COMMIT)
    git(
        "restore",
        "--source=" + COMMIT,
        "--worktree",
        "--",
        "LICENSE",
        FILE,
        "optimisation/final_opt_models/3d_v1d",
        "targets_and_sensitive_sites/processed_data/river_target_locs.txt",
        "optimisation/optimisation_results/3d_v1d/opt.pst",
        "optimisation/optimisation_results/3d_v1d/opt.res",
    )
    Path("data").mkdir(exist_ok=True)
    shutil.copyfile(Path("source") / FILE, Path("data") / Path(FILE).name)


if __name__ == "__main__":
    fetch()
