"""Serial PEST++ IES comparison with explicit random prior and target ensembles."""

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyemu

from freyberg.design import DENSITIES, HDS, MEMBERS, MONTHS, SIGMA, Design, heads


def prepare(
    p,
    root,
    members=MEMBERS,
    limit=2,
    command="python -m freyberg.design",
    localized=False,
    design=None,
    observations=None,
):
    d = design if design is not None else Design("model", members)
    shutil.copytree("model", root)
    ix = d.select(p)
    np.save(root / "index.npy", ix)
    if observations is None:
        observations = heads(Path("model") / HDS)[:, d.active][MONTHS][:, ix]
    if (
        observations.shape != (len(MONTHS), len(ix))
        or not np.isfinite(observations).all()
    ):
        raise ValueError("Invalid IES observations")
    y = observations.ravel()
    pars = [f"z{i}" for i in range(d.prior.shape[1])]
    obs = [f"h{i}" for i in range(y.size)]
    pst = pyemu.Pst.from_par_obs_names(pars, obs)
    par = pst.parameter_data
    par["partrans"] = "none"
    par["parval1"] = 0.0
    par["parlbnd"] = -6.0
    par["parubnd"] = 6.0
    pst.observation_data.loc[obs, "obsval"] = y
    np.testing.assert_allclose(pst.observation_data.loc[obs, "obsval"], y)
    pst.observation_data["weight"] = 1.0 / SIGMA
    (root / "pars.tpl").write_text(
        "ptf ~\n" + "".join(f"~{name:24}~\n" for name in pars)
    )
    (root / "sim.ins").write_text("pif ~\n" + "".join(f"l1 !{name}!\n" for name in obs))
    pst.model_input_data = pd.DataFrame(
        [["pars.tpl", "pars.dat"]], columns=["pest_file", "model_file"]
    )
    pst.model_output_data = pd.DataFrame(
        [["sim.ins", "sim.dat"]], columns=["pest_file", "model_file"]
    )
    pst.model_command = [command]
    for name, data, names in [
        ("prior", d.prior, pars),
        ("noise", y + d.noise[:, :, ix].reshape(members, -1), obs),
    ]:
        pd.DataFrame(data, columns=names).to_csv(
            root / f"{name}.csv", index_label="real_name"
        )
    pst.pestpp_options.update(
        ies_par_en="prior.csv",
        ies_obs_en="noise.csv",
        ies_num_reals=members,
        ies_include_base=False,
        ies_lambda_mults=1.0,
        lambda_scale_fac=1.0,
        ies_subset_size=members,
        ies_bad_phi=1.0e30,
        ies_initial_lambda=1.0,
        ies_num_threads=1,
    )
    if localized:
        from freyberg.localizer import configure

        configure(pst, root, d, ix, pars, obs)
    pst.control_data.noptmax = limit
    pst.write(str(root / "case.pst"), version=2)
    return d


def run(p):
    root = Path(f"pest{p}")
    prepare(p, root)
    t = time.perf_counter()
    with (root / "run.log").open("w") as log:
        subprocess.run(
            ["pestpp-ies", "case.pst"],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    (root / "seconds").write_text(str(time.perf_counter() - t))


if __name__ == "__main__":
    for p in DENSITIES:
        if not Path(f"pest{p}/seconds").exists():
            run(p)
