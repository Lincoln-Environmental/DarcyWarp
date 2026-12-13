"""Serial Linux PEST++ IES, using the persistent Freyberg FIFO pattern."""

import os
import resource
import select
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyemu
from scipy.spatial.distance import cdist

from ..freyberg.localizer import taper
from .ensembles import draws
from .hydraulics import OUT, peak_mib
from .problem import Problem


def prepare(
    p, root, n, steps, *, initial=3.0, ensembles=None, localisation=None, options=None
):
    names = [f"p{i}" for i in range(p.map.n)]
    obs = [f"h{i}" for i in range(len(p.y))]
    pst = pyemu.Pst.from_par_obs_names(names, obs)
    par = pst.parameter_data
    par["partrans"] = "none"
    par["parval1"] = initial
    par["parlbnd"], par["parubnd"] = p.map.bounds
    pst.observation_data.loc[obs, "obsval"] = p.y
    pst.observation_data.loc[obs, "weight"] = p.w
    (root / "pars.tpl").write_text(
        "ptf ~\n" + "".join(f"~{name:24}~\n" for name in names)
    )
    (root / "sim.ins").write_text("pif ~\n" + "".join(f"l1 !{name}!\n" for name in obs))
    pst.model_input_data = pd.DataFrame(
        [["pars.tpl", "pars.dat"]], columns=["pest_file", "model_file"]
    )
    pst.model_output_data = pd.DataFrame(
        [["sim.ins", "sim.dat"]], columns=["pest_file", "model_file"]
    )
    pst.model_command = ["sh run.sh"]
    prior, targets = draws(p, n) if ensembles is None else ensembles
    pd.DataFrame(prior, columns=names).to_csv(
        root / "prior.csv", index_label="real_name"
    )
    pd.DataFrame(targets, columns=obs).to_csv(
        root / "noise.csv", index_label="real_name"
    )
    weights = (
        taper(cdist(p.xy, p.map.positions) / 20.0)
        if localisation is None
        else localisation
    )
    if weights.max(axis=0).min() <= 0 or weights.max(axis=1).min() <= 0:
        raise ValueError("Disconnected localisation")
    pyemu.Matrix(x=weights, row_names=obs, col_names=names).to_binary(
        str(root / "local.jcb")
    )
    pst.pestpp_options.update(
        ies_par_en="prior.csv",
        ies_obs_en="noise.csv",
        ies_num_reals=n,
        ies_include_base=False,
        ies_lambda_mults=1.0,
        lambda_scale_fac=1.0,
        ies_subset_size=n,
        ies_bad_phi=1.0e30,
        ies_initial_lambda=1.0,
        ies_num_threads=1,
        ies_localizer="local.jcb",
        ies_localization_type="local_analysis",
        ies_localize_how="parameters",
    )
    if options is not None:
        pst.pestpp_options.update(options)
    pst.control_data.noptmax = steps
    pst.write(str(root / "case.pst"), version=2)
    for name in ["request", "reply"]:
        os.mkfifo(root / name)
    (root / "run.sh").write_text(
        'echo go >request\nread status <reply\ntest "$status" = ok\n'
    )
    return names


def simulate(p, root, seconds, n, *, transform=None):
    fd = os.open(root / "request", os.O_RDWR | os.O_NONBLOCK)
    rows, xs, preds, ends = [], [], [], []
    start = perf_counter()
    with (root / "run.log").open("w") as log:
        proc = subprocess.Popen(
            ["pestpp-ies", "case.pst"],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                if perf_counter() - start >= seconds:
                    break
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                if os.read(fd, 1024).strip() != b"go":
                    raise RuntimeError("Unexpected IES request")
                if rows and len(rows) % n == 0:
                    elapsed = perf_counter() - start
                    ends.append(elapsed)
                    print("ies", len(rows), elapsed, flush=True)
                    if elapsed + max(np.diff([0.0] + ends)) > seconds:
                        break
                proc.send_signal(signal.SIGSTOP)
                try:
                    x = np.loadtxt(root / "pars.dat")
                    p.evaluate(x, gradient=False)
                finally:
                    proc.send_signal(signal.SIGCONT)
                output = p.pred[p.train] if transform is None else transform(p.pred)
                np.savetxt(root / "sim.dat", output)
                xs.append(x)
                preds.append(p.pred)
                rows.append(
                    dict(
                        **p.stats,
                        wall=perf_counter() - start,
                        numerical=p.flow.seconds,
                        peak_mib=peak_mib(),
                        **p.flow.counts,
                    )
                )
                with (root / "reply").open("w") as reply:
                    reply.write("ok\n")
            else:
                if proc.returncode:
                    raise RuntimeError("PEST++ did not exit cleanly")
                ends.append(perf_counter() - start)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            os.close(fd)
    return pd.DataFrame(rows), np.array(xs), np.array(preds), ends


def run(kind="original", n=16, steps=12, seconds=900.0):
    p = Problem(kind)
    stem = kind + "_ies"
    with TemporaryDirectory() as d:
        root = Path(d)
        try:
            names = prepare(p, root, n, steps)
            frame, xs, preds, ends = simulate(p, root, seconds, n)
            import shutil

            backup = OUT.parent / "outputs" / stem
            backup.mkdir(exist_ok=True, parents=True)
            for f in root.glob("case.*.csv"):
                shutil.copy(f, backup)
            shutil.copy(root / "run.log", backup)
            np.savez(backup / "raw.npz", x=xs, pred=preds, ends=ends)
            frame.to_csv(backup / "rows.csv", index=False)
            phi = pd.read_csv(root / "case.phi.actual.csv")
            frame["child_peak_mib"] = (
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
            )
            frame.to_csv(OUT / f"{stem}.csv", index=False)
            # Use the actual PEST-accepted members, including carried-over realisations.
            indices, records = [], []
            for row in phi.itertuples():
                runs, it = int(row.total_runs), int(row.iteration)
                if runs > len(ends) * n:
                    continue
                pars = pd.read_csv(root / f"case.{it}.par.csv", index_col=0)[
                    names
                ].to_numpy()
                dist = cdist(pars, xs[:runs], metric="chebyshev")
                match = np.argmin(dist, axis=1)
                if dist.min(axis=1).max() > 1.0e-5 or len(match) != n or runs % n:
                    raise ValueError(
                        ("Unmatched IES ensemble", runs, it, dist.min(axis=1).max())
                    )
                indices.append(match)
                records.append(
                    {
                        "step": it,
                        "runs": runs,
                        "wall": ends[runs // n - 1],
                        "numerical": frame.numerical.iloc[runs - 1],
                    }
                )
            pd.DataFrame(records).to_csv(OUT / f"{stem}_accepted.csv", index=False)
            np.savez_compressed(OUT / f"{stem}.npz", x=xs, pred=preds, indices=indices)
            print(records, flush=True)
        except Exception:
            if (root / "run.log").exists():
                print((root / "run.log").read_text()[-3500:])
            raise
        finally:
            p.flow.close()


if __name__ == "__main__":
    run()
