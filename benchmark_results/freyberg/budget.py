"""Linux CPU-budgeted serial PEST++ IES with a persistent MF6 driver."""

import json
import os
import resource
import select
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import MONTHS
from freyberg.ies import prepare

N = 100
LIMIT = 100
CAP = 200


def cpu(proc=None):
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    total = time.process_time() + child.ru_utime + child.ru_stime
    if proc is not None:
        stat = Path(f"/proc/{proc.pid}/stat").read_text().split()
        total += sum(map(int, stat[13:17])) / os.sysconf("SC_CLK_TCK")
    return total


def run(
    p,
    localized=False,
    *,
    members=N,
    limit=LIMIT,
    cap=CAP,
    driver=None,
    design=None,
    observations=None,
):
    root = Path(f"big{p}" if driver is None else f"dw{members}_{p}")
    d = prepare(
        p,
        root,
        members,
        limit,
        "sh run.sh",
        localized=localized,
        design=design,
        observations=observations,
    )
    d.folder = root
    ix = d.select(p)
    tdis = root / "freyberg6.tdis"
    lines = tdis.read_text().replace("NPER  25", "NPER  7").splitlines()
    del lines[lines.index("BEGIN PERIODDATA") + 8 : lines.index("END PERIODDATA")]
    tdis.write_text("\n".join(lines) + "\n")
    for name in ["request", "reply"]:
        os.mkfifo(root / name)
    (root / "run.sh").write_text(
        'echo go >request\nread status <reply\ntest "$status" = ok\n'
    )
    fd = os.open(root / "request", os.O_RDWR | os.O_NONBLOCK)
    start = cpu()
    wall = time.monotonic()
    runs = 0
    times = []
    reason = "PEST termination"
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
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                if os.read(fd, 1024).strip() != b"go":
                    raise RuntimeError("Unexpected PEST request")
                elapsed = cpu(proc) - start + (driver.credit if driver else 0)
                if elapsed >= cap:
                    reason = "CPU limit"
                    break
                if runs and runs % members == 0:
                    times.append(elapsed)
                    print(p, runs, elapsed, flush=True)
                    if elapsed + max(np.diff([0] + times)) > cap:
                        reason = "next ensemble exceeds estimate"
                        break
                # The serial PEST manager busy-polls sh. Sleep it during MF6.
                proc.send_signal(signal.SIGSTOP)
                try:
                    z = np.loadtxt(root / "pars.dat")
                    sim = driver(z, runs) if driver else d.forward(z, periods=7)
                finally:
                    proc.send_signal(signal.SIGCONT)
                np.savetxt(root / "sim.dat", sim[MONTHS][:, ix].ravel())
                runs += 1
                with (root / "reply").open("w") as reply:
                    reply.write("ok\n")
            else:
                if proc.returncode or runs % members:
                    raise RuntimeError(f"Check {root}/run.log")
                elapsed = cpu() - start + (driver.credit if driver else 0)
                if elapsed <= cap:
                    times.append(elapsed)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            os.close(fd)
    phi = pd.read_csv(root / "case.phi.actual.csv")
    eligible = phi[phi.total_runs <= len(times) * members]
    if eligible.empty:
        raise RuntimeError("Budget too small for an initial ensemble")
    it = int(eligible.iteration.iloc[-1])
    used = int(eligible.total_runs.iloc[-1])
    assert used % members == 0 and (root / f"case.{it}.par.csv").exists()
    info = {
        "p": p,
        "iteration": it,
        "used": used,
        "cpu": times[used // members - 1],
        "times": times,
        "runs": runs,
        "spent": cpu() - start + (driver.credit if driver else 0),
        "wall": time.monotonic() - wall,
        "reason": reason,
    }
    (root / "budget.json").write_text(json.dumps(info))
    print(info, flush=True)


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
