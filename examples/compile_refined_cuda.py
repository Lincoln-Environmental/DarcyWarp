# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the refinement kernels without requiring a CUDA device or driver."""

import argparse
import json
import re
import subprocess
from tempfile import TemporaryDirectory

import warp as wp

from DARCY_WARP_PACKAGE import (
    _heat,
    _heat_geometry,
    _heat_krylov,
    refined_particles,
    resident_series,
)
from DARCY_WARP_PACKAGE.physics import (
    lak,
    sfr2_eight_point,
    sfr2_routing,
    sfr2_wave_routing,
    sfr_kernels,
    uzf,
)
from DARCY_WARP_PACKAGE.solvers import (
    local_krylov,
    local_linear,
    local_step,
    refined_flux,
    resident_limiter,
    resident_transport,
    sfr2_groundwater,
    transport_faces,
)


def check(arch=80, ptxas="ptxas", *, sfr2_only=False):
    modules = (
        refined_particles,
        resident_series,
        resident_transport,
        resident_limiter,
        refined_flux,
        sfr_kernels,
        lak,
        uzf,
        sfr2_eight_point,
        sfr2_routing,
        sfr2_wave_routing,
        sfr2_groundwater,
        local_step,
        local_linear,
        transport_faces,
        local_krylov,
        _heat_krylov,
        _heat_geometry,
        _heat,
    )
    if sfr2_only:
        modules = (
            lak,
            uzf,
            sfr2_eight_point,
            sfr2_routing,
            sfr2_wave_routing,
            sfr2_groundwater,
            local_krylov,
            local_step,
            local_linear,
            transport_faces,
        )
    wp.init()
    report = {}
    resources = {}
    with TemporaryDirectory() as folder:
        for module in modules:
            paths = wp.compile_aot_module(module, arch=arch, module_dir=folder, use_ptx=True)
            sizes = []
            for path in paths:
                if path.suffix != ".ptx":
                    continue
                cubin = path.with_suffix(".cubin")
                proc = subprocess.run(
                    [ptxas, f"-arch=sm_{arch}", "-v", str(path), "-o", str(cubin)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                print(proc.stderr, end="")
                if sfr2_only:
                    for line in proc.stderr.split("Function properties for ")[1:]:
                        name = line.splitlines()[0].strip()
                        if "_cuda_kernel_forward" not in name:
                            continue
                        spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
                        registers = re.search(r"Used (\d+) registers", line)
                        if spills and registers:
                            resources[name] = {
                                "registers": int(registers[1]),
                                "spill_stores": int(spills[1]),
                                "spill_loads": int(spills[2]),
                            }

                sizes.append(cubin.stat().st_size)
            if not sizes or not all(sizes):
                raise RuntimeError(f"Missing compiled image for {module.__name__}")
            report[module.__name__] = sum(sizes)
            print(module.__name__, sum(sizes), "bytes", flush=True)
    results = {
        "architecture": f"sm_{arch}",
        "warp": wp.__version__,
        "cubin_bytes": report,
    }
    if resources:
        results["ptxas"] = resources
    return results


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=int, default=80)
    p.add_argument("--ptxas", default="ptxas")
    p.add_argument("--sfr2-only", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = check(args.arch, args.ptxas, sfr2_only=args.sfr2_only)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
