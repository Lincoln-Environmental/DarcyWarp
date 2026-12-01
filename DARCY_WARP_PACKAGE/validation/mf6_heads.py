# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare completed, double-precision MF6 head records while simulations are running."""

from argparse import ArgumentParser
from pathlib import Path
import csv
from contextlib import closing
import json
import sqlite3
import os

import numpy as np

from DARCY_WARP_PACKAGE.mf6_checkpoint import HEAD_HEADER


def dry_geometry(*, setup):
    """Read convertible cells and interfaces without loading solver work arrays.

    :param setup: Compiled physical model.
    :return: Structured cell types and layer interfaces.
    """
    from DARCY_WARP_PACKAGE.mf6_setup import _SetupValues

    with closing(
        sqlite3.connect(setup.resolve().as_uri() + "?mode=ro", uri=True)
    ) as database:
        fields = json.loads(
            database.execute("SELECT metadata FROM setup").fetchone()[0]
        )["arrays"]
        values = _SetupValues(database=database)
        return values.read(digest=fields["cell_type"]), values.read(
            digest=fields["interfaces"]
        )


def compare_record(*, native, candidate, shape, metres_per_unit, geometry=None):
    """Compare all layers using only a pair of horizontal fields in memory.

    :param geometry: Optional cell types and interfaces for wet/dry comparisons.
    :param native: Native binary stream at a completed timestep.
    :param candidate: DarcyWarp binary stream at the same timestep.
    :param shape: Structured layer, row and column counts.
    :param metres_per_unit: Metres per native head unit.
    :return: Timestamp, compared cell count, unmatched sentinels and errors in SI.
    """
    layers, rows, columns = shape
    squares = maximum = 0.0
    compared = unmatched = 0
    wet_squares = wet_max = mismatch_thickness = 0.0
    wet_count = mismatches = 0
    stamp = None
    for layer in range(1, layers + 1):
        fields = []
        for stream in (native, candidate):
            step, period, pertim, totim, text, cols, nrow, index = HEAD_HEADER.unpack(
                stream.read(HEAD_HEADER.size)
            )
            if (index, nrow, cols) != (layer, rows, columns) or text.strip() != b"HEAD":
                raise ValueError(
                    "Head layout or record text differs from the requested grid"
                )
            if stamp is None:
                stamp = step, period, pertim, totim
            if (step, period) != stamp[:2] or not np.allclose(
                (pertim, totim), stamp[2:], atol=1.0e-10, rtol=1.0e-12
            ):
                raise ValueError("Head records cover different model times")
            fields.append(np.fromfile(stream, dtype="<f8", count=rows * columns))
        left, right = fields
        if (
            left.size != rows * columns
            or right.size != left.size
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise ValueError("Incomplete or nonfinite head field")
        valid_left = np.abs(left) < 1.0e20
        valid_right = np.abs(right) < 1.0e20
        unmatched += int(np.count_nonzero(valid_left != valid_right))
        valid = valid_left & valid_right
        change = (left[valid] - right[valid]) * metres_per_unit
        compared += change.size
        squares += float(np.dot(change, change))
        maximum = max(maximum, float(np.max(abs(change), initial=0.0)))
        if geometry is not None:
            types, interfaces = geometry
            bottom = interfaces[layer].ravel()[valid]
            top = interfaces[layer - 1].ravel()[valid]
            convertible = types[layer - 1].ravel()[valid] != 0
            left_head, right_head = left[valid], right[valid]
            dry_left = convertible & (left_head <= bottom)
            dry_right = convertible & (right_head <= bottom)
            wet = ~(dry_left | dry_right)
            wet_change = change[wet]
            wet_squares += float(np.dot(wet_change, wet_change))
            wet_count += wet_change.size
            wet_max = max(wet_max, float(np.max(abs(wet_change), initial=0.0)))
            different = dry_left != dry_right
            mismatches += int(np.count_nonzero(different))
            thickness = (
                np.minimum(
                    top[different],
                    np.maximum(left_head[different], right_head[different]),
                )
                - bottom[different]
            )
            mismatch_thickness = max(
                mismatch_thickness,
                float(np.max(thickness, initial=0.0)) * metres_per_unit,
            )
    if not compared:
        raise ValueError("No common numerical heads")
    result = dict(
        kstp=stamp[0],
        kper=stamp[1],
        totim=stamp[3],
        compared_cells=compared,
        unmatched_sentinels=unmatched,
        head_rms_m=(squares / compared) ** 0.5,
        head_max_m=maximum,
    )
    if geometry is not None:
        result.update(
            jointly_wet_cells=wet_count,
            wet_head_rms_m=(wet_squares / wet_count) ** 0.5 if wet_count else None,
            wet_head_max_m=wet_max if wet_count else None,
            wet_dry_disagreements=mismatches,
            max_disagreeing_saturated_thickness_m=mismatch_thickness,
        )
    return result


def append_completed(
    *, native_path, candidate_path, csv_path, shape, metres_per_unit, setup=None
):
    """Append newly completed paired timesteps to the campaign comparison log.

    :param native_path: Native MF6 head history.
    :param setup: Optional prepared model to assess wet/dry agreement.
    :param candidate_path: DarcyWarp head history, possibly still growing.
    :param csv_path: Result file dedicated to this pair of runs.
    :param shape: Structured grid shape.
    :param metres_per_unit: Conversion from native head units.
    :return: Total completed pairs.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    if csv_path.exists():
        with csv_path.open(newline="") as stream:
            count = sum(1 for row in csv.DictReader(stream))
    size = shape[0] * (HEAD_HEADER.size + 8 * shape[1] * shape[2])
    with native_path.open("rb") as native, candidate_path.open("rb") as candidate:
        end = (
            min(os.fstat(native.fileno()).st_size, os.fstat(candidate.fileno()).st_size)
            // size
        )
        if end < count:
            raise ValueError(
                "A head history was replaced or truncated after comparison"
            )
        native.seek(count * size)
        candidate.seek(count * size)
        geometry = (
            dry_geometry(setup=setup) if setup is not None and count < end else None
        )
        for index in range(count, end):
            row = compare_record(
                geometry=geometry,
                native=native,
                candidate=candidate,
                shape=shape,
                metres_per_unit=metres_per_unit,
            )
            with csv_path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if index == 0:
                    writer.writeheader()
                writer.writerow(row)
    return end


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--shape", nargs=3, type=int, required=True)
    parser.add_argument("--metres-per-unit", type=float, required=True)
    args = parser.parse_args()
    print(
        append_completed(
            native_path=args.native,
            candidate_path=args.candidate,
            csv_path=args.comparison,
            shape=args.shape,
            metres_per_unit=args.metres_per_unit,
        )
    )
