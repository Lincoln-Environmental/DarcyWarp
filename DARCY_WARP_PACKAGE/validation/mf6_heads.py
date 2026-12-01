# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare completed, double-precision MF6 head records while simulations are running."""

from argparse import ArgumentParser
from pathlib import Path
import csv
from contextlib import closing
import json
import sqlite3
import hashlib
from DARCY_WARP_PACKAGE.file_identity import distinct_paths, verify_history

from DARCY_WARP_PACKAGE.mf6_setup import resolved_path
from DARCY_WARP_PACKAGE.validation._provenance import atomic_text, identity, json_digest, receipt, write_record

import numpy as np

from DARCY_WARP_PACKAGE.mf6_checkpoint import HEAD_HEADER


def dry_geometry(*, setup, include_active=False):
    """Read convertible cells and interfaces without loading solver work arrays.

    :param setup: Compiled physical model.
    :param include_active: Include structured active-cell coverage for strict comparisons.
    :return: Structured cell types and layer interfaces.
    """
    from DARCY_WARP_PACKAGE.mf6_setup import _SetupValues

    with closing(
        sqlite3.connect(resolved_path(path=setup).as_uri() + "?mode=ro", uri=True)
    ) as database:
        fields = json.loads(
            database.execute("SELECT metadata FROM setup").fetchone()[0]
        )["arrays"]
        values = _SetupValues(database=database)
        fields_read = (values.read(digest=fields["cell_type"]), values.read(digest=fields["interfaces"]))
        return (*fields_read, values.read(digest=fields["active"])) if include_active else fields_read


def compare_record(*, native, candidate, shape, metres_per_unit, geometry=None, digests=None):
    """Compare all layers using only a pair of horizontal fields in memory.

    :param digests: Optional pair of SHA-256 objects updated with the exact compared bytes.
    :param geometry: Optional cell types and interfaces for wet/dry comparisons.
    :param native: Native binary stream at a completed timestep.
    :param candidate: DarcyWarp binary stream at the same timestep.
    :param shape: Structured layer, row and column counts.
    :param metres_per_unit: Metres per native head unit.
    :return: Timestamp, compared cell count, unmatched sentinels and errors in SI.
    """
    layers, rows, columns = shape
    squares = maximum = 0.0
    compared = unmatched = unmatched_active = 0
    wet_squares = wet_max = mismatch_thickness = 0.0
    wet_count = mismatches = 0
    stamp = None
    for layer in range(1, layers + 1):
        fields = []
        for side, stream in enumerate((native, candidate)):
            header = stream.read(HEAD_HEADER.size)
            step, period, pertim, totim, text, cols, nrow, index = HEAD_HEADER.unpack(header)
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
            field = np.fromfile(stream, dtype="<f8", count=rows * columns)
            if digests is not None:
                digests[side].update(header)
                digests[side].update(field)
            fields.append(field)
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
        active = geometry[2][layer-1].ravel() if geometry is not None and len(geometry) == 3 else True
        unmatched_active += int(np.count_nonzero((valid_left != valid_right) & active))
        valid = valid_left & valid_right & active
        change = (left[valid] - right[valid]) * metres_per_unit
        compared += change.size
        squares += float(np.dot(change, change))
        maximum = max(maximum, float(np.max(abs(change), initial=0.0)))
        if geometry is not None:
            types, interfaces = geometry[:2]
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
        unmatched_sentinels=unmatched, unmatched_active_sentinels=unmatched_active,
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


def _verified_prefix(*, stream, previous, current, digests, record_size):
    """Validate consumed bytes after a history grows or its metadata changes.

    :param stream: Open history.
    :param previous: File identity when the records were last compared.
    :param current: Current file identity.
    :param digests: One SHA-256 per complete record.
    :param record_size: Byte count per timestep.
    :return: Whether the previously compared records can be retained.
    """
    if previous == current:
        return True
    if (any(previous.get(key) != current[key] for key in ("path", "device", "inode"))
            or current["size"] < previous["size"]):
        return False
    stream.seek(0)
    for expected in digests:
        digest = hashlib.sha256()
        remaining = record_size
        while remaining:
            block = stream.read(min(remaining, 1024 * 1024))
            if not block:
                return False
            digest.update(block)
            remaining -= len(block)
        if digest.hexdigest() != expected:
            return False
    return True


def append_completed(
    *, native_path, candidate_path, csv_path, shape, metres_per_unit, setup=None, run_report=None
):
    """Append newly completed paired timesteps to the campaign comparison log.

    :param native_path: Native MF6 head history.
    :param setup: Optional prepared model to assess wet/dry agreement.
    :param candidate_path: DarcyWarp head history, possibly still growing.
    :param run_report: Original run report for an explicitly restored candidate history.
    :param csv_path: Result file dedicated to this pair of runs.
    :param shape: Structured grid shape.
    :param metres_per_unit: Conversion from native head units.
    :return: Total completed pairs.
    """
    native_path = resolved_path(path=native_path)
    candidate_path = resolved_path(path=candidate_path)
    csv_path = resolved_path(path=csv_path)
    receipt_path = csv_path.with_name(csv_path.name + ".provenance.json")
    if len(shape) != 3 or min(shape) <= 0 or not np.isfinite(metres_per_unit) or metres_per_unit <= 0:
        raise ValueError("Expected a positive structured shape and length conversion")
    report_path = (candidate_path.parent / "darcywarp_report.json" if run_report is None
                   else resolved_path(path=run_report))
    if run_report is not None and not report_path.is_file():
        raise FileNotFoundError(report_path)
    distinct_paths(native=native_path, candidate=candidate_path, setup=setup, report=report_path,
                   csv=csv_path, receipt=receipt_path)
    options = dict(version=4, shape=list(shape), metres_per_unit=metres_per_unit,
                   geometry=identity(path=setup) if setup is not None else None,
                   report=identity(path=report_path) if report_path.is_file() else None)
    saved = receipt(path=receipt_path)
    records = saved.get("records", [])
    size = shape[0] * (HEAD_HEADER.size + 8 * shape[1] * shape[2])
    with native_path.open("rb") as native, candidate_path.open("rb") as candidate:
        streams = (native, candidate)
        revisions = [identity(path=path, stream=stream) for path, stream in
                     zip((native_path, candidate_path), streams, strict=True)]
        end = min(item["size"] for item in revisions) // size
        if (saved.get("options") != options or saved.get("digest") != json_digest(value=records)
                or len(records) > end or not all(
                    _verified_prefix(stream=stream, previous=old, current=new,
                                     digests=[row["hashes"][side] for row in records], record_size=size)
                    for side, (stream, old, new) in enumerate(zip(
                        streams, saved["histories"], revisions, strict=True)))):
            records = []
        count = len(records)
        for stream in streams:
            stream.seek(count * size)
        geometry = dry_geometry(setup=setup, include_active=True) if setup is not None and count < end else None
        for _ in range(count, end):
            digests = (hashlib.sha256(), hashlib.sha256())
            row = compare_record(geometry=geometry, native=native, candidate=candidate,
                                 shape=shape, metres_per_unit=metres_per_unit, digests=digests)
            records.append(dict(result=row, hashes=[digest.hexdigest() for digest in digests]))
        for side, (path, old, stream) in enumerate(zip((native_path, candidate_path), revisions, streams, strict=True)):
            now = identity(path=path)
            if not _verified_prefix(stream=stream, previous=old, current=now,
                                    digests=[row["hashes"][side] for row in records],
                                    record_size=size):
                raise ValueError("Head history changed during comparison")
        if setup is not None and identity(path=setup) != options["geometry"]:
            raise ValueError("Prepared geometry changed during comparison")
        report_now = identity(path=report_path) if report_path.is_file() else None
        if report_now != options["report"]:
            raise ValueError("Candidate report changed during comparison")
    scope = saved.get("origin_verification", "historical: dimensions and model times only")
    if options["report"] is not None and (saved.get("options") != options or count < end
                                             or saved.get("histories") != revisions):
        report = json.loads(report_path.read_bytes())
        scope = verify_history(path=candidate_path, report=report)
        accepted = {(row["kper"], row["kstp"]): (number, row["totim"])
                    for number, row in enumerate(report["steps"]) if row.get("converged")}
        last = -1
        for record in records:
            row = record["result"]
            match = accepted.get((row["kper"], row["kstp"]))
            if (match is None or match[0] <= last
                    or not np.isclose(row["totim"], match[1], rtol=1e-12, atol=1e-10)):
                raise ValueError("Compared head records differ from the accepted run report sequence")
            last = match[0]
        if identity(path=report_path) != options["report"]:
            raise ValueError("Candidate report changed during comparison")
    # The receipt is the source of truth. Recreate even a damaged CSV from it.
    write_record(path=receipt_path, data=dict(options=options, histories=revisions,
                                              records=records, digest=json_digest(value=records), origin_verification=scope))
    with atomic_text(path=csv_path) as output:
        if records:
            writer = csv.DictWriter(output, fieldnames=list(records[0]["result"]))
            writer.writeheader()
            writer.writerows(record["result"] for record in records)
    return end


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--shape", nargs=3, type=int, required=True)
    parser.add_argument("--metres-per-unit", type=float, required=True)
    parser.add_argument("--setup", type=Path, help="Prepared geometry for wet/dry checks")
    parser.add_argument("--run-report", type=Path, help="Original report for a restored candidate")
    args = parser.parse_args()
    matched = append_completed(
            native_path=args.native,
            candidate_path=args.candidate,
            csv_path=args.comparison,
            shape=args.shape,
            metres_per_unit=args.metres_per_unit,
            setup=args.setup, run_report=args.run_report,
        )
    if not matched:
        parser.exit(1, "No matched complete head records.\n")
    print(matched)
