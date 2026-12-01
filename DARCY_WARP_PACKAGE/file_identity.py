# SPDX-License-Identifier: AGPL-3.0-or-later
"""Streaming file identities shared by the runner and independent verification."""

from hashlib import sha256
from pathlib import Path


def update_digest(*, stream, digest, size=None):
    """Hash a byte range from the current position, with bounded memory.

    :param stream: Open binary input.
    :param digest: Running hash object.
    :param size: Exact byte count, or None through end of file.
    :return: None.
    """
    while size is None or size > 0:
        block = stream.read(1024 * 1024 if size is None else min(size, 1024 * 1024))
        if not block:
            if size is not None:
                raise ValueError("Missing bytes in committed file prefix")
            break
        digest.update(block)
        if size is not None:
            size -= len(block)


def stream_sha256(*, stream):
    """Hash all remaining bytes using Python 3.10-compatible operations.

    :param stream: Binary stream positioned at the desired start.
    :return: SHA-256 hexadecimal digest.
    """
    digest = sha256()
    update_digest(stream=stream, digest=digest)
    return digest.hexdigest()


def distinct_paths(**roles):
    """Reject aliases among all inputs and destinations before any write.

    :param roles: Named filesystem paths, optionally None.
    :return: None.
    """
    paths = {}
    files = {}
    for role, value in roles.items():
        if value is None:
            continue
        path = Path(value).expanduser().resolve()
        other = paths.get(path)
        if path.exists():
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            other = files.get(key, other)
            files[key] = role
        if other is not None:
            raise ValueError(f"{role} and {other} must use separate files")
        paths[path] = role


def verify_history(*, path, report):
    """Confirm an accepted head history against its original report.

    :param path: Original or restored complete head file.
    :param report: Completed run report or historical record.
    :return: Verification scope for the comparison receipt.
    """
    expected = report.get("head_history")
    if expected is None:
        return "historical: dimensions and model times only"
    if path.stat().st_size != expected["bytes"]:
        raise ValueError("Candidate head history size differs from the completed report")
    with path.open("rb") as stream:
        if stream_sha256(stream=stream) != expected["sha256"]:
            raise ValueError("Candidate head history digest differs from the completed report")
    return "SHA-256 verified against completed run report"

