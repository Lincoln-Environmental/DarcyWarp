# SPDX-License-Identifier: AGPL-3.0-or-later
"""File identity and atomic publication for independent MF6 verification."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from DARCY_WARP_PACKAGE.mf6_setup import resolved_path


def identity(*, path, stream=None):
    """Identify a file and its revision, including same-size rewrites.

    :param path: File selected by the caller.
    :param stream: Optional already-open file to identify.
    :return: JSON-compatible filesystem identity.
    """
    path = resolved_path(path=path)
    stat = path.stat() if stream is None else os.fstat(stream.fileno())
    return dict(path=str(path), device=stat.st_dev, inode=stat.st_ino,
                size=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def json_digest(*, value):
    """Hash a JSON document independently of formatting.

    :param value: JSON-compatible value.
    :return: Hexadecimal SHA-256.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def receipt(*, path):
    """Read a published cache, treating incomplete or obsolete files as misses.

    :param path: Receipt location.
    :return: Decoded mapping or an empty mapping.
    """
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, UnicodeDecodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@contextmanager
def atomic_text(*, path):
    """Stage a complete file in the destination filesystem before publication.

    :param path: Destination path.
    :return: Context manager yielding a writable text stream.
    """
    path = resolved_path(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            delete=False, suffix=".pending") as stream:
        staging = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def write_record(*, path, data):
    """Atomically publish a verification receipt.

    :param path: Destination.
    :param data: JSON-compatible receipt.
    :return: None.
    """
    with atomic_text(path=path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")

