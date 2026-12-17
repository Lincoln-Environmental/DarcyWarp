# SPDX-License-Identifier: AGPL-3.0-only
"""Checkpoint accepted states only. No pickle or object arrays."""

import os
import tempfile
from dataclasses import fields, is_dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ..physics.sfr import SFRNetwork


def fingerprint(*objects):
    digest = sha256(b"integrated-hydrology-v1")

    def add(x):
        digest.update(type(x).__name__.encode() + b":")
        if isinstance(x, SFRNetwork):
            add(x.fingerprint)
        elif is_dataclass(x):
            for field in fields(x):
                add(field.name)
                add(getattr(x, field.name))
        elif isinstance(x, (list, tuple)):
            add(len(x))
            for item in x:
                add(item)
        elif isinstance(x, np.ndarray):
            if x.dtype.hasobject:
                raise ValueError("object array in configuration")
            digest.update(str((x.dtype, x.shape)).encode() + x.tobytes())
        elif x is None or isinstance(x, (datetime, float, int, str, np.generic)):
            digest.update(repr(x).encode())
        else:
            raise TypeError(f"unsupported checkpoint input {type(x)}")
        digest.update(b";")

    add(objects)
    return digest.hexdigest()


def write(path, signature, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = BytesIO()
    np.savez_compressed(data, signature=signature, **state)
    payload = data.getvalue()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(sha256(payload).digest())
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def read(path, signature, template):
    raw = Path(path).read_bytes()
    if sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError("corrupt integrated checkpoint")
    with np.load(BytesIO(raw[32:]), allow_pickle=False) as data:
        if set(data.files) != set(template) | {"signature"} or str(data["signature"]) != signature:
            raise ValueError("incompatible grid, parameters, forcing or checkpoint schema")
        state = {}
        for key, prototype in template.items():
            value = data[key]
            if (
                value.shape != prototype.shape
                or value.dtype != prototype.dtype
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid checkpoint value {key}")
            state[key] = value
        return state
