"""msgpack frames with ndarray payloads."""
from __future__ import annotations

import numpy as np
import msgpack


def _default(value):
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__ndarray__": True,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "data": array.tobytes(),
        }
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot pack {type(value).__name__}")


def _restore(value):
    if isinstance(value, dict) and value.get("__ndarray__") is True:
        array = np.frombuffer(value["data"], dtype=np.dtype(value["dtype"]))
        return array.reshape(value["shape"]).copy()
    if isinstance(value, list):
        return [_restore(item) for item in value]
    if isinstance(value, dict):
        return {key: _restore(item) for key, item in value.items()}
    return value


def pack(value) -> bytes:
    return msgpack.packb(value, default=_default, use_bin_type=True)


def unpack(payload: bytes):
    return _restore(msgpack.unpackb(payload, raw=False))
