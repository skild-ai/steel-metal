# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal DLPack producer/consumer in pure Python (ctypes).

Metal convention (verified against MLX 0.32): a DLTensor with device type
kDLMetal (8) carries the id<MTLBuffer> in `data` and the offset of element 0
in `byte_offset`. It is not a CPU address.
"""

from __future__ import annotations

import ctypes
import threading

KDL_CPU = 1
KDL_METAL = 8
KDL_FLOAT = 2


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_Deleter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _Deleter)]


class DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", _Deleter),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", DLTensor),
    ]


_api = ctypes.pythonapi
_api.PyCapsule_New.restype = ctypes.py_object
_api.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_api.PyCapsule_GetPointer.restype = ctypes.c_void_p
_api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_api.PyCapsule_IsValid.restype = ctypes.c_int
_api.PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_api.PyCapsule_GetName.restype = ctypes.c_char_p
_api.PyCapsule_GetName.argtypes = [ctypes.py_object]
# The destructor receives a borrowed PyObject*; read it through c_void_p-based helpers.
_GetPointerRaw = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(("PyCapsule_GetPointer", _api))
_IsValidRaw = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(("PyCapsule_IsValid", _api))

# Exported tensors that a consumer has not released yet: address -> keepalive.
_live: dict[int, tuple] = {}
_lock = threading.Lock()


def _release(address: int) -> None:
    with _lock:
        _live.pop(address, None)


@_Deleter
def _deleter(address):  # called by the consumer (or by our capsule destructor)
    _release(address)


@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _capsule_destructor(capsule):
    # Per the DLPack protocol, a capsule still carrying its original name was
    # never consumed, so the producer releases it.
    for name in (b"dltensor", b"dltensor_versioned"):
        if _IsValidRaw(capsule, name):
            _release(_GetPointerRaw(capsule, name))
            return


def export_capsule(*, data: int, device: tuple[int, int], shape: tuple[int, ...],
                   byte_offset: int = 0, owner: object, versioned: bool, read_only: bool = False):
    """Build a DLPack capsule over float32 C-contiguous memory kept alive by `owner`."""
    ndim = len(shape)
    shape_arr = (ctypes.c_int64 * max(ndim, 1))(*shape)
    strides = []
    step = 1
    for extent in reversed(shape):
        strides.insert(0, step)
        step *= extent
    strides_arr = (ctypes.c_int64 * max(ndim, 1))(*strides)
    tensor = DLTensor(data=data, device=DLDevice(*device), ndim=ndim,
                      dtype=DLDataType(KDL_FLOAT, 32, 1), shape=shape_arr,
                      strides=strides_arr, byte_offset=byte_offset)
    if versioned:
        managed = DLManagedTensorVersioned(version=DLPackVersion(1, 0), manager_ctx=None,
                                           deleter=_deleter, flags=1 if read_only else 0,
                                           dl_tensor=tensor)
        name = b"dltensor_versioned"
    else:
        managed = DLManagedTensor(dl_tensor=tensor, manager_ctx=None, deleter=_deleter)
        name = b"dltensor"
    address = ctypes.addressof(managed)
    with _lock:
        _live[address] = (managed, shape_arr, strides_arr, owner)
    return _api.PyCapsule_New(address, name, ctypes.cast(_capsule_destructor, ctypes.c_void_p))


def live_exports() -> int:
    """Exported tensors not yet released by their consumers (for tests)."""
    with _lock:
        return len(_live)


def metal_span(array) -> tuple[int, int, tuple[int, ...], tuple[int, ...] | None]:
    """Read (mtl_buffer, byte_offset, shape, strides) of an evaluated Metal DLPack producer
    such as an mlx.core.array, without taking ownership. The caller keeps `array` alive."""
    device = tuple(array.__dlpack_device__())
    if device[0] != KDL_METAL:
        raise ValueError(f"expected a Metal DLPack array, got device {device}")
    capsule = array.__dlpack__()
    name = _api.PyCapsule_GetName(capsule)
    pointer = _api.PyCapsule_GetPointer(capsule, name)
    if name == b"dltensor_versioned":
        tensor = DLManagedTensorVersioned.from_address(pointer).dl_tensor
    else:
        tensor = DLManagedTensor.from_address(pointer).dl_tensor
    if (tensor.dtype.code, tensor.dtype.bits, tensor.dtype.lanes) != (KDL_FLOAT, 32, 1):
        raise ValueError("expected float32")
    shape = tuple(tensor.shape[i] for i in range(tensor.ndim))
    strides = tuple(tensor.strides[i] for i in range(tensor.ndim)) if tensor.strides else None
    result = (tensor.data, tensor.byte_offset, shape, strides)
    del capsule  # unconsumed: its destructor returns the reference to the producer
    return result
