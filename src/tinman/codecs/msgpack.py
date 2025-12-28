"""MsgPack codec with NumPy array extension support.

This codec uses MessagePack for serialization with a custom extension type
for numpy arrays, providing efficient binary serialization of structured data.

The numpy extension (ext type 1) stores:
    - dtype string (ASCII)
    - shape tuple
    - raw array bytes

This allows efficient round-trip of numpy arrays while maintaining
compatibility with msgpack clients in other languages (JS, etc.).
"""

from __future__ import annotations

import struct
from collections.abc import Buffer
from dataclasses import fields, is_dataclass
from typing import Any, TypeVar

import msgpack

from ..oblog import Codec

# Extension type codes
EXT_NUMPY = 1

T = TypeVar("T")


def _encode_numpy(arr: "np.ndarray") -> bytes:
    """Encode numpy array to bytes for msgpack ext."""
    import numpy as np
    
    # Ensure contiguous C-order array
    arr = np.ascontiguousarray(arr)
    
    # Pack: dtype_len (1 byte), dtype_str, ndim (1 byte), shape, data
    dtype_str = arr.dtype.str.encode("ascii")
    dtype_len = len(dtype_str)
    ndim = arr.ndim
    
    # Format: [dtype_len:u8][dtype_str][ndim:u8][shape:ndim*u32][data]
    header = struct.pack("<B", dtype_len) + dtype_str
    header += struct.pack("<B", ndim)
    header += struct.pack(f"<{ndim}I", *arr.shape)  # u32 for each dim
    
    return header + arr.tobytes()


def _decode_numpy(data: bytes) -> "np.ndarray":
    """Decode numpy array from msgpack ext bytes."""
    import numpy as np
    
    offset = 0
    
    # Read dtype
    dtype_len = struct.unpack_from("<B", data, offset)[0]
    offset += 1
    dtype_str = data[offset:offset + dtype_len].decode("ascii")
    offset += dtype_len
    
    # Read shape
    ndim = struct.unpack_from("<B", data, offset)[0]
    offset += 1
    shape = struct.unpack_from(f"<{ndim}I", data, offset)
    offset += ndim * 4
    
    # Create array from remaining bytes
    arr = np.frombuffer(data, dtype=dtype_str, offset=offset)
    return arr.reshape(shape)


def _default_encoder(obj: Any) -> Any:
    """Default encoder for msgpack - handles numpy arrays and dataclasses."""
    import numpy as np
    
    if isinstance(obj, np.ndarray):
        return msgpack.ExtType(EXT_NUMPY, _encode_numpy(obj))
    
    if is_dataclass(obj) and not isinstance(obj, type):
        # Convert dataclass to dict
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    
    raise TypeError(f"Cannot serialize {type(obj).__name__}")


def _ext_hook(code: int, data: bytes) -> Any:
    """Decode msgpack extension types."""
    if code == EXT_NUMPY:
        return _decode_numpy(data)
    return msgpack.ExtType(code, data)


class MsgPackCodec(Codec[T]):
    """MsgPack codec with numpy array extension support.
    
    Serializes Python objects using MessagePack with special handling for:
    - numpy arrays (via extension type 1)
    - dataclasses (converted to dicts)
    
    This codec is ideal for structured data containing numpy arrays,
    like point clouds or sensor readings.
    
    Example:
        >>> from dataclasses import dataclass
        >>> import numpy as np
        >>> from tinman.codecs import MsgPackCodec
        >>> 
        >>> @dataclass
        ... class PointCloud:
        ...     points: np.ndarray
        ...     intensity: np.ndarray
        ...     seq: int
        >>> 
        >>> codec = MsgPackCodec[PointCloud]()
        >>> cloud = PointCloud(
        ...     points=np.random.randn(100, 3).astype(np.float32),
        ...     intensity=np.random.rand(100).astype(np.float32),
        ...     seq=42
        ... )
        >>> data = codec.encode(cloud)
        >>> decoded = codec.decode(data)  # Returns dict
    
    Note:
        On decode, dataclasses are returned as dicts (not reconstructed).
        If you need the original type, use MsgPackDataclassCodec instead.
    """
    
    def __init__(self, use_bin_type: bool = True):
        """Initialize codec.
        
        Args:
            use_bin_type: Use msgpack bin type for bytes (recommended).
        """
        self._use_bin_type = use_bin_type
    
    def encode(self, item: T) -> bytes:
        """Encode object to msgpack bytes."""
        return msgpack.packb(
            item,
            default=_default_encoder,
            use_bin_type=self._use_bin_type,
        )
    
    def decode(self, data: Buffer) -> Any:
        """Decode msgpack bytes to object.
        
        Note: Dataclasses are decoded as dicts. Arrays are decoded as numpy.
        """
        # Convert Buffer to bytes if needed
        if isinstance(data, memoryview):
            data = bytes(data)
        return msgpack.unpackb(
            data,
            ext_hook=_ext_hook,
            raw=False,  # Decode strings as str, not bytes
        )


class MsgPackDataclassCodec(Codec[T]):
    """MsgPack codec that reconstructs dataclasses on decode.
    
    Like MsgPackCodec but reconstructs the original dataclass type
    instead of returning a dict.
    
    Example:
        >>> @dataclass
        ... class PointCloud:
        ...     points: np.ndarray
        ...     seq: int
        >>> 
        >>> codec = MsgPackDataclassCodec(PointCloud)
        >>> cloud = PointCloud(points=np.zeros((10, 3)), seq=1)
        >>> decoded = codec.decode(codec.encode(cloud))
        >>> assert isinstance(decoded, PointCloud)
    """
    
    def __init__(self, dataclass_type: type[T], use_bin_type: bool = True):
        """Initialize codec.
        
        Args:
            dataclass_type: The dataclass type to reconstruct on decode.
            use_bin_type: Use msgpack bin type for bytes.
        """
        if not is_dataclass(dataclass_type):
            raise TypeError(f"{dataclass_type} is not a dataclass")
        self._type = dataclass_type
        self._use_bin_type = use_bin_type
    
    def encode(self, item: T) -> bytes:
        """Encode dataclass to msgpack bytes."""
        return msgpack.packb(
            item,
            default=_default_encoder,
            use_bin_type=self._use_bin_type,
        )
    
    def decode(self, data: Buffer) -> T:
        """Decode msgpack bytes to dataclass instance."""
        if isinstance(data, memoryview):
            data = bytes(data)
        d = msgpack.unpackb(
            data,
            ext_hook=_ext_hook,
            raw=False,
        )
        return self._type(**d)
