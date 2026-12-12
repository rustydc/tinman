"""Object logging with automatic codec serialization.

Single-file, synchronous layer on top of the BlobLogWriter / BlobLogReader
primitives in bloblog.py.  Adds codec metadata (stored as record 0) and
automatic encode/decode.
"""

from __future__ import annotations

import io
import pickle
from collections.abc import Buffer, Generator
from pathlib import Path
from time import time_ns

from .bloblog import BlobLogReader as _BlobLogReader
from .bloblog import BlobLogWriter as _BlobLogWriter


class ObLogWriter:
    """Single-file synchronous object log writer.

    Wraps a BlobLogWriter to handle codec metadata and object serialization.
    The codec is stored as the first record (timestamp 0).

    Example:
        with ObLogWriter(Path("channel.blog"), MyCodec()) as w:
            w.write(my_object)
    """

    def __init__(self, path: Path, codec: Codec) -> None:
        self._writer = _BlobLogWriter(path)
        self._codec = codec
        # Write codec metadata as first record
        self._writer.write(0, pickle.dumps(codec))

    def __enter__(self) -> ObLogWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def write(self, item: object) -> None:
        """Encode and write *item* with current wall-clock timestamp."""
        self._writer.write(time_ns(), self._codec.encode(item))

    def write_with_time(self, timestamp_ns: int, item: object) -> None:
        """Encode and write *item* with an explicit timestamp."""
        self._writer.write(timestamp_ns, self._codec.encode(item))

    def close(self) -> None:
        self._writer.close()


class ObLogReader:
    """Single-file synchronous object log reader.

    Reads the codec from record 0, then yields (timestamp_ns, decoded_object)
    tuples for the remaining records.

    Example:
        with ObLogReader(Path("channel.blog")) as r:
            for ts, obj in r:
                process(obj)
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._reader = _BlobLogReader(path)
        self._codec: Codec | None = None

    def __enter__(self) -> ObLogReader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __iter__(self) -> Generator[tuple[int, object], None, None]:
        """Iterate records, yielding (timestamp_ns, decoded_object)."""
        codec = self.codec()
        record_num = 0
        first = True
        for timestamp, data in self._reader:
            if first:
                first = False
                continue  # skip codec record
            record_num += 1
            try:
                yield timestamp, codec.decode(data)
            except Exception as e:
                raise ValueError(
                    f"Failed to decode record {record_num} in {self._path} "
                    f"using {type(codec).__name__}: {e}"
                ) from e

    def codec(self) -> Codec:
        """Return the codec stored in record 0 (cached after first call)."""
        if self._codec is None:
            for _ts, data in self._reader:
                self._codec = safe_unpickle_codec(bytes(data))
                break
            else:
                raise ValueError(f"Log file is empty: {self._path}")
        return self._codec

    def first_timestamp(self) -> int | None:
        """Timestamp of the first data record, or None if empty."""
        first = True
        for timestamp, _data in self._reader:
            if first:
                first = False
                continue
            return timestamp
        return None

    def close(self) -> None:
        self._reader.close()


class Codec[T]:
    """Base class for encoding/decoding objects to/from bytes.

    Subclasses should implement encode() and decode() methods.
    Codec instances are pickled and stored as the first record in each log file.
    """

    def __init_subclass__(cls, _auto_register: bool = True, **kwargs):
        super().__init_subclass__(**kwargs)
        # Auto-register when subclass is defined (unless suppressed)
        if _auto_register:
            qualified_name = f"{cls.__module__}.{cls.__qualname__}"
            _CODEC_REGISTRY[qualified_name] = cls

    def encode(self, item: T) -> Buffer:
        """Encode an object to bytes."""
        raise NotImplementedError

    def decode(self, data: Buffer) -> T:
        """Decode bytes to an object."""
        raise NotImplementedError

    @classmethod
    def get_qualified_name(cls) -> str:
        """Get the fully qualified name for codec registry."""
        return f"{cls.__module__}.{cls.__qualname__}"


# Global registry of codec classes by qualified name
_CODEC_REGISTRY: dict[str, type[Codec]] = {}


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only allows registered Codec classes."""

    def find_class(self, module: str, name: str) -> type:
        qualified_name = f"{module}.{name}"
        if qualified_name not in _CODEC_REGISTRY:
            raise pickle.UnpicklingError(
                f"Codec '{qualified_name}' not registered. "
                f"Available: {list(_CODEC_REGISTRY.keys())}"
            )
        return _CODEC_REGISTRY[qualified_name]


def safe_unpickle_codec(data: bytes) -> Codec:
    """Safely unpickle a codec instance, only allowing registered types."""

    return _RestrictedUnpickler(io.BytesIO(data)).load()


class PickleCodec(Codec, _auto_register=False):
    """Codec that uses pickle for serialization.

    NOT auto-registered for security reasons. Call enable_pickle_codec() to use.
    """

    def encode(self, item: object) -> bytes:
        return pickle.dumps(item)

    def decode(self, data: bytes) -> object:
        return pickle.loads(data)


def enable_pickle_codec() -> None:
    """Register PickleCodec in the global codec registry.

    Call this function to enable pickle-based serialization for channels.
    Note: This should only be used when you trust the data source, as pickle
    has known security vulnerabilities.
    """
    qualified_name = PickleCodec.get_qualified_name()
    _CODEC_REGISTRY[qualified_name] = PickleCodec
