"""Object logging with automatic codec serialization."""

from __future__ import annotations

import pickle
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

from .bloblog import BlobLogReader, BlobLogWriter


class ObLogWriter:
    """Write-only object log directory with automatic encoding.

    Wraps BlobLogWriter to handle codec metadata and object serialization.
    Each channel stores its codec as the first record.
    
    Use as an async context manager to ensure proper cleanup:
    
        async with ObLogWriter(Path("logs")) as writer:
            write = writer.get_writer("channel", MyCodec())
            write(my_object)
    """

    def __init__(self, log_dir: Path, clear: bool = True):
        """Initialize an ObLogWriter.
        
        Args:
            log_dir: Directory to store log files.
            clear: If True (default), remove existing .blog files on first write.
        """
        self._writer = BlobLogWriter(log_dir, clear=clear)
        self._codecs: dict[str, Codec] = {}

    async def __aenter__(self) -> "ObLogWriter":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def get_writer(self, channel: str, codec: Codec) -> Callable[[object], None]:
        """Get a write function for a channel with automatic encoding.
        
        The returned function captures wall-clock time when called.
        See get_writer_with_time() for explicit timestamp control.
        """
        if channel in self._codecs:
            raise ValueError(f"Channel '{channel}' already has a writer")

        self._codecs[channel] = codec
        raw_writer = self._writer.get_writer(channel)

        # Write codec metadata as first record
        codec_bytes = pickle.dumps(codec)
        raw_writer(codec_bytes)

        def write(item: object) -> None:
            data = codec.encode(item)
            raw_writer(data)

        return write

    def get_writer_with_time(self, channel: str, codec: Codec) -> Callable[[int, object], None]:
        """Get a write function that accepts an explicit timestamp.
        
        Like get_writer(), but the returned function takes (timestamp_ns, item)
        instead of just (item). Use this to preserve timestamps from message
        publish times.
        
        Args:
            channel: Channel name.
            codec: Codec for encoding objects.
            
        Returns:
            A callable that takes (timestamp_ns: int, item: object).
        """
        if channel in self._codecs:
            raise ValueError(f"Channel '{channel}' already has a writer")

        self._codecs[channel] = codec
        raw_writer = self._writer.get_writer_with_time(channel)

        # Write codec metadata as first record (use timestamp 0 for metadata)
        codec_bytes = pickle.dumps(codec)
        raw_writer(0, codec_bytes)

        def write(timestamp_ns: int, item: object) -> None:
            data = codec.encode(item)
            raw_writer(timestamp_ns, data)

        return write

    async def close(self) -> None:
        """Close the underlying BlobLogWriter."""
        await self._writer.close()


class ObLogReader:
    """Read-only object log directory with automatic decoding.

    Wraps BlobLogReader to handle codec metadata and object deserialization.
    The codec is auto-detected from the first record of each channel.
    No explicit cleanup needed - resources are cleaned via finalizers.
    
    Example:
        reader = ObLogReader(Path("logs"))
        async for timestamp, obj in reader.read_channel("camera"):
            process(obj)
    """

    def __init__(self, log_dir: Path):
        """Initialize an ObLogReader.
        
        Args:
            log_dir: Directory containing log files.
        """
        self._reader = BlobLogReader(log_dir)
        self.log_dir = log_dir

    async def read_channel(self, channel: str) -> AsyncGenerator[tuple[int, object], None]:
        """Read a channel with automatic decoding.

        The codec is auto-detected from the first record.
        """
        # Read first record to get codec
        first = True
        codec = None
        record_num = 0

        async for timestamp, data in self._reader.read_channel(channel):
            if first:
                codec = safe_unpickle_codec(bytes(data))
                first = False
                continue

            assert codec is not None
            record_num += 1
            try:
                item = codec.decode(data)
            except Exception as e:
                raise ValueError(
                    f"Failed to decode record {record_num} in channel '{channel}' "
                    f"using {type(codec).__name__}: {e}"
                ) from e
            yield timestamp, item

    async def read_codec(self, channel: str) -> Codec:
        """Read just the codec for a channel without reading data records.

        This reads only the first record (which contains the pickled codec)
        and returns it. Useful for inspecting channel metadata.

        Args:
            channel: Channel name to read codec from.

        Returns:
            The Codec instance stored in the channel.

        Raises:
            FileNotFoundError: If channel log file doesn't exist.
            ValueError: If log file is empty or malformed.

        Example:
            >>> reader = ObLogReader(Path("logs"))
            >>> codec = await reader.read_codec("camera")
            >>> print(f"Camera uses codec: {type(codec).__name__}")
        """
        async for _timestamp, data in self._reader.read_channel(channel):
            # First record is always the codec
            return safe_unpickle_codec(bytes(data))
        raise ValueError(f"Channel '{channel}' log file is empty")

    async def first_timestamp(self, channel: str) -> int | None:
        """Get the timestamp of the first data record in a channel.
        
        Skips the codec record and returns the timestamp of the first actual
        data record. Returns None if the channel has no data records.
        
        Args:
            channel: Channel name to read from.
            
        Returns:
            Timestamp in nanoseconds, or None if no data records.
        """
        first = True
        async for timestamp, _data in self._reader.read_channel(channel):
            if first:
                first = False  # Skip codec record
                continue
            return timestamp
        return None

    def channels(self) -> list[str]:
        """List all available channels in this log directory."""
        return self._reader.channels()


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

    def encode(self, item: T) -> bytes:
        """Encode an object to bytes."""
        raise NotImplementedError

    def decode(self, data: bytes) -> T:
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
    import io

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
