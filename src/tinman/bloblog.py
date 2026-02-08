"""Tinman binary log format and I/O implementation.

Single-file, synchronous primitives. Multi-channel orchestration and async
wrappers live in oblog.py / recording.py / playback.py.
"""

from __future__ import annotations

import mmap
import os
import struct
import weakref
from collections.abc import Buffer, Generator
from pathlib import Path
from typing import BinaryIO

HEADER_STRUCT = struct.Struct("<QQ")
HEADER_SIZE = HEADER_STRUCT.size  # 16

_DEFAULT_BUFFER_SIZE = 10 << 20  # 10 MiB

# IOV_MAX for writev batching
try:
    _IOV_MAX = os.sysconf("SC_IOV_MAX")
except (AttributeError, ValueError, OSError):
    _IOV_MAX = 16  # POSIX minimum


class BlobLogWriter:
    """Single-file synchronous binary log writer with buffered writev.

    Records are accumulated in memory and flushed to disk via ``os.writev()``
    when the buffer fills or on ``close()``.  This amortises syscall overhead
    across many small writes while keeping the API synchronous.

    Example:
        with BlobLogWriter(Path("channel.blog")) as w:
            w.write(time_ns(), data)
    """

    def __init__(self, path: Path, *, buffer_size: int = _DEFAULT_BUFFER_SIZE) -> None:
        """Open *path* for appending records.

        Args:
            path: File to write to (created if needed, appended if exists).
            buffer_size: Flush threshold in bytes (default 10 MiB).
                         Pass 0 for unbuffered (one writev per write).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fd: int | None = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        self._chunks: list[Buffer] = []
        self._buffered = 0
        self._buffer_size = buffer_size

    # -- context manager --------------------------------------------------

    def __enter__(self) -> BlobLogWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # -- public API --------------------------------------------------------

    def write(self, timestamp_ns: int, data: Buffer) -> None:
        """Buffer a single record.  Flushes automatically when full."""
        mv = memoryview(data)
        self._chunks.append(HEADER_STRUCT.pack(timestamp_ns, len(mv)))
        self._chunks.append(mv)
        self._buffered += HEADER_SIZE + len(mv)
        if self._buffered >= self._buffer_size:
            self.flush()

    def flush(self) -> None:
        """Flush buffered records to disk via writev."""
        chunks = self._chunks
        if not chunks:
            return
        fd = self._fd
        for i in range(0, len(chunks), _IOV_MAX):
            os.writev(fd, chunks[i : i + _IOV_MAX])
        self._chunks = []
        self._buffered = 0

    def close(self) -> None:
        """Flush remaining records and close the file descriptor."""
        if self._fd is not None:
            self.flush()
            os.close(self._fd)
            self._fd = None


class BlobLogReader:
    """Single-file synchronous binary log reader (mmap-backed).

    Yields (timestamp_ns, memoryview) tuples. The memoryview slices remain
    valid as long as *any* reference to them (or the reader) is alive.

    Example:
        with BlobLogReader(Path("channel.blog")) as r:
            for ts, data in r:
                process(data)
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._f: BinaryIO | None = None
        self._mm: mmap.mmap | None = None
        self._mv: memoryview | None = None

    # -- context manager --------------------------------------------------

    def __enter__(self) -> BlobLogReader:
        self._open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # -- iteration ---------------------------------------------------------

    def __iter__(self) -> Generator[tuple[int, memoryview], None, None]:
        """Iterate all records, yielding (timestamp_ns, data)."""
        if self._mm is None:
            self._open()
        assert self._mm is not None and self._mv is not None
        mm = self._mm
        mv = self._mv
        offset = 0
        size = len(mm)
        while offset < size:
            if size - offset < 16:
                raise ValueError(
                    f"Truncated header in {self._path}: expected 16 bytes, got {size - offset}"
                )
            time, data_len = HEADER_STRUCT.unpack_from(mm, offset)
            offset += 16
            if size - offset < data_len:
                raise ValueError(
                    f"Truncated data in {self._path}: "
                    f"expected {data_len} bytes, got {size - offset}"
                )
            data = mv[offset : offset + data_len]  # zero-copy slice
            offset += data_len
            yield time, data

    # -- internals ---------------------------------------------------------

    def _open(self) -> None:
        self._f = open(self._path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._mv = memoryview(self._mm)
        # Safety net: clean up if user forgets close()
        weakref.finalize(self, _close_mmap, self._mv, self._mm, self._f)

    def close(self) -> None:
        """Release mmap resources."""
        if self._mv is not None:
            try:
                self._mv.release()
            except BufferError:
                pass
            self._mv = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None


def _close_mmap(mv: memoryview, mm: mmap.mmap, f: BinaryIO) -> None:
    """Weak-ref callback to close mmap resources.

    Silently handles BufferError when derived views still exist.
    """
    try:
        mv.release()
    except BufferError:
        pass
    try:
        mm.close()
    except BufferError:
        pass
    f.close()
