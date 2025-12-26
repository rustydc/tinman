"""Simple pub-sub implementation for tinman nodes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import time_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .timer import Timer


class _Closed:
    """Sentinel value to signal end of stream."""

    pass


_CLOSED = _Closed()


@dataclass
class Stamped[T]:
    """A timestamped message."""
    
    time_ns: int
    data: T


class Out[T]:
    """Output channel from a node.

    Nodes publish data to outputs. The framework automatically
    closes outputs when nodes complete.
    
    Messages are internally timestamped at publish time. By default,
    timestamps use wall-clock time, but if a Timer is set (done by
    the runtime), it uses virtual time for correct playback behavior.
    """

    def __init__(self) -> None:
        self.subscribers: list[In[T]] = []
        self._timer: Timer | None = None

    def set_timer(self, timer: "Timer") -> None:
        """Set the timer to use for timestamps.
        
        Called by runtime during wiring. If not set, wall-clock time is used.
        """
        self._timer = timer

    def sub(self, maxsize: int = 10) -> "In[T]":
        """Create a subscriber (used internally by framework).
        
        Args:
            maxsize: Maximum queue size for backpressure (default: 10).
        """
        sub: In[T] = In(maxsize=maxsize)
        self.subscribers.append(sub)
        return sub

    async def publish(self, data: T, timestamp_ns: int | None = None) -> None:
        """Publish data to all subscribers.
        
        Args:
            data: The data to publish.
            timestamp_ns: Optional explicit timestamp in nanoseconds.  Used for synthetic times when publishing.
        """
        if timestamp_ns is None:
            if self._timer is not None:
                timestamp_ns = self._timer.time_ns()
            else:
                timestamp_ns = time_ns()
        
        stamped = Stamped(timestamp_ns, data)
        for sub in self.subscribers:
            await sub._queue.put(stamped)

    async def close(self) -> None:
        """Signal all subscribers that the stream has ended.

        Called by framework, not by nodes.
        """
        for sub in self.subscribers:
            await sub._queue.put(_CLOSED)


class In[T]:
    """Input channel to a node.

    Nodes iterate over inputs to receive data. Messages are internally
    timestamped, but the default iteration returns just the data.
    
    Use `with_time()` to iterate with timestamps:
    
        async for timestamp_ns, item in input.with_time():
            print(f"At {timestamp_ns}: {item}")
    """

    def __init__(self, maxsize: int = 10) -> None:
        """Initialize input channel with bounded queue.
        
        Args:
            maxsize: Maximum queue size for backpressure (default: 10).
        """
        self._queue: asyncio.Queue[Stamped[T] | _Closed] = asyncio.Queue(maxsize)
        self._closed = False

    def __aiter__(self) -> "In[T]":
        return self

    async def __anext__(self) -> T:
        if self._closed:
            raise StopAsyncIteration
        item = await self._queue.get()
        if isinstance(item, _Closed):
            self._closed = True
            raise StopAsyncIteration
        
        return item.data

    def with_time(self) -> "_TimestampedIn[T]":
        """Return an async iterator that yields (timestamp_ns, data) tuples.
        
        Example:
            async for timestamp_ns, item in input.with_time():
                print(f"Message at {timestamp_ns}: {item}")
        """
        return _TimestampedIn(self)


class _TimestampedIn[T]:
    """Async iterator wrapper that yields (timestamp, data) tuples."""
    
    def __init__(self, input_channel: In[T]) -> None:
        self._input = input_channel
    
    def __aiter__(self) -> "_TimestampedIn[T]":
        return self
    
    async def __anext__(self) -> tuple[int, T]:
        if self._input._closed:
            raise StopAsyncIteration
        item = await self._input._queue.get()
        if isinstance(item, _Closed):
            self._input._closed = True
            raise StopAsyncIteration
        
        return item.time_ns, item.data
