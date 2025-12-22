"""Simple pub-sub implementation for tinman nodes."""

from __future__ import annotations

import asyncio


class _Closed:
    """Sentinel value to signal end of stream."""

    pass


_CLOSED = _Closed()


class Out[T]:
    """Output channel from a node.

    Nodes publish data to outputs. The framework automatically
    closes outputs when nodes complete.
    """

    def __init__(self) -> None:
        self.subscribers: list[In[T]] = []

    def sub(self, maxsize: int = 10) -> "In[T]":
        """Create a subscriber (used internally by framework).
        
        Args:
            maxsize: Maximum queue size for backpressure (default: 10).
        """
        sub: In[T] = In(maxsize=maxsize)
        self.subscribers.append(sub)
        return sub

    async def publish(self, data: T) -> None:
        """Publish data to all subscribers."""
        for sub in self.subscribers:
            await sub._queue.put(data)

    async def close(self) -> None:
        """Signal all subscribers that the stream has ended.

        Called by framework, not by nodes.
        """
        for sub in self.subscribers:
            await sub._queue.put(_CLOSED)


class In[T]:
    """Input channel to a node.

    Nodes iterate over inputs to receive data.
    """

    def __init__(self, maxsize: int = 10) -> None:
        """Initialize input channel with bounded queue.
        
        Args:
            maxsize: Maximum queue size for backpressure (default: 10).
        """
        self._queue: asyncio.Queue[T | _Closed] = asyncio.Queue(maxsize)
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
        
        return item
