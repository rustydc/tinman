"""Virtual time system for deterministic fast-forward playback.

This module provides timers that coordinate time across all nodes.
Three execution modes are supported:

1. **Real-time** (speed=1.0): Wall clock time, actual delays
2. **Scaled playback** (speed≠1.0): Faster or slower than real-time
3. **Fast-forward** (speed=inf): Deterministic, as fast as possible

Key components:
- Timer: Protocol that nodes use to access time
- ScaledTimer: Wall clock with optional speed scaling
- FastForwardTimer: Virtual time with idle-detection driven advancement

Module-level functions (use the graph's timer via contextvar):
- time_ns(): Get current time in nanoseconds
- sleep(seconds): Sleep for duration
- sleep_until(target_ns): Sleep until timestamp
- periodic(period): Async iterator yielding at intervals

The module-level functions use a contextvar set automatically by the runtime,
so nodes can access the graph's timer without explicit injection:

    from tinman import timer

    async def my_node(input: In[str]) -> None:
        now = timer.time_ns()
        await timer.sleep(1.0)

The fast-forward mode uses a technique to detect when the asyncio event loop
is idle (all tasks suspended). When idle, it advances virtual time to the
next scheduled event. This allows deterministic replay without explicit
coordination between tasks.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from heapq import heappop, heappush
from time import time_ns as _wall_time_ns
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .runtime import NodeSpec


# =============================================================================
# Current timer context (set by runtime for playback modes)
# =============================================================================

_current_timer: ContextVar[Timer | None] = ContextVar("current_timer", default=None)


@contextmanager
def _timer_context(timer: Timer):
    """Context manager to override the current timer.

    Used by the runtime to install ScaledTimer or FastForwardTimer
    for playback modes. Not needed for real-time execution.
    """
    token = _current_timer.set(timer)
    try:
        yield
    finally:
        _current_timer.reset(token)


# Default real-time timer instance
_default_timer: ScaledTimer = None  # type: ignore  # Initialized after class definition


def get_timer() -> Timer:
    """Get the current timer.

    Returns the timer for the current context. If a playback timer
    has been installed (ScaledTimer with speed != 1.0, or FastForwardTimer),
    returns that. Otherwise returns the default real-time timer.

    This always succeeds - there's always a timer available.
    """
    timer = _current_timer.get()
    if timer is None:
        return _default_timer
    return timer


def time_ns() -> int:
    """Get current time in nanoseconds.

    Returns the current time from the active timer. During playback,
    this returns virtual time; during live execution, wall clock time.

    This function always works, even outside of a graph execution context.
    Outside a graph, it returns wall clock time.

    Example:
        >>> from tinman import timer
        >>>
        >>> async def my_node(input: In[str]) -> None:
        ...     now = timer.time_ns()
        ...     print(f"Current time: {now}")
    """
    return get_timer().time_ns()


async def sleep(seconds: float) -> None:
    """Sleep for the specified duration.

    Uses the active timer, so during fast-forward playback this may
    return immediately when virtual time advances. Outside of playback,
    this is equivalent to asyncio.sleep().

    Args:
        seconds: Duration to sleep in seconds.

    Example:
        >>> from tinman import timer
        >>>
        >>> async def my_node(input: In[str]) -> None:
        ...     await timer.sleep(1.0)  # Sleep for 1 second (virtual time)
    """
    await get_timer().sleep(seconds)


async def sleep_until(target_ns: int) -> None:
    """Sleep until the specified timestamp.

    No-op if the target time has already passed.

    Args:
        target_ns: Target timestamp in nanoseconds.

    Example:
        >>> from tinman import timer
        >>>
        >>> async def my_node(input: In[str]) -> None:
        ...     # Wait until a specific time
        ...     await timer.sleep_until(target_timestamp)
    """
    await get_timer().sleep_until(target_ns)


async def periodic(period: float) -> AsyncIterator[int]:
    """Yield timestamps at regular intervals.

    Uses sleep_until for precise timing that doesn't drift.

    Args:
        period: Interval between yields in seconds.

    Yields:
        Current timestamp in nanoseconds after each period.

    Example:
        >>> from tinman import timer
        >>>
        >>> async def my_node(output: Out[str]) -> None:
        ...     async for t in timer.periodic(1.0):
        ...         await output.publish(f"tick at {t}")
    """
    async for t in get_timer().periodic(period):
        yield t


# =============================================================================
# Timer Protocol
# =============================================================================


@runtime_checkable
class Timer(Protocol):
    """Protocol for time access in nodes.

    Nodes request a Timer parameter and the runtime injects the appropriate
    implementation based on execution mode.

    Example:
        >>> async def my_node(
        ...     input: Annotated[In[str], "data"],
        ...     timer: Timer,
        ... ) -> None:
        ...     async for item in input:
        ...         print(f"At {timer.time_ns()}: {item}")
        ...         await timer.sleep(0.1)
    """

    def time_ns(self) -> int:
        """Get current time in nanoseconds."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Sleep for the specified duration."""
        ...

    async def sleep_until(self, target_ns: int) -> None:
        """Sleep until the specified timestamp (no-op if already past)."""
        ...

    def periodic(self, period: float) -> AsyncIterator[int]:
        """Return an async iterator that yields timestamps at regular intervals.

        The first yield happens after one period has elapsed.
        """
        ...


# =============================================================================
# Base Implementation
# =============================================================================


class TimerBase(ABC):
    """Base class for Timer implementations with shared periodic logic."""

    @abstractmethod
    def time_ns(self) -> int:
        """Get current time in nanoseconds."""
        ...

    @abstractmethod
    async def sleep(self, seconds: float) -> None:
        """Sleep for the specified duration."""
        ...

    @abstractmethod
    async def sleep_until(self, target_ns: int) -> None:
        """Sleep until the specified timestamp."""
        ...

    async def periodic(self, period: float) -> AsyncIterator[int]:
        """Yield timestamps at regular intervals.

        Uses sleep_until for precise timing that doesn't drift.
        Each iteration sleeps until the next tick, then yields the current time.

        Args:
            period: Interval between yields in seconds.

        Yields:
            Current timestamp in nanoseconds after each period.

        Example:
            >>> async for t in timer.periodic(1.0):
            ...     print(f"Tick at {t}")
            ...     if should_stop:
            ...         break
        """
        period_ns = int(period * 1_000_000_000)
        next_tick = self.time_ns() + period_ns

        while True:
            await self.sleep_until(next_tick)
            yield self.time_ns()
            next_tick += period_ns


# =============================================================================
# Scheduled Event (internal to FastForwardTimer)
# =============================================================================


@dataclass(order=True)
class _ScheduledEvent:
    """A pending event in a priority queue."""

    timestamp: int
    seq: int = field(compare=True)  # Tiebreaker for stable ordering
    future: asyncio.Future = field(compare=False)


# =============================================================================
# Timer Implementations
# =============================================================================


class ScaledTimer(TimerBase):
    """Timer with optional speed scaling.

    Maintains virtual time that advances at `speed` times real time.
    With speed=1.0, this behaves identically to wall clock time.

    Args:
        speed: Playback speed multiplier.
            - 1.0: real-time (virtual time == wall time)
            - 2.0: 2x speed (sleeps are halved)
            - 0.5: half speed (sleeps are doubled)
        start_time: Initial virtual time in nanoseconds. If None, uses
            current wall clock time.

    Example:
        >>> timer = ScaledTimer(speed=2.0)  # 2x playback
        >>> await timer.sleep(1.0)  # Actually sleeps 0.5 seconds
    """

    def __init__(self, speed: float = 1.0, start_time: int | None = None):
        if speed <= 0:
            raise ValueError(f"Speed must be positive, got {speed}")
        self._speed = speed
        self._initial_start_time = start_time
        self._start_real = _wall_time_ns()
        self._start_virtual = start_time if start_time is not None else self._start_real

    def reset(self) -> None:
        """Reset timer state for a new run.

        Called at the start of each graph execution to ensure playback
        starts from the beginning.
        """
        self._start_real = _wall_time_ns()
        self._start_virtual = (
            self._initial_start_time if self._initial_start_time is not None else self._start_real
        )

    def time_ns(self) -> int:
        """Get current virtual time based on scaled elapsed real time."""
        elapsed_real = _wall_time_ns() - self._start_real
        elapsed_virtual = int(elapsed_real * self._speed)
        return self._start_virtual + elapsed_virtual

    async def sleep(self, seconds: float) -> None:
        """Sleep for the specified virtual duration."""
        if seconds <= 0:
            return
        real_seconds = seconds / self._speed
        await asyncio.sleep(real_seconds)

    async def sleep_until(self, target_ns: int) -> None:
        """Sleep until virtual time reaches target."""
        current = self.time_ns()
        if target_ns > current:
            delay_virtual_ns = target_ns - current
            delay_real_s = delay_virtual_ns / self._speed / 1_000_000_000
            await asyncio.sleep(delay_real_s)


# Initialize the default timer now that ScaledTimer is defined
_default_timer = ScaledTimer(speed=1.0)


class FastForwardTimer(TimerBase):
    """Timer for fast-forward playback with idle-detection time advancement.

    This timer combines two modes of time advancement:
    1. **During execution**: Time advances at wall-clock rate (like ScaledTimer)
    2. **When idle**: Time jumps instantly to the next scheduled event

    A driver node monitors the asyncio event loop and advances virtual time
    whenever all tasks are suspended (waiting on sleep_until).

    The idle detection uses asyncio's internal _ready deque to detect when
    no tasks are immediately runnable. This is a private API but has been
    stable since Python 3.5.

    This ensures deterministic execution order: events are processed
    in timestamp order, and virtual time only advances when all tasks
    have registered their next wake time.

    Usage:
        The timer provides a `driver_node()` method that returns a daemon node
        to be included in the graph. This node advances time when idle.

    Example:
        >>> timer = FastForwardTimer(start_time=1_000_000_000)
        >>> # Include timer.driver_node() in your graph's nodes
        >>> await run_nodes([timer.driver_node(), producer, consumer], timer=timer)
    """

    def __init__(self, start_time: int = 0):
        self._initial_start_time = start_time
        self._start_virtual = start_time
        self._start_real = _wall_time_ns()
        self._events: list[_ScheduledEvent] = []
        self._seq: int = 0

    def reset(self) -> None:
        """Reset timer state for a new run.

        Called at the start of each graph execution to ensure playback
        starts from the beginning. Clears any pending events and resets
        virtual time to the initial start time.
        """
        self._start_virtual = self._initial_start_time
        self._start_real = _wall_time_ns()
        self._events.clear()
        self._seq = 0

    def time_ns(self) -> int:
        """Get current virtual time.

        Returns the initial virtual time plus wall-clock elapsed time.
        This allows time to flow naturally during task execution.
        """
        elapsed_real = _wall_time_ns() - self._start_real
        return self._start_virtual + elapsed_real

    def driver_node(self) -> NodeSpec:
        """Return a daemon node that drives time advancement.

        This node should be included in the graph when using FastForwardTimer.
        It monitors the event loop and advances virtual time when all other
        tasks are blocked on sleep_until().

        The node is marked as a daemon, so it will be cancelled when all
        non-daemon nodes complete.

        Returns:
            A NodeSpec for the timer driver daemon node.
        """
        from .runtime import NodeSpec

        async def _timer_driver() -> None:
            """Daemon node that advances time when loop is idle."""
            # Note: Timer is reset by _run_graph() before any nodes start

            loop = asyncio.get_running_loop()

            try:
                while True:
                    # Wait for the event loop to become idle
                    await self._wait_for_idle(loop)

                    # Advance to next event(s) at the same timestamp
                    if self._events:
                        next_time = self._events[0].timestamp

                        # Jump virtual time forward by adjusting the base
                        # This makes time_ns() return next_time immediately
                        current_real = _wall_time_ns()
                        self._start_virtual = next_time
                        self._start_real = current_real

                        # Wake all events at this timestamp
                        while self._events and self._events[0].timestamp == next_time:
                            event = heappop(self._events)
                            if not event.future.done():
                                event.future.set_result(None)
                    else:
                        # No events pending - yield and check again
                        # (new events might be added by tasks starting up)
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                # Clean exit when daemon is cancelled
                pass

        return NodeSpec(
            node_fn=_timer_driver,
            inputs={},
            outputs={},
            all_channels_param=None,
            daemon=True,
            name="_timer_driver",
            subsystem="playback",
        )

    async def _wait_for_idle(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wait until all other tasks are suspended.

        Uses the internal _ready deque to detect when no tasks are
        immediately runnable. The callback re-schedules itself until
        _ready is empty.

        The early-exit check on `future.done()` prevents stale callbacks
        from previous runs (which may still be in _ready) from interfering.
        """
        future: asyncio.Future[None] = loop.create_future()

        def check_idle() -> None:
            # Check if this callback is stale (future already completed/cancelled)
            if future.done():
                return
            # pylint: disable=protected-access
            # _ready contains callbacks scheduled with call_soon
            # When it's empty (aside from our check), all tasks are suspended
            if loop._ready:  # type: ignore[attr-defined]
                # Other tasks ready to run - check again next iteration
                loop.call_soon(check_idle)
            else:
                # All tasks suspended - we can advance time
                future.set_result(None)

        loop.call_soon(check_idle)
        await future

    async def sleep(self, seconds: float) -> None:
        """Sleep for the specified virtual duration."""
        if seconds <= 0:
            return
        delay_ns = int(seconds * 1_000_000_000)
        target = self.time_ns() + delay_ns
        await self.sleep_until(target)

    async def sleep_until(self, target_ns: int) -> None:
        """Sleep until virtual time reaches target."""
        if target_ns <= self.time_ns():
            return

        # Add event to queue
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        event = _ScheduledEvent(timestamp=target_ns, seq=self._seq, future=future)
        self._seq += 1
        heappush(self._events, event)

        # Wait for driver to advance time to our event
        await future

    def pending_count(self) -> int:
        """Number of pending events in the queue."""
        return len(self._events)


# =============================================================================
# Factory
# =============================================================================


def create_timer(
    speed: float = 1.0,
    start_time: int | None = None,
) -> TimerBase:
    """Create appropriate timer for the execution mode.

    Args:
        speed: Playback speed multiplier.
            - 1.0: real-time
            - 2.0: 2x speed
            - 0.5: half speed
            - float('inf'): fast-forward
        start_time: Initial virtual time in nanoseconds. If None, uses
            current wall clock time (for ScaledTimer) or 0 (for FastForwardTimer).

    Returns:
        Timer instance appropriate for the execution mode.

    Raises:
        ValueError: If speed <= 0.

    Example:
        >>> # Real-time execution
        >>> timer = create_timer()
        >>>
        >>> # 2x playback
        >>> timer = create_timer(speed=2.0)
        >>>
        >>> # Fast-forward
        >>> timer = create_timer(speed=float('inf'), start_time=1_000_000_000)
    """
    if speed == float("inf"):
        return FastForwardTimer(start_time=start_time or 0)
    else:
        return ScaledTimer(speed, start_time)
