"""Playback transforms for replaying recorded data.

This module provides transforms for playing back recorded channel data
from ObLog files, with support for various playback speeds.

The playback system works by creating producer nodes that read from log files
and publish to channels with proper timing. Consumers use standard `In[T]`
channels - they don't know they're receiving playback data.

For fast-forward mode, the FastForwardTimer detects when all tasks are idle
(waiting on sleep_until) and advances virtual time to the next scheduled event.
This provides deterministic replay without explicit coordination.

Key functions:
- create_playback_graph: Create a Graph configured for playback
- with_playback: Transform to inject playback into an existing graph

Example:
    >>> from tinman import Graph
    >>> from tinman.playback import with_playback
    >>>
    >>> graph = Graph.of(consumer)
    >>> graph = with_playback(Path("logs"))(graph)
    >>> await graph.run()
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Annotated, Any

from .oblog import Codec, ObLogReader
from .pubsub import Out
from .runtime import Graph, NodeSpec
from .timer import FastForwardTimer, ScaledTimer


def _make_playback_node(
    channel_name: str,
    codec: Codec,
    reader_factory: Callable[[], AsyncGenerator[tuple[int, Any], None]],
    start_ts: int | None,
    end_ts: int | None,
) -> NodeSpec:
    """Create a playback producer node for a channel.

    The node reads from the log file, waits until the message's timestamp
    using timer.sleep_until(), then publishes. This works with both
    ScaledTimer (real-time/scaled playback) and FastForwardTimer (fast-forward).

    Args:
        channel_name: Name of the channel to produce.
        codec: Codec for the channel (used for graph metadata).
        reader_factory: Callable that creates a fresh async generator
            yielding (timestamp, item) from ObLogReader. Called each time
            the node runs to allow re-running playback.
        start_ts: Skip records before this timestamp (nanoseconds).
        end_ts: Stop after this timestamp (nanoseconds).

    Returns:
        NodeSpec for the playback producer node.
    """
    from . import timer as timer_module

    async def playback_producer(
        out: Annotated[Out, channel_name, codec],
    ) -> None:
        """Replay recorded messages with proper timing."""
        # Create fresh reader each time the node runs
        reader = reader_factory()
        async for timestamp, item in reader:
            # Check end boundary
            if end_ts is not None and timestamp > end_ts:
                break

            # Skip records before start boundary
            if start_ts is not None and timestamp < start_ts:
                continue

            # Wait until the message's timestamp
            await timer_module.sleep_until(timestamp)

            # Publish the message with its original recorded timestamp
            await out.publish(item, timestamp_ns=timestamp)

    # Create NodeSpec with the output channel
    return NodeSpec(
        node_fn=playback_producer,
        inputs={},
        outputs={"out": (channel_name, codec)},
        all_channels_param=None,
        daemon=False,
        name=f"playback_{channel_name}",
        subsystem="playback",
    )


async def create_playback_graph(
    graph: Graph,
    playback_dir: Path,
    speed: float = float("inf"),
    start_offset: float | None = None,
    end_offset: float | None = None,
) -> Graph:
    """Configure a graph for playback from recorded logs.

    This function analyzes the graph to find which channels are needed,
    checks which channels are missing (not produced by any node), and creates
    playback producer nodes to provide those channels from recorded logs.

    Playback producer nodes are regular async nodes that:
    1. Read (timestamp, message) from the log file
    2. Call timer.sleep_until(timestamp) to wait for the right time
    3. Publish the message to a standard Out[T] channel

    Consumers receive data through standard In[T] channels - they don't know
    or care that the data comes from playback.

    Args:
        graph: The graph to configure for playback.
        playback_dir: Directory containing .blog log files.
        speed: Playback speed multiplier (1.0 = real-time, 2.0 = 2x speed,
               float('inf') = fast-forward as fast as possible).
        start_offset: Start playback at this offset (in seconds) from the
                      first timestamp in the log. None means start from beginning.
        end_offset: End playback at this offset (in seconds) from the first
                    timestamp in the log. None means play to the end.

    Returns:
        The configured graph (same instance, mutated in place).

    Raises:
        FileNotFoundError: If a required log file doesn't exist.

    Example:
        >>> graph = await create_playback_graph(
        ...     Graph.of(consumer),
        ...     Path("logs"),
        ...     speed=float('inf'),
        ... )
        >>> await graph.run()

        >>> # Play only 10s to 30s interval
        >>> graph = await create_playback_graph(
        ...     Graph.of(consumer),
        ...     Path("logs"),
        ...     start_offset=10.0,
        ...     end_offset=30.0,
        ... )
    """
    # Graph.specs already contains parsed NodeSpecs
    all_inputs: set[str] = set()
    all_outputs: set[str] = set()

    for spec in graph.specs:
        for _, (channel_name, _) in spec.inputs.items():
            all_inputs.add(channel_name)
        for _, (channel_name, _) in spec.outputs.items():
            all_outputs.add(channel_name)

    # Find channels that need playback
    missing_channels = all_inputs - all_outputs

    first_timestamp: int | None = None
    playback_nodes: list[NodeSpec] = []

    if missing_channels:
        # Read codecs and first timestamps for all missing channels
        oblog = ObLogReader(playback_dir)

        for channel in missing_channels:
            try:
                codec = await oblog.read_codec(channel)
                # Get first timestamp for this channel
                ts = await oblog.first_timestamp(channel)
                if ts is not None and (first_timestamp is None or ts < first_timestamp):
                    first_timestamp = ts
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"No log file for channel '{channel}' in {playback_dir}"
                ) from None

        # Calculate absolute start/end timestamps from offsets
        start_ts: int | None = None
        end_ts: int | None = None
        if first_timestamp is not None:
            if start_offset is not None:
                start_ts = first_timestamp + int(start_offset * 1e9)
            if end_offset is not None:
                end_ts = first_timestamp + int(end_offset * 1e9)

        # Create playback producer nodes for each missing channel
        for channel in missing_channels:
            codec = await oblog.read_codec(channel)

            # Create a factory that produces fresh readers for re-runnable playback
            def make_reader_factory(ch: str) -> Callable[[], AsyncGenerator[tuple[int, Any], None]]:
                return lambda: oblog.read_channel(ch)

            reader_factory = make_reader_factory(channel)
            node = _make_playback_node(channel, codec, reader_factory, start_ts, end_ts)
            playback_nodes.append(node)

    # Create new graph with playback nodes prepended
    new_specs = playback_nodes + list(graph.specs)

    # Create timer based on speed
    effective_start = first_timestamp
    if first_timestamp is not None and start_offset is not None:
        effective_start = first_timestamp + int(start_offset * 1e9)

    if speed == float("inf"):
        timer = FastForwardTimer(start_time=effective_start or 0)
        # Add the timer's driver as a daemon node
        new_specs.append(timer.driver_node())
    else:
        timer = ScaledTimer(speed, start_time=effective_start)

    # Create new Graph with updated specs and timer
    return Graph(new_specs, timer)


def with_playback(
    playback_dir: Path,
    speed: float = float("inf"),
    start_offset: float | None = None,
    end_offset: float | None = None,
) -> Callable[[Graph], Graph]:
    """Inject playback for missing inputs.

    This is a convenience wrapper around create_playback_graph() that can be
    used synchronously before entering an async context.

    Analyzes the graph to find which channels are needed but not produced,
    then creates PlaybackIn channels to provide those from recorded logs.

    Note: This uses asyncio.run() internally, so it cannot be called from
    within an existing async event loop. If you're already in an async
    context, use create_playback_graph() directly.

    Args:
        playback_dir: Directory containing .blog log files.
        speed: Playback speed multiplier:
               - float('inf') (default): Fast-forward (deterministic, ASAP)
               - 1.0: Realtime (respects original timestamps)
               - 2.0: Double speed
        start_offset: Start playback at this offset (in seconds) from the
                      beginning of the log. None means start from beginning.
        end_offset: End playback at this offset (in seconds) from the beginning
                    of the log. None means play to the end.

    Returns:
        A transform function that adds playback to a graph.

    Example:
        >>> graph = Graph.of(consumer)
        >>> graph = with_playback(Path("logs"))(graph)
        >>> await graph.run()

        >>> # Play only the interval from 10s to 30s
        >>> graph = with_playback(Path("logs"), start_offset=10, end_offset=30)(graph)
    """

    def transform(g: Graph) -> Graph:
        # Run async playback graph creation synchronously
        # This is safe because we're not yet in an event loop
        configured = asyncio.run(
            create_playback_graph(
                g,
                playback_dir,
                speed=speed,
                start_offset=start_offset,
                end_offset=end_offset,
            )
        )

        return configured

    return transform
