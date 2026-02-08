"""Recording transforms for data logging.

This module provides transforms for recording channel data to disk
in the ObLog binary format for later playback.

Example:
    >>> from tinman import Graph
    >>> from tinman.recording import with_recording
    >>>
    >>> graph = Graph.of(producer, consumer)
    >>> graph = with_recording(Path("logs"))(graph)
    >>> await graph.run()
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from .oblog import Codec, ObLogWriter
from .pubsub import In
from .runtime import Graph, NodeSpec, get_node_specs


def create_recording_node(
    log_dir: Path,
    nodes: Sequence[Callable[..., Awaitable[None]] | NodeSpec] | None = None,
    channel_filter: set[str] | None = None,
    subsystem: str | None = None,
) -> NodeSpec:
    """Create a daemon node that records all channels to disk.

    Args:
        log_dir: Directory to write log files.
        nodes: Optional list of nodes to extract codecs from. If None, no channels
              will be recorded (useful if you want to add nodes later).
        channel_filter: If provided, only record these channels. If None, record all.
        subsystem: Subsystem identifier for visualization (e.g., "recording").

    Returns:
        A NodeSpec (daemon) that can be passed to Graph.of() or run_nodes().

    Example:
        >>> # Extract codecs from nodes automatically
        >>> recorder = create_recording_node(Path("logs"), [producer, consumer])
        >>> await run_nodes([producer, consumer, recorder])

        >>> # Filter specific channels
        >>> recorder = create_recording_node(Path("logs"), [producer], channel_filter={"important"})

    Note:
        The created node will automatically receive all output channels via
        the dict[str, In] injection mechanism. It's marked as a daemon so it
        won't block shutdown when other nodes complete.
    """

    # Extract codecs from nodes if provided
    channel_specs: dict[str, Codec] | None = None
    if nodes is not None:
        specs = get_node_specs(nodes)
        channel_specs = {
            channel_name: codec
            for spec in specs
            for _, (channel_name, codec) in spec.outputs.items()
        }

    async def recording_node(channels: dict[str, In]) -> None:
        """Record all subscribed channels to disk."""
        log_dir.mkdir(parents=True, exist_ok=True)

        # Clear existing logs
        for blog_file in log_dir.glob("*.blog"):
            blog_file.unlink()

        writers: list[ObLogWriter] = []

        async def record_channel(channel_name: str, input_channel: In, codec: Codec) -> None:
            """Record a single channel."""
            path = log_dir / f"{channel_name}.blog"
            w = ObLogWriter(path, codec)
            writers.append(w)
            async for timestamp_ns, item in input_channel.with_time():
                w.write_with_time(timestamp_ns, item)

        try:
            async with asyncio.TaskGroup() as tg:
                for channel_name, input_channel in channels.items():
                    if channel_filter and channel_name not in channel_filter:
                        continue

                    codec = channel_specs.get(channel_name) if channel_specs else None
                    if codec is None and channel_specs is not None:
                        continue
                    if codec is None:
                        continue

                    tg.create_task(record_channel(channel_name, input_channel, codec))
        finally:
            for w in writers:
                w.close()

    return NodeSpec(
        node_fn=recording_node,
        inputs={},
        outputs={},
        all_channels_param="channels",
        daemon=True,
        name="recording_node",
        subsystem=subsystem,
    )


def with_recording(
    log_dir: Path,
    channel_filter: set[str] | None = None,
) -> Callable[[Graph], Graph]:
    """Add a recording node that saves all channel data to disk.

    Args:
        log_dir: Directory to write log files (.blog format).
        channel_filter: If provided, only record these channels.

    Returns:
        A transform function that adds recording to a graph.

    Example:
        >>> graph = Graph.of(producer, consumer)
        >>> graph = with_recording(Path("logs"))(graph)
        >>> await graph.run()

        >>> # Record only specific channels
        >>> graph = with_recording(Path("logs"), channel_filter={"important"})(graph)
    """

    def transform(g: Graph) -> Graph:
        recording_node = create_recording_node(
            log_dir, g.specs, channel_filter, subsystem="recording"
        )
        return Graph(list(g.specs) + [recording_node], g.timer)

    return transform
