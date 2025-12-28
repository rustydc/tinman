"""Channel statistics tracking for tinman.

This module provides a stats node that monitors all channels and reports
statistics including message counts and throughput (Hz).

Usage:
    # Option 1: Add to node graph via CLI
    $ tinman run myapp:nodes --stats
    $ tinman playback myapp:consumer --from logs/ --stats
    
    # Option 2: Standalone stats command
    $ tinman stats --from logs/
    
    # Option 3: Programmatic use
    from tinman.stats import create_stats_node
    stats_node = create_stats_node(daemon=True)
    await run([producer, consumer, stats_node])
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .pubsub import In
from .runtime import NodeSpec
from .timer import Timer


@dataclass
class ChannelStats:
    """Statistics for a single channel."""
    
    name: str
    count: int = 0
    first_time_ns: int | None = None
    last_time_ns: int | None = None
    timestamps_ns: list[int] = field(default_factory=list)
    
    def record_message(self, time_ns: int) -> None:
        """Record a message arrival."""
        if self.first_time_ns is None:
            self.first_time_ns = time_ns
        self.last_time_ns = time_ns
        self.count += 1
        self.timestamps_ns.append(time_ns)
    
    @property
    def duration_seconds(self) -> float:
        """Duration from first to last message in seconds."""
        if self.first_time_ns is None or self.last_time_ns is None:
            return 0.0
        return (self.last_time_ns - self.first_time_ns) / 1e9
    
    @property
    def hz(self) -> float:
        """Average message rate in Hz."""
        duration = self.duration_seconds
        if duration <= 0 or self.count < 2:
            return 0.0
        # Use count - 1 because Hz measures intervals, not messages
        return (self.count - 1) / duration


@dataclass
class StatsCollector:
    """Collects and formats channel statistics."""
    
    channels: dict[str, ChannelStats] = field(default_factory=dict)
    
    # Global timestamp tracking (across all channels)
    first_recorded_ns: int | None = None
    last_recorded_ns: int | None = None
    first_real_ns: int | None = None
    last_real_ns: int | None = None
    
    def record(self, channel: str, time_ns: int, real_time_ns: int | None = None) -> None:
        """Record a message on a channel.
        
        Args:
            channel: The channel name.
            time_ns: The recorded timestamp (from the log or timer).
            real_time_ns: The real wall-clock time in nanoseconds.
        """
        if channel not in self.channels:
            self.channels[channel] = ChannelStats(name=channel)
        self.channels[channel].record_message(time_ns)
        
        # Track global recorded timestamps
        if self.first_recorded_ns is None:
            self.first_recorded_ns = time_ns
        self.last_recorded_ns = time_ns
        
        # Track global real timestamps
        if real_time_ns is not None:
            if self.first_real_ns is None:
                self.first_real_ns = real_time_ns
            self.last_real_ns = real_time_ns
    
    @property
    def recorded_duration_seconds(self) -> float:
        """Total recorded duration from first to last message in seconds."""
        if self.first_recorded_ns is None or self.last_recorded_ns is None:
            return 0.0
        return (self.last_recorded_ns - self.first_recorded_ns) / 1e9
    
    @property
    def real_duration_seconds(self) -> float:
        """Total real (wall-clock) duration from first to last message in seconds."""
        if self.first_real_ns is None or self.last_real_ns is None:
            return 0.0
        return (self.last_real_ns - self.first_real_ns) / 1e9
    
    @property
    def speed_multiple(self) -> float | None:
        """Speed multiple: recorded_duration / real_duration.
        
        Returns None if real duration is zero or not tracked.
        A value > 1.0 means playback was faster than real-time.
        A value < 1.0 means playback was slower than real-time.
        """
        real = self.real_duration_seconds
        if real <= 0:
            return None
        return self.recorded_duration_seconds / real
    
    def _build_table(self) -> Table:
        """Build a rich Table with channel statistics."""
        table = Table(box=None, show_header=True, header_style="bold")
        table.add_column("Channel", style="cyan")
        table.add_column("Count", justify="right", style="green")
        table.add_column("Hz", justify="right", style="yellow")
        
        # Sort channels by name
        sorted_channels = sorted(self.channels.values(), key=lambda c: c.name)
        
        for stats in sorted_channels:
            hz_str = f"{stats.hz:.2f}" if stats.hz > 0 else "-"
            table.add_row(stats.name, str(stats.count), hz_str)
        
        return table
    
    def print_stats(self, file: TextIO = sys.stdout) -> None:
        """Print formatted statistics to a file using rich."""
        if not self.channels:
            print("No channels recorded.", file=file)
            return
        
        # Build elapsed time text
        real_dur = self.real_duration_seconds
        speed = self.speed_multiple
        elapsed_text = f"[b]Elapsed[/b]: {real_dur:.4f}s"
        if real_dur > 0 and speed is not None:
            elapsed_text += f" ({speed:.2f}x)"
        
        # Combine table and elapsed into a panel
        content = Group(
            Text.from_markup(elapsed_text),
            Text(""),
            self._build_table(),

        )
        panel = Panel(content, title="Stats", border_style="blue", expand=False)
        
        console = Console(file=file)
        console.print("")
        console.print(panel)

    def generate_timeline_svg(self, width: int = 800, row_height: int = 30, margin: int = 120) -> str:
        """Generate an SVG timeline visualization.
        
        Creates a stacked horizontal axis chart with one row per channel,
        showing a dot for each message timestamp.
        
        Args:
            width: Total SVG width in pixels.
            row_height: Height of each channel row.
            margin: Left margin for channel labels.
            
        Returns:
            SVG string.
        """
        if not self.channels:
            return '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="50"><text x="10" y="30">No data</text></svg>'
        
        sorted_channels = sorted(self.channels.values(), key=lambda c: c.name)
        num_channels = len(sorted_channels)
        height = num_channels * row_height + 40  # Extra space for time axis
        
        # Find global time range
        min_time = self.first_recorded_ns
        max_time = self.last_recorded_ns
        if min_time is None or max_time is None or min_time == max_time:
            # Avoid division by zero
            min_time = 0
            max_time = 1_000_000_000  # 1 second
        
        time_range = max_time - min_time
        plot_width = width - margin - 20  # Right margin
        
        # Colors for channels (cycle through)
        colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12", "#1abc9c", "#e91e63", "#00bcd4"]
        
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="background: white;">',
            '  <style>',
            '    .label { font-family: monospace; font-size: 12px; fill: #333; }',
            '    .axis { stroke: #ccc; stroke-width: 1; }',
            '    .tick-label { font-family: sans-serif; font-size: 10px; fill: #666; }',
            '  </style>',
        ]
        
        # Draw each channel row
        for i, stats in enumerate(sorted_channels):
            y = i * row_height + 20
            color = colors[i % len(colors)]
            
            # Channel label
            lines.append(f'  <text x="{margin - 10}" y="{y + 4}" class="label" text-anchor="end">{stats.name}</text>')
            
            # Axis line
            lines.append(f'  <line x1="{margin}" y1="{y}" x2="{width - 20}" y2="{y}" class="axis"/>')
            
            # Dots for each message
            for ts in stats.timestamps_ns:
                x = margin + ((ts - min_time) / time_range) * plot_width
                lines.append(f'  <circle cx="{x:.1f}" cy="{y}" r="3" fill="{color}" opacity="0.7"/>')
        
        # Time axis at bottom
        axis_y = num_channels * row_height + 15
        lines.append(f'  <line x1="{margin}" y1="{axis_y}" x2="{width - 20}" y2="{axis_y}" class="axis"/>')
        
        # Time ticks (5 ticks)
        duration_s = time_range / 1e9
        for i in range(6):
            frac = i / 5
            x = margin + frac * plot_width
            t = frac * duration_s
            lines.append(f'  <line x1="{x:.1f}" y1="{axis_y - 3}" x2="{x:.1f}" y2="{axis_y + 3}" class="axis"/>')
            lines.append(f'  <text x="{x:.1f}" y="{axis_y + 15}" class="tick-label" text-anchor="middle">{t:.2f}s</text>')
        
        lines.append('</svg>')
        return '\n'.join(lines)
    
    def save_timeline_svg(self, path: Path) -> None:
        """Save timeline visualization to an SVG file."""
        svg = self.generate_timeline_svg()
        path.write_text(svg)


def create_stats_node(
    daemon: bool = True,
    print_interval: float | None = None,
    print_on_complete: bool = True,
    output: TextIO = sys.stderr,
    timeline_svg: Path | None = None,
    subsystem: str | None = None,
) -> NodeSpec:
    """Create a node that collects and reports channel statistics.
    
    Args:
        daemon: If True, node is cancelled when main nodes complete (default).
                Set to False for standalone stats mode.
        print_interval: If set, print stats every N seconds (useful for live monitoring).
        print_on_complete: If True, print final stats when node completes.
        output: File to print stats to (default: stderr).
        timeline_svg: If set, save a timeline visualization to this path.
        subsystem: Subsystem identifier for visualization (e.g., "stats").
    
    Returns:
        A NodeSpec that can be added to a node graph.
    
    Example:
        >>> # As a daemon (won't block shutdown)
        >>> stats = create_stats_node()
        >>> await run([producer, consumer, stats])
        
        >>> # With periodic updates
        >>> stats = create_stats_node(print_interval=1.0)
        >>> await run([producer, consumer, stats])
        
        >>> # Standalone mode (blocks until all channels close)
        >>> stats = create_stats_node(daemon=False)
        >>> await playback([], playback_dir=Path("logs"))
        
        >>> # With timeline visualization
        >>> stats = create_stats_node(timeline_svg=Path("timeline.svg"))
    """
    collector = StatsCollector()
    
    async def stats_node(channels: dict[str, In], timer: Timer) -> None:
        """Collect statistics from all channels."""
        
        async def collect_channel(name: str, channel: In) -> None:
            """Collect stats for a single channel."""
            async for timestamp, _item in channel.with_time():
                collector.record(name, timestamp, time.time_ns())
        
        async def periodic_printer() -> None:
            """Print stats periodically if configured."""
            if print_interval is None:
                return
            while True:
                await timer.sleep(print_interval)
                print(f"\n--- Stats at {timer.time_ns() / 1e9:.3f}s ---", file=output)
                collector.print_stats(file=output)
        
        try:
            async with asyncio.TaskGroup() as tg:
                # Start collector for each channel
                for name, channel in channels.items():
                    tg.create_task(collect_channel(name, channel))
                
                # Start periodic printer if configured
                if print_interval is not None:
                    tg.create_task(periodic_printer())
        except* asyncio.CancelledError:
            # Expected when running as daemon
            pass
        finally:
            if print_on_complete and collector.channels:
                collector.print_stats(file=output)
            if timeline_svg is not None and collector.channels:
                collector.save_timeline_svg(timeline_svg)
                print(f"Timeline saved to {timeline_svg}", file=output)
    
    return NodeSpec(
        node_fn=stats_node,
        inputs={},
        outputs={},
        all_channels_param="channels",
        timer_param="timer",
        daemon=daemon,
        name="stats",
        subsystem=subsystem,
    )


async def run_stats(
    log_dir: Path,
    output: TextIO = sys.stdout,
) -> None:
    """Run standalone stats analysis on a log directory.
    
    This discovers all channels in the log directory and prints statistics
    for each one. Unlike using a stats node in playback, this reads directly
    from the log files without needing to set up a full playback graph.
    
    Args:
        log_dir: Directory containing .blog log files.
        output: File to print stats to (default: stdout).
    
    Example:
        >>> await run_stats(Path("webcam_logs"))
        Channel  Count        Hz
        -------------------------
        camera     100     30.00
    """
    from .oblog import ObLogReader
    
    log_dir = Path(log_dir)
    
    # Discover all channels (*.blog files)
    blog_files = list(log_dir.glob("*.blog"))
    if not blog_files:
        print(f"No log files found in {log_dir}", file=output)
        return
    
    channels = [f.stem for f in blog_files]
    collector = StatsCollector()
    
    # Pre-register all channels so empty ones show up with count=0
    for channel in channels:
        collector.channels[channel] = ChannelStats(name=channel)
    
    async def collect_channel(channel: str) -> None:
        """Collect stats for a single channel."""
        reader = ObLogReader(log_dir)
        async for timestamp, _item in reader.read_channel(channel):
            collector.record(channel, timestamp, time.time_ns())
    
    async with asyncio.TaskGroup() as tg:
        for channel in channels:
            tg.create_task(collect_channel(channel))
    
    collector.print_stats(file=output)


# =============================================================================
# Transform function for Graph API
# =============================================================================

def with_stats(
    print_interval: float | None = None,
    print_on_complete: bool = True,
    output: TextIO = sys.stderr,
    timeline_svg: Path | None = None,
) -> "Callable":
    """Add statistics collection to a graph.
    
    Args:
        print_interval: If set, print stats every N seconds.
        print_on_complete: If True, print final stats on completion.
        output: File to print stats to (default: stderr).
        timeline_svg: If set, save a timeline visualization to this path.
        
    Returns:
        A transform function that adds stats collection to a graph.
        
    Example:
        >>> from tinman import Graph
        >>> from tinman.stats import with_stats
        >>> 
        >>> graph = Graph.of(producer, consumer)
        >>> graph = with_stats()(graph)
        >>> await graph.run()
        
        >>> # With timeline
        >>> graph = with_stats(timeline_svg=Path("timeline.svg"))(graph)
    """
    from typing import TYPE_CHECKING, Callable
    if TYPE_CHECKING:
        from .runtime import Graph
    
    def transform(g: "Graph") -> "Graph":
        stats_node = create_stats_node(
            daemon=True,
            print_interval=print_interval,
            print_on_complete=print_on_complete,
            output=output,
            timeline_svg=timeline_svg,
            subsystem="stats",
        )
        from .runtime import Graph
        return Graph(list(g.specs) + [stats_node], g.timer)
    return transform
