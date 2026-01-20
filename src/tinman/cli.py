"""Tinman command-line interface.

Usage:
    tinman run module:node1,node2 other_module:node3 --log-dir logs/
    tinman playback module:consumer --from logs/ --speed 2.0
    tinman playback module:consumer --from logs/  # fast-forward (default)
    tinman run myapp:nodes --log-dir logs/ --capture-logs  # capture Python logs
"""

from __future__ import annotations

import asyncio
import cProfile
import importlib
import logging
import shutil
import sys
from collections.abc import Callable, Coroutine
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import cyclopts

from .graphviz import graph_to_dot
from .logging import with_log_capture
from .oblog import enable_pickle_codec
from .playback import with_playback
from .recording import with_recording
from .runtime import Graph, NodeSpec
from .stats import with_stats


def _run_with_profile(coro: Coroutine[Any, Any, Any], profile: bool) -> None:
    """Run coroutine, optionally with cProfile instrumentation."""
    if not profile:
        asyncio.run(coro)
        return

    # Generate unique profile filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profile_path = Path(f"tinman_{timestamp}.prof")

    profiler = cProfile.Profile()
    profiler.enable()
    try:
        asyncio.run(coro)
    finally:
        profiler.disable()
        profiler.dump_stats(profile_path)
        print(f"\n📊 Profile saved to: {profile_path.absolute()}")
        print(f"   View with: python -m pstats {profile_path}")
        print(f"   Or: snakeviz {profile_path}")


app = cyclopts.App(
    name="tinman",
    help="A minimal async framework for data pipelines with logging and playback.",
)


# Default log directory management
DEFAULT_LOG_BASE = Path.home() / ".tinman" / "logs"
MAX_LOG_DIRS = 5


def _get_default_log_dir() -> Path:
    """Create a new timestamped log directory under ~/.tinman/logs/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = DEFAULT_LOG_BASE / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _cleanup_old_log_dirs() -> None:
    """Remove old log directories, keeping only the most recent MAX_LOG_DIRS - 1.

    This is called before creating a new directory, so we keep 4 old ones
    plus the new one = 5 total.
    """
    if not DEFAULT_LOG_BASE.exists():
        return

    # Get all directories sorted by name (which is timestamp, so oldest first)
    dirs = sorted([d for d in DEFAULT_LOG_BASE.iterdir() if d.is_dir()], key=lambda d: d.name)

    # Remove all but the most recent (MAX_LOG_DIRS - 1)
    dirs_to_remove = dirs[: -(MAX_LOG_DIRS - 1)] if len(dirs) >= MAX_LOG_DIRS else []
    for d in dirs_to_remove:
        shutil.rmtree(d)


def _get_latest_log_dir() -> Path | None:
    """Get the most recent log directory under ~/.tinman/logs/."""
    if not DEFAULT_LOG_BASE.exists():
        return None

    dirs = sorted(
        [d for d in DEFAULT_LOG_BASE.iterdir() if d.is_dir()], key=lambda d: d.name, reverse=True
    )
    return dirs[0] if dirs else None


def _resolve_attr(obj: object, name: str) -> object:
    """Resolve a dotted attribute path like 'MyClass.method'."""
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _is_no_arg_callable(obj: object) -> bool:
    """Check if obj is a callable that takes no required arguments."""
    import inspect

    if not callable(obj):
        return False
    try:
        sig = inspect.signature(obj)
        # Check if all parameters have defaults or are *args/**kwargs
        for param in sig.parameters.values():
            if param.default is inspect.Parameter.empty and param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                return False
        return True
    except (ValueError, TypeError):
        # Can't inspect signature (e.g., built-in), assume not a factory
        return False


def _is_node(obj: object) -> bool:
    """Check if obj looks like a node (async function or has node-like signature)."""
    import inspect

    # Async functions are definitely nodes
    if inspect.iscoroutinefunction(obj):
        return True
    # Bound methods of async functions
    if inspect.ismethod(obj) and inspect.iscoroutinefunction(obj.__func__):
        return True
    # NodeSpec is a node
    if isinstance(obj, NodeSpec):
        return True
    return False


def load_nodes(specs: tuple[str, ...]) -> list[Callable | NodeSpec]:
    """Load nodes from 'module.path:name1,name2' specs.

    Args:
        specs: One or more node specifications in 'module:name1,name2' format.
               Multiple specs are combined into a single node list.

    Each name can be:
        - An async function or NodeSpec (node)
        - A list of nodes
        - A no-arg factory function that returns a node or list of nodes

    Returns:
        List of node callables ready to pass to run() or playback().

    Examples:
        >>> load_nodes(("myapp.nodes:producer,consumer",))
        [<function producer>, <function consumer>]

        >>> load_nodes(("myapp.sensors:camera", "myapp.processors:detector,tracker"))
        [<function camera>, <function detector>, <function tracker>]

        >>> load_nodes(("myapp:graph",))  # 'graph' is a list
        [<function node1>, <function node2>, ...]

        >>> load_nodes(("myapp:create_detector",))  # factory function
        [<function detector>]  # result of create_detector()
    """
    nodes: list[Callable] = []

    for spec in specs:
        module_path, _, names = spec.partition(":")
        if not names:
            raise ValueError(f"Missing node names in '{spec}', expected 'module:name1,name2'")

        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(f"Could not import module '{module_path}': {e}") from e

        for name in names.split(","):
            name = name.strip()
            if not name:
                continue

            try:
                obj = _resolve_attr(module, name)
            except AttributeError as e:
                raise AttributeError(f"Module '{module_path}' has no attribute '{name}'") from e

            # If it's already a list, extend
            if isinstance(obj, list):
                nodes.extend(obj)
            # If it's a node (async function), add it directly
            elif _is_node(obj):
                nodes.append(obj)
            # If it's a no-arg callable (factory), call it
            elif callable(obj) and _is_no_arg_callable(obj):
                result = obj()
                if isinstance(result, list):
                    nodes.extend(result)
                elif callable(result) or isinstance(result, NodeSpec):
                    nodes.append(result)
                else:
                    raise TypeError(
                        f"Factory '{module_path}:{name}' returned {type(result).__name__}, "
                        f"expected a node or list of nodes"
                    )
            elif callable(obj):
                # Callable but requires args - can't be used as factory, treat as node
                nodes.append(obj)
            else:
                raise TypeError(
                    f"'{module_path}:{name}' is not callable or a list of nodes, "
                    f"got {type(obj).__name__}"
                )

    if not nodes:
        raise ValueError("No nodes specified")

    return nodes


@app.command
def run(
    nodes: tuple[str, ...],
    *,
    log_dir: Path | None = None,
    no_log: bool = False,
    pickle: bool = False,
    capture_logs: bool = True,
    log_level: str = "INFO",
    log_channel: str = "logs",
    stats: bool = False,
    timeline: Path | None = None,
    graph: Path | None = None,
    profile: bool = False,
) -> None:
    """Run a node graph.

    Parameters
    ----------
    nodes
        One or more node specs in 'module:node1,node2' format.
        Multiple specs are combined into a single graph.
    log_dir
        Directory to log all output channels. Default: ~/.tinman/logs/TIMESTAMP/
    no_log
        Disable logging to disk entirely.
    pickle
        Enable PickleCodec for arbitrary Python objects (security risk with untrusted data).
    capture_logs
        Capture Python logging output to a channel. Adds a handler to the root logger
        and includes a log capture node in the graph.
    log_level
        Minimum log level to capture when --capture-logs is enabled.
        One of: DEBUG, INFO, WARNING, ERROR, CRITICAL. Default: INFO.
    log_channel
        Channel name for captured logs. Default: "logs".
    stats
        Print channel statistics (message counts and Hz) on exit.
    timeline
        Save a timeline SVG visualization to this path. Implies --stats.
    graph
        Output a Graphviz DOT file of the node graph.
    profile
        Enable cProfile profiling. Saves a .prof file to the current directory.

    Examples
    --------
    $ tinman run myapp.nodes:producer,consumer
    $ tinman run myapp.sensors:camera myapp.processors:detector --log-dir logs/
    $ tinman run myapp:nodes --no-log  # disable logging
    $ tinman run myapp:nodes --capture-logs --log-level DEBUG
    $ tinman run myapp:nodes --stats
    $ tinman run myapp:nodes --timeline timeline.svg
    $ tinman run myapp:nodes --graph graph.dot
    $ tinman run myapp:nodes --profile  # profile with cProfile
    """
    if pickle:
        enable_pickle_codec()

    # Determine log directory
    if no_log:
        effective_log_dir = None
    elif log_dir is not None:
        effective_log_dir = log_dir
    else:
        # Default: ~/.tinman/logs/TIMESTAMP/
        _cleanup_old_log_dirs()
        effective_log_dir = _get_default_log_dir()

    node_list = load_nodes(nodes)

    # Build graph from user nodes
    g = Graph.of(*node_list)

    level = getattr(logging, log_level.upper(), logging.INFO)
    # Set root logger level to allow log capture at the specified level
    if capture_logs:
        logging.getLogger().setLevel(level)

    # Apply transforms in order
    # 1. Log capture (must be first so other nodes can log)
    if capture_logs:
        g = with_log_capture(
            channel=log_channel,
            level=level,
            print_logs=True,
        )(g)

    # 2. Stats
    if stats or timeline is not None:
        g = with_stats(timeline_svg=timeline)(g)

    # 3. Recording (must be last to capture all channels)
    if effective_log_dir is not None:
        g = with_recording(effective_log_dir)(g)

    # If --graph specified, output DOT
    if graph is not None:
        graph.write_text(graph_to_dot(g))

    _run_with_profile(g.run(), profile)


def _parse_duration(value: str) -> float:
    """Parse a duration string like '10s', '5m', '1.5h' into seconds.

    Supported suffixes:
        s, sec, secs, second, seconds - seconds
        m, min, mins, minute, minutes - minutes
        h, hr, hrs, hour, hours - hours

    If no suffix, assumes seconds.
    """
    value = value.strip().lower()

    # Try parsing as a plain number first
    try:
        return float(value)
    except ValueError:
        pass

    # Parse with suffix
    import re

    match = re.match(
        r"^([0-9.]+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)$",
        value,
    )
    if not match:
        raise ValueError(
            f"Invalid duration format: '{value}'. Use formats like '10s', '5m', '1.5h', or just a number for seconds."
        )

    num = float(match.group(1))
    unit = match.group(2)

    if unit.startswith("h"):
        return num * 3600
    elif unit.startswith("m"):
        return num * 60
    else:  # seconds
        return num


@app.command
def playback(
    nodes: tuple[str, ...],
    *,
    from_: Annotated[Path | None, cyclopts.Parameter(name=["--from", "-f"])] = None,
    speed: float = float("inf"),
    start: Annotated[str | None, cyclopts.Parameter(name=["--start", "-s"])] = None,
    end: Annotated[str | None, cyclopts.Parameter(name=["--end", "-e"])] = None,
    log_dir: Path | None = None,
    pickle: bool = False,
    capture_logs: bool = True,
    log_level: str = "INFO",
    log_channel: str = "logs",
    stats: bool = False,
    timeline: Path | None = None,
    graph: Path | None = None,
    profile: bool = False,
) -> None:
    """Play back recorded logs through nodes.

    Parameters
    ----------
    nodes
        One or more node specs in 'module:node1,node2' format.
        These consume channels from the recorded logs.
    from_
        Directory containing log files to play back. Default: latest ~/.tinman/logs/
    speed
        Playback speed multiplier. Use 'inf' for fast-forward (default),
        1.0 for real-time, 2.0 for double speed, etc.
    start
        Start playback at this offset from the beginning of the log.
        Supports formats like '10s', '5m', '1.5h', or just a number for seconds.
    end
        End playback at this offset from the beginning of the log.
        Supports formats like '30s', '2m', '0.5h', or just a number for seconds.
    log_dir
        Directory to log output channels (for recording transformed data).
    pickle
        Enable PickleCodec for arbitrary Python objects (security risk with untrusted data).
    capture_logs
        Capture Python logging output to a channel. Adds a handler to the root logger
        and includes a log capture node in the graph.
    log_level
        Minimum log level to capture when --capture-logs is enabled.
        One of: DEBUG, INFO, WARNING, ERROR, CRITICAL. Default: INFO.
    log_channel
        Channel name for captured logs. Default: "logs".
    stats
        Print channel statistics (message counts and Hz) on exit.
    timeline
        Save a timeline SVG visualization to this path. Implies --stats.
    graph
        Output a Graphviz DOT file of the node graph.
    profile
        Enable cProfile profiling. Saves a .prof file to the current directory.

    Examples
    --------
    $ tinman playback myapp:consumer  # uses latest ~/.tinman/logs/
    $ tinman playback myapp:consumer --from logs/
    $ tinman playback myapp:consumer --from logs/ --speed 1.0
    $ tinman playback myapp:consumer --start 10s --end 30s  # play 10s to 30s
    $ tinman playback myapp:consumer -s 1m -e 2m  # play minute 1 to 2
    $ tinman playback myapp:transform --from logs/ --log-dir processed/
    $ tinman playback myapp:consumer --stats
    $ tinman playback myapp:consumer --timeline timeline.svg
    $ tinman playback myapp:consumer --graph graph.dot
    $ tinman playback myapp:consumer --profile  # profile with cProfile
    """
    # Determine playback directory
    if from_ is None:
        from_ = _get_latest_log_dir()
        if from_ is None:
            print(
                "Error: No log directory specified and no logs found in ~/.tinman/logs/",
                file=sys.stderr,
            )
            sys.exit(1)

    # Parse start/end intervals
    start_offset: float | None = None
    end_offset: float | None = None
    if start is not None:
        try:
            start_offset = _parse_duration(start)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    if end is not None:
        try:
            end_offset = _parse_duration(end)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    if pickle:
        enable_pickle_codec()
    node_list = load_nodes(nodes)

    # Build graph from user nodes
    g = Graph.of(*node_list)

    # Check if logs channel will exist (from capture or recorded)
    has_recorded_logs = (from_ / f"{log_channel}.blog").exists()

    level = getattr(logging, log_level.upper(), logging.INFO)
    # Set root logger level to allow log capture at the specified level
    if capture_logs:
        logging.getLogger().setLevel(level)

    # Apply transforms in order
    # 1. Log capture (if enabled)
    if capture_logs:
        g = with_log_capture(
            channel=log_channel,
            level=level,
            print_logs=True,  # Also print logs we capture
        )(g)
    elif has_recorded_logs:
        # Not capturing, but we have recorded logs - add a printer for them
        from .logging import create_log_printer

        g = Graph(list(g.specs) + [create_log_printer(log_channel, subsystem="logging")], g.timer)

    # 2. Stats
    if stats or timeline is not None:
        g = with_stats(timeline_svg=timeline)(g)

    # 3. Recording if log_dir specified
    if log_dir is not None:
        g = with_recording(log_dir)(g)

    # 4. Playback transform (should be applied last, prepends playback nodes)
    g = with_playback(
        from_,
        speed=speed,
        start_offset=start_offset,
        end_offset=end_offset,
    )(g)

    # If --graph specified, output DOT
    if graph is not None:
        graph.write_text(graph_to_dot(g))

    # Run
    _run_with_profile(g.run(), profile)


@app.command
def logs(
    *,
    from_: Annotated[Path | None, cyclopts.Parameter(name=["--from", "-f"])] = None,
    channel: str = "logs",
    speed: float = float("inf"),
    node: str | None = None,
    level: str = "DEBUG",
) -> None:
    """Play back recorded log messages.

    This command reads log entries from a recorded log directory and prints them
    with colored formatting. Useful for reviewing what happened during a previous run.

    Parameters
    ----------
    from_
        Directory containing log files. Default: latest ~/.tinman/logs/
    channel
        Name of the logs channel. Default: "logs".
    speed
        Playback speed. Use 'inf' (default) for instant playback, or 1.0 for
        real-time playback that respects original timing.
    node
        Filter to show only logs from a specific node name.
    level
        Minimum log level to show (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        Default: DEBUG (show all).

    Examples
    --------
    $ tinman logs  # uses latest ~/.tinman/logs/
    $ tinman logs --from logs/
    $ tinman logs --from logs/ --speed 1.0
    $ tinman logs --from logs/ --node data_processor
    $ tinman logs --from logs/ --level WARNING
    """
    # Determine playback directory
    if from_ is None:
        from_ = _get_latest_log_dir()
        if from_ is None:
            print(
                "Error: No log directory specified and no logs found in ~/.tinman/logs/",
                file=sys.stderr,
            )
            sys.exit(1)

    log_file = from_ / f"{channel}.blog"
    if not log_file.exists():
        print(f"No log file found: {log_file}", file=sys.stderr)
        sys.exit(1)

    min_level = getattr(logging, level.upper(), logging.DEBUG)

    # Use playback with a filtered log printer
    from .logging import create_log_printer

    g = Graph.of(create_log_printer(channel, node_filter=node, min_level=min_level))
    g = with_playback(from_, speed=speed)(g)
    asyncio.run(g.run())


@app.command
def serve(
    nodes: tuple[str, ...],
    *,
    host: str = "localhost",
    port: int = 8765,
    from_: Annotated[Path | None, cyclopts.Parameter(name=["--from", "-f"])] = None,
    speed: float = 1.0,
    log_dir: Path | None = None,
    no_log: bool = False,
    pickle: bool = False,
    capture_logs: bool = True,
    log_level: str = "INFO",
    log_channel: str = "logs",
    stats: bool = False,
    timeline: Path | None = None,
    graph: Path | None = None,
    profile: bool = False,
) -> None:
    """Serve a node graph via WebSocket with run/stop control.

    Starts a WebSocket server that accepts commands to run/stop the graph
    and streams channel data to subscribed clients. Optionally replay
    recorded data with --from.

    Parameters
    ----------
    nodes
        One or more node specs in 'module:node1,node2' format.
    host
        Host to bind the WebSocket server to. Default: localhost.
    port
        Port for the WebSocket server. Default: 8765.
    from_
        Directory containing recorded log files to replay.
    speed
        Playback speed multiplier when using --from. Default: 1.0 (realtime).
    log_dir
        Directory to log all output channels. Default: ~/.tinman/logs/TIMESTAMP/
    no_log
        Disable logging to disk entirely.
    pickle
        Enable PickleCodec for arbitrary Python objects (security risk with untrusted data).
    capture_logs
        Capture Python logging output to a channel.
    log_level
        Minimum log level to capture. Default: INFO.
    log_channel
        Channel name for captured logs. Default: "logs".
    stats
        Print channel statistics on exit.
    timeline
        Save a timeline SVG visualization to this path. Implies --stats.
    graph
        Output a Graphviz DOT file of the node graph.
    profile
        Enable cProfile profiling. Saves a .prof file to the current directory.

    Examples
    --------
    $ tinman serve myapp.nodes:producer,consumer
    $ tinman serve myapp:nodes --port 9000
    $ tinman serve myapp:nodes --host 0.0.0.0 --port 8080  # allow external connections
    $ tinman serve examples.l2_decoder:l2_decoder --from lidar-cap  # replay with web viewer
    $ tinman serve myapp:nodes --profile  # profile with cProfile
    """
    try:
        from .web import GraphController
    except ImportError:
        print(
            "Error: WebSocket support requires 'websockets' and 'msgpack' packages.",
            file=sys.stderr,
        )
        print("Install with: pip install 'tinman[web]'", file=sys.stderr)
        sys.exit(1)

    if pickle:
        enable_pickle_codec()

    # Determine log directory (disable if replaying)
    if no_log or from_ is not None:
        effective_log_dir = None
    elif log_dir is not None:
        effective_log_dir = log_dir
    else:
        _cleanup_old_log_dirs()
        effective_log_dir = _get_default_log_dir()

    node_list = load_nodes(nodes)

    # Build graph from user nodes
    g = Graph.of(*node_list)

    level = getattr(logging, log_level.upper(), logging.INFO)
    if capture_logs:
        logging.getLogger().setLevel(level)

    # Apply transforms in order
    if capture_logs:
        g = with_log_capture(
            channel=log_channel,
            level=level,
            print_logs=True,
        )(g)

    if stats or timeline is not None:
        g = with_stats(timeline_svg=timeline)(g)

    if effective_log_dir is not None:
        g = with_recording(effective_log_dir)(g)

    # Apply playback transform if --from is specified
    if from_ is not None:
        g = with_playback(from_, speed=speed)(g)

    if graph is not None:
        graph.write_text(graph_to_dot(g))

    # Print viewer URLs
    static_dir = Path(__file__).parent / "static"
    viewer_path = static_dir / "viewer.html"
    pointcloud_viewer_path = static_dir / "pointcloud_viewer.html"
    lio_viewer_path = static_dir / "lio_viewer.html"

    if viewer_path.exists():
        print(f"📺 Channel viewer: file://{viewer_path}")

    # Suggest pointcloud viewer if relevant channels exist
    channel_names = g.channel_names
    has_pointclouds = "pointclouds" in channel_names or "lidar" in channel_names
    if pointcloud_viewer_path.exists() and has_pointclouds:
        print(f"🔮 Point cloud viewer: file://{pointcloud_viewer_path}")

    # Suggest LIO viewer if both pose and world_points exist
    if lio_viewer_path.exists() and "pose" in channel_names and "world_points" in channel_names:
        print(f"🎯 LIO viewer: file://{lio_viewer_path}")

    controller = GraphController(g, host=host, port=port)
    _run_with_profile(controller.serve_forever(), profile)


@app.command
def stats(
    *,
    from_: Annotated[Path | None, cyclopts.Parameter(name=["--from", "-f"])] = None,
    pickle: bool = False,
) -> None:
    """Print channel statistics from recorded logs.

    This is a standalone command that plays back all channels in a log directory
    and prints statistics (message counts and Hz) without running any consumer nodes.

    Parameters
    ----------
    from_
        Directory containing log files to analyze. Default: latest ~/.tinman/logs/
    pickle
        Enable PickleCodec for arbitrary Python objects (security risk with untrusted data).

    Examples
    --------
    $ tinman stats  # uses latest ~/.tinman/logs/
    $ tinman stats --from logs/
    $ tinman stats -f webcam_logs/
    """
    # Determine playback directory
    if from_ is None:
        from_ = _get_latest_log_dir()
        if from_ is None:
            print(
                "Error: No log directory specified and no logs found in ~/.tinman/logs/",
                file=sys.stderr,
            )
            sys.exit(1)

    from .stats import run_stats

    if pickle:
        enable_pickle_codec()

    asyncio.run(run_stats(from_))


def main() -> None:
    """Entry point for the CLI."""
    # Add current directory to path so local modules can be imported
    if "" not in sys.path:
        sys.path.insert(0, "")
    app()


if __name__ == "__main__":
    main()
