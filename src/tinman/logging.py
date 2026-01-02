"""Python logging integration for tinman.

This module provides a logging handler that captures Python log records
and outputs them as a tinman channel.

Usage:
    # Option 1: Use the handler directly
    handler = LogHandler()
    logging.getLogger().addHandler(handler)

    # Include handler.node in your graph
    await run([producer, consumer, handler.node])

    # Option 2: Use create_log_capture_node() factory
    handler, node = create_log_capture_node()
    logging.getLogger("myapp").addHandler(handler)
    await run([producer, consumer, node])

    # Option 3: CLI integration (automatic root logger)
    tinman run myapp:nodes --log-dir logs/ --capture-logs

The log records are published as LogEntry dataclasses which can be
serialized efficiently without pickle.

Log records automatically use virtual time from `tinman.timer` when
running under a Graph (the runtime sets up the timer context).
"""

from __future__ import annotations

import asyncio
import logging
import struct
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

from .oblog import Codec
from .pubsub import Out
from .runtime import NodeSpec

# =============================================================================
# Node name tracking (used for log context)
# =============================================================================

_current_node_name: ContextVar[str | None] = ContextVar("current_node_name", default=None)


def get_current_node_name() -> str | None:
    """Get the name of the currently executing node.

    Returns the node name when called from within a running node,
    or None if called outside of node execution.

    This is set automatically when using `with_log_capture()` on a graph.
    """
    return _current_node_name.get()


@contextmanager
def _node_name_context(name: str):
    """Context manager to set the current node name."""
    token = _current_node_name.set(name)
    try:
        yield
    finally:
        _current_node_name.reset(token)


if TYPE_CHECKING:
    from rich.console import Console
    from rich.text import Text

    from .runtime import Graph


@dataclass
class LogEntry:
    """Structured log entry for serialization.

    This captures the essential fields from logging.LogRecord in a
    format that's safe and efficient to serialize.

    Attributes:
        timestamp_ns: Unix timestamp in nanoseconds (from record.created)
        level: Log level (DEBUG=10, INFO=20, WARNING=30, ERROR=40, CRITICAL=50)
        name: Logger name (e.g., "myapp.module")
        message: Formatted log message
        pathname: Source file path (may be None)
        lineno: Line number in source file
        func_name: Function name (may be None)
        exc_text: Formatted exception text (may be None)
        node_name: Name of the tinman node that emitted this log (may be None
                   if logged outside of node execution)
    """

    timestamp_ns: int
    level: int
    name: str
    message: str
    pathname: str | None = None
    lineno: int = 0
    func_name: str | None = None
    exc_text: str | None = None
    node_name: str | None = None

    @classmethod
    def from_record(cls, record: logging.LogRecord) -> LogEntry:
        """Create LogEntry from a logging.LogRecord.

        Args:
            record: Python logging record to convert.

        Returns:
            LogEntry with fields extracted from the record.
        """
        # Format the message (applies % formatting if args present)
        message = record.getMessage()

        # Format exception if present
        exc_text = None
        if record.exc_info:
            import traceback

            exc_text = "".join(traceback.format_exception(*record.exc_info))
        elif record.exc_text:
            exc_text = record.exc_text

        return cls(
            timestamp_ns=int(record.created * 1_000_000_000),
            level=record.levelno,
            name=record.name,
            message=message,
            pathname=record.pathname,
            lineno=record.lineno,
            func_name=record.funcName,
            exc_text=exc_text,
            node_name=get_current_node_name(),
        )

    def format(self, fmt: str = "%(levelname)s:%(name)s:%(message)s") -> str:
        """Format the log entry as a string.

        Args:
            fmt: Format string using logging-style placeholders.
                 Supports: levelname, name, message, pathname, lineno,
                 funcName, node_name

        Returns:
            Formatted log string.
        """
        level_name = logging.getLevelName(self.level)
        result = fmt % {
            "levelname": level_name,
            "name": self.name,
            "message": self.message,
            "pathname": self.pathname or "",
            "lineno": self.lineno,
            "funcName": self.func_name or "",
            "node_name": self.node_name or "",
        }
        if self.exc_text:
            result = f"{result}\n{self.exc_text}"
        return result


class LogEntryCodec(Codec[LogEntry]):
    """Efficient codec for LogEntry serialization.

    Binary format:
        - timestamp_ns: int64 (8 bytes)
        - level: int32 (4 bytes)
        - lineno: int32 (4 bytes)
        - name_len: uint32 (4 bytes)
        - message_len: uint32 (4 bytes)
        - pathname_len: uint32 (4 bytes, 0 = None)
        - func_name_len: uint32 (4 bytes, 0 = None)
        - exc_text_len: uint32 (4 bytes, 0 = None)
        - node_name_len: uint32 (4 bytes, 0 = None)
        - name: bytes
        - message: bytes
        - pathname: bytes (if present)
        - func_name: bytes (if present)
        - exc_text: bytes (if present)
        - node_name: bytes (if present)
    """

    _HEADER = struct.Struct("<qiiIIIIII")  # 44 bytes header (added node_name_len)

    def encode(self, item: LogEntry) -> bytes:
        name_bytes = item.name.encode("utf-8")
        message_bytes = item.message.encode("utf-8")
        pathname_bytes = item.pathname.encode("utf-8") if item.pathname else b""
        func_name_bytes = item.func_name.encode("utf-8") if item.func_name else b""
        exc_text_bytes = item.exc_text.encode("utf-8") if item.exc_text else b""
        node_name_bytes = item.node_name.encode("utf-8") if item.node_name else b""

        header = self._HEADER.pack(
            item.timestamp_ns,
            item.level,
            item.lineno,
            len(name_bytes),
            len(message_bytes),
            len(pathname_bytes),
            len(func_name_bytes),
            len(exc_text_bytes),
            len(node_name_bytes),
        )

        return (
            header
            + name_bytes
            + message_bytes
            + pathname_bytes
            + func_name_bytes
            + exc_text_bytes
            + node_name_bytes
        )

    def decode(self, data: bytes | memoryview) -> LogEntry:
        if isinstance(data, memoryview):
            data = bytes(data)

        (
            timestamp_ns,
            level,
            lineno,
            name_len,
            message_len,
            pathname_len,
            func_name_len,
            exc_text_len,
            node_name_len,
        ) = self._HEADER.unpack_from(data, 0)

        offset = self._HEADER.size
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        message = data[offset : offset + message_len].decode("utf-8")
        offset += message_len
        pathname = data[offset : offset + pathname_len].decode("utf-8") if pathname_len else None
        offset += pathname_len
        func_name = data[offset : offset + func_name_len].decode("utf-8") if func_name_len else None
        offset += func_name_len
        exc_text = data[offset : offset + exc_text_len].decode("utf-8") if exc_text_len else None
        offset += exc_text_len
        node_name = data[offset : offset + node_name_len].decode("utf-8") if node_name_len else None

        return LogEntry(
            timestamp_ns=timestamp_ns,
            level=level,
            name=name,
            message=message,
            pathname=pathname,
            lineno=lineno,
            func_name=func_name,
            exc_text=exc_text,
            node_name=node_name,
        )


class LogHandler(logging.Handler):
    """Logging handler that queues records for a tinman node.

    This handler captures log records and puts them in an asyncio queue.
    The associated node reads from the queue and publishes LogEntry objects.

    The node automatically installs the timer log factory so that Python log
    records use virtual time when running under a Graph with a custom timer
    (e.g., during playback).

    Example:
        >>> handler = LogHandler(channel="logs", level=logging.INFO)
        >>> logging.getLogger().addHandler(handler)
        >>>
        >>> # Include in your node graph
        >>> await run([my_producer, my_consumer, handler.node])

    Attributes:
        channel: Output channel name for log entries
    """

    def __init__(
        self,
        channel: str = "logs",
        level: int = logging.NOTSET,
        maxsize: int = 1000,
        subsystem: str | None = None,
    ):
        """Initialize the log handler.

        Args:
            channel: Output channel name for log entries.
            level: Minimum log level to capture (default: NOTSET = all levels).
            maxsize: Maximum queue size before blocking (default: 1000).
            subsystem: Subsystem identifier for visualization (e.g., "logging").
        """
        super().__init__(level)
        self.channel = channel
        self.subsystem = subsystem
        self._queue: asyncio.Queue[LogEntry | None] = asyncio.Queue(maxsize=maxsize)
        self._closed = False
        self._attached_logger: logging.Logger | None = None  # Track for cleanup

        # Create the node as a NodeSpec to avoid annotation evaluation issues
        self.node = self._create_node_spec()

    def _create_node_spec(self) -> NodeSpec:
        """Create the NodeSpec for this handler."""
        handler = self  # capture self for cleanup
        queue = self._queue
        channel = self.channel

        async def log_capture_node(output: Out[LogEntry]) -> None:
            """Node that publishes captured log records.

            Uses virtual time via tinman.timer context (set by runtime).
            """
            # Reset handler state for re-runs
            handler._closed = False
            # Clear any stale entries from previous runs
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

            # Re-attach to logger if previously detached
            if handler._attached_logger is None and hasattr(handler, "_original_logger_arg"):
                handler.attach_to(handler._original_logger_arg)

            # Install timer log factory for virtual timestamps
            install_timer_log_factory()
            try:
                while True:
                    entry = await queue.get()
                    if entry is None:
                        break
                    await output.publish(entry)
            finally:
                uninstall_timer_log_factory()
                handler._cleanup()

        # Set a nice name for debugging
        log_capture_node.__name__ = f"log_capture[{channel}]"
        log_capture_node.__qualname__ = log_capture_node.__name__

        return NodeSpec(
            node_fn=log_capture_node,
            inputs={},
            outputs={"output": (channel, LogEntryCodec())},
            all_channels_param=None,
            daemon=True,  # Don't block shutdown - cancel when main nodes complete
            name=f"log_capture[{channel}]",
            subsystem=self.subsystem,
        )

    def emit(self, record: logging.LogRecord) -> None:
        """Handle a log record by queueing it for the node.

        This is called by the logging framework. It converts the record
        to a LogEntry and puts it in the queue.

        Args:
            record: Log record from the logging framework.
        """
        if self._closed:
            return

        try:
            entry = LogEntry.from_record(record)
            # Use put_nowait to avoid blocking the logging call
            # If queue is full, we drop the log entry (better than blocking)
            try:
                self._queue.put_nowait(entry)
            except asyncio.QueueFull:
                # Queue full - drop this entry to avoid blocking
                pass
        except Exception:
            # Don't let logging errors crash the application
            self.handleError(record)

    def attach_to(self, logger: logging.Logger | str | None) -> None:
        """Attach this handler to a logger.

        Args:
            logger: Logger to attach to. Can be:
                - None: Attach to root logger
                - str: Get logger by name and attach
                - Logger: Attach to this logger
        """
        if logger is None:
            target = logging.getLogger()
        elif isinstance(logger, str):
            target = logging.getLogger(logger)
        else:
            target = logger
        target.addHandler(self)
        self._attached_logger = target
        self._original_logger_arg = logger  # Store original arg for re-attachment

    def _cleanup(self) -> None:
        """Remove handler from logger. Called by node on shutdown."""
        if self._attached_logger is not None:
            self._attached_logger.removeHandler(self)
            self._attached_logger = None
        # Don't call close() - keep handler usable for re-runs

    def close(self) -> None:
        """Close the handler and signal the node to stop."""
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        super().close()


def create_log_capture_node(
    channel: str = "logs",
    level: int = logging.NOTSET,
    logger: logging.Logger | str | None = None,
    maxsize: int = 1000,
) -> tuple[LogHandler, NodeSpec]:
    """Create a log handler and capture node pair.

    This is a convenience factory that creates both the handler and node,
    optionally attaching the handler to a logger.

    Args:
        channel: Output channel name for log entries.
        level: Minimum log level to capture (default: NOTSET = all levels).
        logger: Logger to attach handler to. Can be:
            - None: Don't attach (you'll attach manually)
            - str: Get logger by name and attach
            - Logger: Attach to this logger
        maxsize: Maximum queue size before dropping entries.

    Returns:
        Tuple of (handler, node) where:
            - handler: LogHandler to attach to loggers
            - node: NodeSpec to include in your node graph

    Example:
        >>> # Capture all logs from "myapp" logger
        >>> handler, node = create_log_capture_node(logger="myapp")
        >>> await run([producer, consumer, node], log_dir=Path("logs"))

        >>> # Manual handler attachment
        >>> handler, node = create_log_capture_node()
        >>> logging.getLogger("myapp.module1").addHandler(handler)
        >>> logging.getLogger("myapp.module2").addHandler(handler)
        >>> await run([producer, consumer, node])
    """
    handler = LogHandler(channel=channel, level=level, maxsize=maxsize)

    if logger is not None:
        if isinstance(logger, str):
            logger = logging.getLogger(logger)
        logger.addHandler(handler)

    return handler, handler.node


# =============================================================================
# Timer-aware LogRecord factory
# =============================================================================

# Store the original factory so we can restore it
_original_log_record_factory: Callable[..., logging.LogRecord] | None = None


class TimerLogRecord(logging.LogRecord):
    """LogRecord that uses tinman.timer for timestamps instead of time.time().

    This allows log records to use virtual time during playback, ensuring
    that logged timestamps match the simulation time rather than wall clock.

    Always uses tinman.timer.time_ns() which returns the appropriate time
    based on the current timer context (real time or virtual playback time).
    """

    def __init__(
        self,
        name: str,
        level: int,
        pathname: str,
        lineno: int,
        msg: object,
        args: tuple,
        exc_info: tuple | None,
        func: str | None = None,
        sinfo: str | None = None,
    ):
        # Get time from tinman.timer before calling super().__init__
        # which would set self.created from time.time()
        from . import timer as timer_module

        timer_time_ns = timer_module.time_ns()
        timer_time = timer_time_ns / 1_000_000_000

        super().__init__(name, level, pathname, lineno, msg, args, exc_info, func, sinfo)

        # Override the timestamp with virtual time
        self.created = timer_time
        self.msecs = (timer_time - int(timer_time)) * 1000
        # logging._startTime is the time when the logging module was loaded
        start_time: float = getattr(logging, "_startTime", self.created)
        self.relativeCreated = (timer_time - start_time) * 1000


def _timer_log_record_factory(
    name: str,
    level: int,
    pathname: str,
    lineno: int,
    msg: object,
    args: tuple,
    exc_info: tuple | None,
    func: str | None = None,
    sinfo: str | None = None,
) -> logging.LogRecord:
    """Factory function that creates TimerLogRecord instances."""
    return TimerLogRecord(name, level, pathname, lineno, msg, args, exc_info, func, sinfo)


def install_timer_log_factory() -> None:
    """Install a log record factory that uses tinman.timer for timestamps.

    After calling this, all new LogRecord instances will use `tinman.timer.time_ns()`
    for their `created` timestamp instead of `time.time()`. The timer module
    automatically uses the correct timer based on the current context (real time
    for live execution, virtual time during playback).

    This is useful during playback to ensure log timestamps match virtual time.

    Example:
        >>> from tinman.logging import install_timer_log_factory
        >>>
        >>> install_timer_log_factory()
        >>>
        >>> # Now logging uses virtual time when running under a Graph
        >>> logging.info("This message has virtual timestamp")

    Note:
        Call `uninstall_timer_log_factory()` to restore normal behavior.
        Or use `timer_log_context()` as a context manager.
    """
    global _original_log_record_factory

    if _original_log_record_factory is None:
        _original_log_record_factory = logging.getLogRecordFactory()

    logging.setLogRecordFactory(_timer_log_record_factory)


def uninstall_timer_log_factory() -> None:
    """Restore the original log record factory.

    Call this after playback is complete to restore normal timestamp behavior.
    """
    global _original_log_record_factory

    if _original_log_record_factory is not None:
        logging.setLogRecordFactory(_original_log_record_factory)
        _original_log_record_factory = None


@contextmanager
def timer_log_context():
    """Context manager that temporarily installs a timer-aware log factory.

    Use this to ensure log records use virtual time within a specific scope,
    automatically restoring the original factory on exit.

    Yields:
        None

    Example:
        >>> with timer_log_context():
        ...     logging.info("Uses virtual time based on current timer context")
        >>> logging.info("Uses wall clock time again")
    """
    install_timer_log_factory()
    try:
        yield
    finally:
        uninstall_timer_log_factory()


# =============================================================================
# Transform function for Graph API
# =============================================================================


def with_log_capture(
    channel: str = "logs",
    level: int = logging.INFO,
    logger: logging.Logger | str | None = None,
    print_logs: bool = False,
) -> Callable:
    """Add Python log capture to a graph.

    Creates a LogHandler and attaches it to capture Python log records,
    publishing them as LogEntry objects on a channel.

    Args:
        channel: Channel name for log output. Default: "logs".
        level: Minimum log level to capture. Default: logging.INFO.
        logger: Logger to attach to. None = root logger, str = logger name.
        print_logs: If True, also add a log printer node.

    Returns:
        A transform function that adds log capture to a graph.

    Example:
        >>> from tinman import Graph
        >>> from tinman.logging import with_log_capture
        >>>
        >>> graph = Graph.of(producer, consumer)
        >>> graph = with_log_capture(print_logs=True)(graph)
        >>> await graph.run()
        >>> from tinman.logging import with_log_capture
        >>>
        >>> graph = Graph.of(producer, consumer)
        >>> graph = with_log_capture(print_logs=True)(graph)
        >>> await graph.run()
    """

    def transform(g: Graph) -> Graph:
        from dataclasses import replace

        from .runtime import Graph

        handler = LogHandler(channel=channel, level=level, subsystem="logging")

        # Attach to logger (handler will auto-cleanup when node shuts down)
        handler.attach_to(logger)

        # Wrap all node functions to set current node name
        def wrap_spec(spec: NodeSpec) -> NodeSpec:
            original_fn = spec.node_fn
            node_name = spec.name or original_fn.__name__

            @wraps(original_fn)
            async def wrapped(**kwargs):
                with _node_name_context(node_name):
                    return await original_fn(**kwargs)

            return replace(spec, node_fn=wrapped)

        wrapped_specs = [wrap_spec(s) for s in g.specs]

        # Collect additional nodes (these don't need wrapping - they're logging nodes)
        extra_nodes = [handler.node]

        # Add printer node if requested
        if print_logs:
            extra_nodes.append(create_log_printer(channel, subsystem="logging"))

        return Graph(wrapped_specs + extra_nodes, g.timer)

    return transform


@contextmanager
def log_capture_context(
    enabled: bool = True,
    channel: str = "logs",
    level: int = logging.INFO,
):
    """Context manager for capturing Python logs to a tinman channel.

    Sets up a LogHandler on the root logger and yields a list containing
    the handler's node. If disabled, yields an empty list.

    Note: Log timestamps use virtual time when running under a Graph (the
    runtime sets up the timer context automatically).

    Args:
        enabled: If False, yields empty list and does nothing. Default: True.
        channel: Channel name for log output. Default: "logs".
        level: Minimum log level to capture. Default: logging.INFO.

    Yields:
        List containing the handler's node, or empty list if disabled.

    Example:
        >>> with log_capture_context(capture_logs) as log_nodes:
        ...     nodes = [producer, consumer, *log_nodes]
        ...     asyncio.run(run(nodes, log_dir="logs/"))

    Note:
        The handler is automatically cleaned up when the node shuts down,
        so the context manager just provides the node list.
    """
    if not enabled:
        yield []
        return

    handler = LogHandler(
        channel=channel,
        level=level,
    )
    # Attach to root logger - handler will auto-cleanup when node shuts down
    handler.attach_to(None)
    yield [handler.node]


def _node_color(name: str) -> str:
    """Generate a consistent color for a node name.

    Uses HSL with fixed saturation/lightness and hue based on hash of name.
    """
    import colorsys
    import hashlib

    # Use md5 for consistent cross-platform hash
    h_bytes = hashlib.md5(name.encode()).digest()
    hue = h_bytes[0] / 255.0
    # HLS: hue, lightness, saturation - medium lightness for visibility
    r, g, b = colorsys.hls_to_rgb(hue, 0.5, 0.5)
    return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"


# Single-letter level indicators with colors
LEVEL_CHARS = {
    logging.DEBUG: ("D", "dim"),
    logging.INFO: ("I", "green"),
    logging.WARNING: ("W", "yellow"),
    logging.ERROR: ("E", "red"),
    logging.CRITICAL: ("C", "red bold"),
}


def format_log_entry(
    entry: LogEntry,
    console: Console,
    *,
    node_filter: str | None = None,
    min_level: int = logging.DEBUG,
) -> Text | None:
    """Format a log entry as Rich Text for console output.

    Args:
        entry: The log entry to format.
        console: Rich Console instance (unused but kept for consistency).
        node_filter: If set, only show logs from this node name.
        min_level: Minimum log level to show.

    Returns:
        Rich Text object, or None if filtered out.
    """
    from datetime import datetime

    from rich.text import Text

    # Apply filters
    if node_filter is not None and entry.node_name != node_filter:
        return None
    if entry.level < min_level:
        return None

    level_char, level_style = LEVEL_CHARS.get(entry.level, ("?", "white"))
    timestamp = datetime.fromtimestamp(entry.timestamp_ns / 1_000_000_000)
    time_str = timestamp.strftime("%H:%M:%S.%f")[:]  # Trim to milliseconds

    text = Text()
    # text.append("[", style="blue")
    text.append(time_str, style="dim")
    text.append("·", style="blue")
    text.append(level_char, style=level_style)
    text.append("·", style="blue")
    if entry.node_name:
        node_style = _node_color(entry.node_name)
        text.append(f"{entry.node_name}", style=node_style)
    text.append("❳ ", style="blue")
    text.append(entry.message)

    if entry.exc_text:
        text.append("\n")
        text.append(entry.exc_text, style="red")

    return text


def create_log_printer(
    channel: str = "logs",
    *,
    node_filter: str | None = None,
    min_level: int = logging.DEBUG,
    subsystem: str | None = None,
) -> NodeSpec:
    """Create a daemon node that prints log entries from a channel.

    Args:
        channel: Channel name to subscribe to. Default: "logs".
        node_filter: If set, only show logs from this node name.
        min_level: Minimum log level to show. Default: DEBUG (show all).
        subsystem: Subsystem identifier for visualization (e.g., "logging").

    Returns:
        A NodeSpec (daemon) that prints log entries with colored severity.

    Example:
        >>> # Auto-attach to print captured logs
        >>> nodes = [producer, consumer, log_handler.node, create_log_printer()]
        >>> await run(nodes)
    """
    from rich.console import Console

    from .pubsub import In

    console = Console()

    async def log_printer_node(logs: In[LogEntry]) -> None:
        """Print log entries as they arrive."""
        async for entry in logs:
            text = format_log_entry(entry, console, node_filter=node_filter, min_level=min_level)
            if text:
                console.print(text)

    return NodeSpec(
        node_fn=log_printer_node,
        inputs={"logs": (channel, 100)},  # Larger queue to avoid blocking
        outputs={},
        all_channels_param=None,
        daemon=True,
        name=f"log_printer[{channel}]",
        subsystem=subsystem,
    )


# Convenience for getting the codec
LOG_CODEC = LogEntryCodec()
