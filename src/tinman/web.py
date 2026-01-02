"""WebSocket server for controlling and streaming a Graph.

GraphController is a WebSocket server that takes ownership of a Graph and
manages its lifecycle via WebSocket commands. Clients can query channels,
start/stop execution, and subscribe to data streams.

Protocol:
    Client -> Server (JSON text frames):
        {"run": true}                         # Start graph execution
        {"stop": true}                        # Stop graph execution
        {"subscribe": ["channel1", "channel2"]}  # Subscribe to channels
        {"unsubscribe": ["channel1"]}         # Unsubscribe from channels

    Server -> Client (JSON text frames):
        {"channels": ["ch1", ...], "status": "idle"}  # Sent on connect
        {"status": "idle"|"running"|"stopped", "error": "..."}  # State updates
        {"subscribed": [...], "channels": [...]}  # Subscription confirmation

    Server -> Client (binary frames):
        MessagePack-encoded data:
        {
            "channel": "pointclouds",
            "timestamp": 1234567890123,  # nanoseconds
            "data": { ... }  # numpy arrays as ext type 1
        }

Usage:
    from tinman import Graph
    from tinman.web import GraphController

    graph = Graph.of(producer, transformer, consumer)
    controller = GraphController(graph, port=8765)
    await controller.serve_forever()

    # Client controls execution:
    # ws.send(JSON.stringify({subscribe: ['pointclouds']}));
    # ws.send(JSON.stringify({run: true}));
    # ... data flows ...
    # ws.send(JSON.stringify({stop: true}));
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .pubsub import In

if TYPE_CHECKING:
    from .runtime import Graph

_logger = logging.getLogger(__name__)


@dataclass
class _Client:
    """A connected WebSocket client."""

    websocket: Any
    subscriptions: set[str]
    queue: asyncio.Queue[bytes]


ControllerState = Literal["idle", "running", "stopped"]


class GraphController:
    """WebSocket server that controls a Graph's lifecycle.

    Takes ownership of a Graph and manages its execution via WebSocket commands.
    Clients can query channels (before running), start/stop execution, subscribe
    to data streams, and re-run after stopping.

    State machine:
        IDLE -> (run) -> RUNNING -> (stop/complete/error) -> STOPPED -> (run) -> ...

    Example:
        >>> graph = Graph.of(producer, consumer)
        >>> controller = GraphController(graph, port=8765)
        >>> await controller.serve_forever()
    """

    def __init__(
        self,
        graph: Graph,
        host: str = "localhost",
        port: int = 8765,
        max_queue_size: int = 100,
    ):
        """Initialize the graph controller.

        Args:
            graph: The Graph to control.
            host: Host to bind to (default: localhost).
            port: Port to listen on (default: 8765).
            max_queue_size: Max queued messages per client before dropping.
        """
        self._graph = graph
        self._channel_names = list(graph.channel_names)
        self.host = host
        self.port = port
        self.max_queue_size = max_queue_size

        self._server: Any = None
        self._clients: dict[Any, _Client] = {}
        self._clients_lock = asyncio.Lock()

        self._state: ControllerState = "idle"
        self._run_task: asyncio.Task[None] | None = None
        self._last_error: str | None = None

    @property
    def state(self) -> ControllerState:
        """Current execution state."""
        return self._state

    @property
    def channel_names(self) -> list[str]:
        """Available channel names."""
        return self._channel_names

    @property
    def client_count(self) -> int:
        """Number of connected clients."""
        return len(self._clients)

    async def start(self) -> None:
        """Start the WebSocket server (but not the graph)."""
        try:
            import websockets
        except ImportError:
            raise ImportError(
                "websockets package not installed. Install with: pip install 'tinman[web]'"
            )

        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port,
        )
        _logger.info(f"GraphController listening on ws://{self.host}:{self.port}")
        print(f"🌐 GraphController listening on ws://{self.host}:{self.port}")
        print(f"📡 Channels: {', '.join(self._channel_names)}")
        print("⏳ Waiting for client to send 'run' command...")

    async def stop(self) -> None:
        """Stop the server and any running graph."""
        await self._stop_graph()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        """Start the server and run until cancelled."""
        await self.start()
        try:
            await asyncio.Future()  # Run forever
        finally:
            await self.stop()

    async def _handle_client(self, websocket: Any) -> None:
        """Handle a WebSocket client connection."""
        client = _Client(
            websocket=websocket,
            subscriptions=set(),
            queue=asyncio.Queue(maxsize=self.max_queue_size),
        )

        async with self._clients_lock:
            self._clients[websocket] = client

        _logger.debug(f"Client connected: {websocket.remote_address}")

        # Send initial state
        try:
            await websocket.send(
                json.dumps({"channels": self._channel_names, "status": self._state})
            )
        except Exception:
            pass

        try:

            async def sender() -> None:
                while True:
                    msg = await client.queue.get()
                    try:
                        await websocket.send(msg)
                    except Exception:
                        break

            async def receiver() -> None:
                async for message in websocket:
                    await self._handle_message(client, message)

            sender_task = asyncio.create_task(sender())
            try:
                await receiver()
            finally:
                sender_task.cancel()

        finally:
            async with self._clients_lock:
                del self._clients[websocket]
            _logger.debug(f"Client disconnected: {websocket.remote_address}")

    async def _handle_message(self, client: _Client, message: str) -> None:
        """Handle a command from a client."""
        try:
            cmd = json.loads(message)
        except json.JSONDecodeError:
            await self._send(client, {"error": "Invalid JSON"})
            return

        if "run" in cmd:
            if self._state == "running":
                await self._send(client, {"error": "Already running", "status": self._state})
            else:
                await self._start_graph()
                await self._broadcast_status()

        if "stop" in cmd:
            if self._state != "running":
                await self._send(client, {"error": "Not running", "status": self._state})
            else:
                await self._stop_graph()
                await self._broadcast_status()

        if "subscribe" in cmd:
            valid = set(cmd["subscribe"]) & set(self._channel_names)
            client.subscriptions |= valid
            await self._send(
                client,
                {
                    "subscribed": list(client.subscriptions),
                    "channels": self._channel_names,
                },
            )

        if "unsubscribe" in cmd:
            client.subscriptions -= set(cmd["unsubscribe"])
            await self._send(client, {"subscribed": list(client.subscriptions)})

    async def _send(self, client: _Client, msg: dict) -> None:
        """Send JSON to a client."""
        try:
            await client.websocket.send(json.dumps(msg))
        except Exception:
            pass

    async def _broadcast_status(self) -> None:
        """Broadcast status to all clients."""
        msg: dict[str, Any] = {"status": self._state}
        if self._last_error:
            msg["error"] = self._last_error

        async with self._clients_lock:
            for client in self._clients.values():
                await self._send(client, msg)

    async def _start_graph(self) -> None:
        """Start the graph."""
        self._state = "running"
        self._last_error = None
        self._run_task = asyncio.create_task(self._run_graph_monitored())

    async def _stop_graph(self) -> None:
        """Stop the graph."""
        if self._run_task and not self._run_task.done():
            self._run_task.cancel()
            try:
                await self._run_task
            except asyncio.CancelledError:
                pass
        self._run_task = None
        self._state = "stopped"

    async def _run_graph_monitored(self) -> None:
        """Run graph and update state on completion/error."""
        try:
            extended = self._with_streaming(self._graph)
            await extended.run(install_signal_handlers=False)
            self._state = "stopped"
            await self._broadcast_status()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._state = "stopped"
            self._last_error = str(e)
            _logger.exception("Graph error")
            await self._broadcast_status()

    def _with_streaming(self, graph: Graph) -> Graph:
        """Add streaming node to graph."""
        from .runtime import Graph, NodeSpec

        async def streamer(channels: dict[str, In]) -> None:
            async with asyncio.TaskGroup() as tg:
                for name, ch in channels.items():
                    tg.create_task(self._broadcast_channel(name, ch))

        spec = NodeSpec(
            node_fn=streamer,
            inputs={},
            outputs={},
            all_channels_param="channels",
            daemon=True,
            name="_websocket_streamer",
            subsystem="web",
        )
        return Graph(list(graph.specs) + [spec], graph.timer)

    def _encode(self, channel: str, timestamp_ns: int, data: Any) -> bytes:
        """Encode message with msgpack."""
        import msgpack

        from .codecs.msgpack import _default_encoder

        return msgpack.packb(
            {"channel": channel, "timestamp": timestamp_ns, "data": data},
            default=_default_encoder,
            use_bin_type=True,
        )

    async def _broadcast_channel(self, name: str, channel: In) -> None:
        """Broadcast channel data to subscribed clients."""
        async for timestamp_ns, data in channel.with_time():
            msg = self._encode(name, timestamp_ns, data)

            async with self._clients_lock:
                for client in self._clients.values():
                    if name in client.subscriptions:
                        try:
                            client.queue.put_nowait(msg)
                        except asyncio.QueueFull:
                            pass  # Drop for slow clients
