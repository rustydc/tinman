"""WebSocket server for streaming channel data to web clients.

This module provides a WebSocket server that streams channel data using
MessagePack serialization with numpy array support.

Protocol:
    Client -> Server (JSON text frames):
        {"subscribe": ["channel1", "channel2"]}
        {"unsubscribe": ["channel1"]}
    
    Server -> Client (binary frames):
        MessagePack-encoded message:
        {
            "channel": "pointclouds",
            "timestamp": 1234567890123,  # nanoseconds
            "data": { ... }  # channel data (numpy arrays as ext type 1)
        }

Usage:
    from tinman.web import WebSocketServer
    
    # Create and start server
    server = WebSocketServer(port=8765)
    await server.start()
    
    # Optionally wait for a client to connect
    await server.wait_for_connection()
    
    # Run as part of a graph
    await Graph.of(producer, consumer, server.run).run()
    
    # Client JS (using @msgpack/msgpack):
    # const ws = new WebSocket('ws://localhost:8765');
    # ws.binaryType = 'arraybuffer';
    # ws.onmessage = (e) => {
    #     const msg = decode(new Uint8Array(e.data));
    #     console.log(msg.channel, msg.data);
    # };
    # ws.send(JSON.stringify({subscribe: ['pointclouds']}));
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

from .pubsub import In

_logger = logging.getLogger(__name__)


@dataclass
class _Client:
    """Represents a connected WebSocket client."""
    websocket: Any  # websockets.WebSocketServerProtocol
    subscriptions: set[str]
    queue: asyncio.Queue[bytes]


class WebSocketServer:
    """WebSocket server for streaming tinman channel data to web clients.
    
    This server uses MessagePack for efficient binary serialization,
    with a custom extension type for numpy arrays.
    
    Example:
        >>> server = WebSocketServer(port=8765)
        >>> await server.start()
        >>> print("Waiting for viewer...")
        >>> await server.wait_for_connection()
        >>> print("Connected!")
        >>> await Graph.of(producer, consumer, server.run).run()
    
    The server can also be used without waiting:
        >>> server = WebSocketServer(port=8765)
        >>> await server.start()
        >>> await Graph.of(producer, consumer, server.run).run()
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8765,
        max_queue_size: int = 100,
    ):
        """Initialize WebSocket server.
        
        Args:
            host: Host to bind to (default: localhost).
            port: Port to listen on (default: 8765).
            max_queue_size: Max queued messages per client before dropping.
        """
        self.host = host
        self.port = port
        self.max_queue_size = max_queue_size
        
        self._server: Any = None  # websockets server
        self._clients: dict[Any, _Client] = {}
        self._clients_lock = asyncio.Lock()
        self._connected = asyncio.Event()
        self._subscribed = asyncio.Event()  # Set when any client subscribes
        self._channels: dict[str, In] = {}
        self._started = False
    
    async def start(self) -> None:
        """Start the WebSocket server.
        
        Call this before running the graph. The server will begin
        accepting connections immediately.
        """
        try:
            import websockets
        except ImportError:
            raise ImportError(
                "websockets package not installed. "
                "Install with: pip install 'tinman[web]'"
            )
        
        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port,
        )
        self._started = True
        _logger.info(f"WebSocket server listening on ws://{self.host}:{self.port}")
        print(f"🌐 WebSocket server listening on ws://{self.host}:{self.port}")
    
    async def stop(self) -> None:
        """Stop the WebSocket server."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            self._started = False
    
    async def wait_for_connection(self) -> None:
        """Wait for the first client to connect.
        
        Blocks until at least one client connects to the server.
        """
        await self._connected.wait()
    
    async def wait_for_subscription(self) -> None:
        """Wait for a client to subscribe to any channel.
        
        Blocks until at least one client subscribes to a channel.
        This is more useful than wait_for_connection() because it
        ensures the client is ready to receive data.
        """
        await self._subscribed.wait()
    
    @property
    def is_connected(self) -> bool:
        """Return True if at least one client is connected."""
        return self._connected.is_set()
    
    @property
    def client_count(self) -> int:
        """Return the number of connected clients."""
        return len(self._clients)
    
    async def _handle_client(self, websocket: Any) -> None:
        """Handle a single WebSocket client connection."""
        client = _Client(
            websocket=websocket,
            subscriptions=set(),
            queue=asyncio.Queue(maxsize=self.max_queue_size),
        )
        
        async with self._clients_lock:
            self._clients[websocket] = client
            if not self._connected.is_set():
                self._connected.set()
        
        _logger.debug(f"WebSocket client connected: {websocket.remote_address}")
        
        # Send available channels immediately
        if self._channels:
            try:
                await websocket.send(json.dumps({
                    "available": list(self._channels.keys()),
                }))
            except Exception:
                pass
        
        try:
            # Task to send queued messages
            async def sender() -> None:
                while True:
                    msg = await client.queue.get()
                    try:
                        await websocket.send(msg)
                    except Exception:
                        break
            
            # Task to receive commands
            async def receiver() -> None:
                async for message in websocket:
                    try:
                        cmd = json.loads(message)
                        if "subscribe" in cmd:
                            new_subs = set(cmd["subscribe"])
                            valid_subs = new_subs & set(self._channels.keys())
                            client.subscriptions |= valid_subs
                            # Signal that a client has subscribed
                            if valid_subs and not self._subscribed.is_set():
                                self._subscribed.set()
                            # Send confirmation with available channels
                            await websocket.send(json.dumps({
                                "subscribed": list(valid_subs),
                                "available": list(self._channels.keys()),
                            }))
                            _logger.debug(f"Client subscribed to: {valid_subs}")
                        if "unsubscribe" in cmd:
                            unsubs = set(cmd["unsubscribe"])
                            client.subscriptions -= unsubs
                            await websocket.send(json.dumps({
                                "unsubscribed": list(unsubs),
                            }))
                    except json.JSONDecodeError:
                        await websocket.send(json.dumps({"error": "Invalid JSON"}))
            
            # Run both tasks
            sender_task = asyncio.create_task(sender())
            try:
                await receiver()
            finally:
                sender_task.cancel()
                
        finally:
            async with self._clients_lock:
                del self._clients[websocket]
            _logger.debug(f"WebSocket client disconnected: {websocket.remote_address}")
    
    def _encode_message(self, channel: str, timestamp_ns: int, data: Any) -> bytes:
        """Encode a message using msgpack with numpy extension."""
        import msgpack
        from .codecs.msgpack import _default_encoder
        
        message = {
            "channel": channel,
            "timestamp": timestamp_ns,
            "data": data,
        }
        
        return msgpack.packb(message, default=_default_encoder, use_bin_type=True)
    
    async def _broadcast_channel(self, channel_name: str, channel: In) -> None:
        """Read from a channel and broadcast to subscribed clients."""
        async for timestamp_ns, data in channel.with_time():
            # Encode message once
            msg = self._encode_message(channel_name, timestamp_ns, data)
            
            # Send to all subscribed clients
            async with self._clients_lock:
                for client in self._clients.values():
                    if channel_name in client.subscriptions:
                        try:
                            client.queue.put_nowait(msg)
                        except asyncio.QueueFull:
                            # Drop message for slow client
                            pass
    
    async def run(self, channels: dict[str, In]) -> None:
        """Node method - broadcasts all channels to subscribed clients.
        
        This is designed to be used as a tinman node. It receives all
        channels in the graph and broadcasts them to WebSocket clients.
        
        Args:
            channels: Dict of channel name -> In channel (injected by runtime)
        """
        if not self._started:
            raise RuntimeError(
                "WebSocket server not started. Call await server.start() first."
            )
        
        # Store channels for subscription validation
        self._channels = channels
        
        # Send available channels to all connected clients
        async with self._clients_lock:
            for client in self._clients.values():
                try:
                    await client.websocket.send(json.dumps({
                        "available": list(channels.keys()),
                    }))
                except Exception:
                    pass
        
        # Start broadcast tasks for all channels
        async with asyncio.TaskGroup() as tg:
            for channel_name, channel in channels.items():
                tg.create_task(self._broadcast_channel(channel_name, channel))
    
    def as_node(self) -> "NodeSpec":
        """Return a NodeSpec for this server.
        
        This allows the server to be added to a graph like any other node.
        
        Example:
            >>> server = WebSocketServer(port=8765)
            >>> await server.start()
            >>> graph = Graph.of(producer, consumer, server.as_node())
            >>> await graph.run()
        """
        from .runtime import NodeSpec
        
        return NodeSpec(
            node_fn=self.run,
            inputs={},
            outputs={},
            all_channels_param="channels",
            daemon=True,
            name="websocket_server",
        )


def create_websocket_server(
    port: int = 8765,
    host: str = "localhost",
    max_queue_size: int = 100,
) -> "NodeSpec":
    """Create a WebSocket server node (convenience function).
    
    This starts the server inside the node, which means you can't
    wait for connections before starting the graph.
    
    For more control, use WebSocketServer directly:
        >>> server = WebSocketServer(port=8765)
        >>> await server.start()
        >>> await server.wait_for_connection()
        >>> await Graph.of(..., server.as_node()).run()
    
    Args:
        port: Port to listen on.
        host: Host to bind to.
        max_queue_size: Max queued messages per client.
    
    Returns:
        A NodeSpec that can be added to a graph.
    """
    from .runtime import NodeSpec
    
    async def websocket_server_node(channels: dict[str, In]) -> None:
        server = WebSocketServer(host=host, port=port, max_queue_size=max_queue_size)
        await server.start()
        try:
            await server.run(channels)
        finally:
            await server.stop()
    
    return NodeSpec(
        node_fn=websocket_server_node,
        inputs={},
        outputs={},
        all_channels_param="channels",
        daemon=True,
        name="websocket_server",
    )
