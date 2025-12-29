"""UDP packet capture sensor node.

This example demonstrates:
1. A simple sensor that captures raw UDP packets
2. Publishing raw bytes to a channel
3. Using Timer for packet timestamps
4. Recording and playing back UDP data

Usage:
    # Capture UDP packets on port 2368 for 10 seconds
    tinman run examples.udp_sensor:create_sensor --log-dir udp_logs/

    # Playback captured packets
    tinman playback examples.udp_sensor:stats_nodes --from udp_logs/
"""

from __future__ import annotations

import asyncio
import socket
from dataclasses import dataclass
from typing import Annotated

from tinman import In, Out
from tinman.oblog import Codec
from tinman import timer as timer_module


# =============================================================================
# Data Types
# =============================================================================


@dataclass
class UdpPacket:
    """Raw UDP packet with metadata.
    
    Attributes:
        seq: Sequence number
        data: Raw packet bytes
        addr: Source address (ip, port) tuple
    """
    seq: int
    data: bytes
    addr: tuple[str, int]


# =============================================================================
# Codec
# =============================================================================


class UdpPacketCodec(Codec[UdpPacket]):
    """Codec for UDP packet serialization."""
    
    def encode(self, item: UdpPacket) -> bytes:
        """Encode UDP packet to bytes."""
        import struct
        
        # Header: seq (4), data_len (4), ip_len (2), port (2)
        ip_bytes = item.addr[0].encode('utf-8')
        ip_len = len(ip_bytes)
        port = item.addr[1]
        data_len = len(item.data)
        
        header = struct.pack(
            '<IIHH',
            item.seq,
            data_len,
            ip_len,
            port
        )
        
        return header + ip_bytes + item.data
    
    def decode(self, data: bytes | memoryview) -> UdpPacket:
        """Decode bytes to UDP packet."""
        import struct
        
        # Parse header (20 bytes)
        header_size = struct.calcsize('<IIHH')
        seq, data_len, ip_len, port = struct.unpack(
            '<IIHH',
            data[:header_size]
        )
        
        offset = header_size
        
        # Parse IP address (convert to bytes only for the IP portion)
        ip_bytes = data[offset:offset + ip_len]
        if isinstance(ip_bytes, memoryview):
            ip_bytes = bytes(ip_bytes)
        ip = ip_bytes.decode('utf-8')
        offset += ip_len
        
        # Parse packet data (keep as memoryview if possible, will be copied to bytes in dataclass)
        packet_data = bytes(data[offset:offset + data_len])
        
        return UdpPacket(
            seq=seq,
            data=packet_data,
            addr=(ip, port)
        )


# =============================================================================
# Sensor Node
# =============================================================================


class UdpSensor:
    """UDP packet capture sensor node.
    
    Binds to a UDP port and captures all incoming packets.
    
    Example:
        >>> sensor = UdpSensor(port=2368, duration=10.0)
        >>> await run([sensor.run, packet_processor])
    """
    
    def __init__(
        self,
        port: int = 2368,
        duration: float | None = None,
        max_packet_size: int = 65535,
        bind_ip: str = '',
    ):
        """Initialize UDP sensor.
        
        Args:
            port: UDP port to listen on
            duration: How long to capture (None = indefinitely)
            max_packet_size: Maximum packet size to receive (default 64KB)
            bind_ip: IP address to bind to ('' = all interfaces)
        """
        self.port = port
        self.duration = duration
        self.max_packet_size = max_packet_size
        self.bind_ip = bind_ip
    
    async def run(
        self,
        output: Annotated[Out[UdpPacket], "udp", UdpPacketCodec()],
    ) -> None:
        """Capture and publish UDP packets.
        
        Receives packets asynchronously and publishes them with timestamps.
        """
        loop = asyncio.get_running_loop()
        
        # Create UDP socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_ip, self.port))
        sock.setblocking(False)
        
        try:
            seq = 0
            start_time = timer_module.time_ns()
            end_time = (
                start_time + int(self.duration * 1_000_000_000)
                if self.duration
                else None
            )
            
            print(f"📡 UDP sensor started (port={self.port}, "
                  f"max_size={self.max_packet_size} bytes)")
            
            while True:
                # Check duration limit
                current_time = timer_module.time_ns()
                if end_time and current_time >= end_time:
                    break
                
                try:
                    # Receive packet (non-blocking)
                    data, addr = await loop.sock_recvfrom(sock, self.max_packet_size)
                    
                    # Create packet
                    packet = UdpPacket(
                        seq=seq,
                        data=data,
                        addr=addr,
                    )
                    
                    await output.publish(packet)
                    seq += 1
                    
                    if seq % 100 == 0:
                        elapsed = (current_time - start_time) / 1_000_000_000
                        rate = seq / elapsed if elapsed > 0 else 0
                        print(f"📡 Received {seq} packets ({elapsed:.1f}s, {rate:.1f} pkt/s)")
                
                except BlockingIOError:
                    # No data available, wait a bit
                    await asyncio.sleep(0.001)
                    continue
            
            print(f"📡 UDP sensor stopped ({seq} packets total)")
        
        finally:
            sock.close()


# =============================================================================
# Processing Nodes
# =============================================================================


async def packet_stats(
    input: Annotated[In[UdpPacket], "udp"],
) -> None:
    """Print UDP packet statistics."""
    print("📊 Stats collector started")
    packet_count = 0
    total_bytes = 0
    first_time: int | None = None
    last_time: int = 0
    sources: set[tuple[str, int]] = set()
    
    async for packet in input:
        if first_time is None:
            first_time = timer_module.time_ns()
        last_time = timer_module.time_ns()
        
        packet_count += 1
        total_bytes += len(packet.data)
        sources.add(packet.addr)
        
        if packet_count % 100 == 0:
            elapsed = (last_time - first_time) / 1_000_000_000 if first_time else 0
            rate = packet_count / elapsed if elapsed > 0 else 0
            avg_size = total_bytes / packet_count
            print(
                f"📊 Packet {packet.seq}: "
                f"{len(packet.data)} bytes from {packet.addr[0]}:{packet.addr[1]}, "
                f"rate: {rate:.1f} pkt/s, avg size: {avg_size:.0f} bytes"
            )
    
    if first_time is not None and last_time > first_time:
        elapsed = (last_time - first_time) / 1_000_000_000
        rate = packet_count / elapsed
        print(f"📊 Summary: {packet_count} packets, {total_bytes} bytes, "
              f"{elapsed:.1f}s, {rate:.1f} pkt/s")
        print(f"📊 Sources: {len(sources)} unique - {sources}")


async def packet_hex_dump(
    input: Annotated[In[UdpPacket], "udp"],
) -> None:
    """Print hex dump of first few packets."""
    async for packet in input:
        print(f"\n--- Packet {packet.seq} from {packet.addr[0]}:{packet.addr[1]} ---")
        print(f"Size: {len(packet.data)} bytes")
        print("Data (hex):")
        
        # Print hex dump in rows of 16 bytes
        for i in range(0, min(len(packet.data), 256), 16):
            hex_part = ' '.join(f'{b:02x}' for b in packet.data[i:i+16])
            ascii_part = ''.join(
                chr(b) if 32 <= b < 127 else '.'
                for b in packet.data[i:i+16]
            )
            print(f"  {i:04x}: {hex_part:<48} {ascii_part}")
        
        if len(packet.data) > 256:
            print(f"  ... ({len(packet.data) - 256} more bytes)")
    

# =============================================================================
# CLI-friendly exports
# =============================================================================


def create_sensor(port: int = 6201, duration: float = 10.0):
    """Factory to create a UDP sensor node."""
    return UdpSensor(port=port).run


def record_pipeline(port: int = 6201, duration: float = 10.0):
    """Factory returning nodes for recording UDP packets."""
    sensor = UdpSensor(port=port)
    return [sensor.run, packet_stats]


# Nodes for playback
stats_nodes = [packet_stats]
debug_nodes = [packet_stats, packet_hex_dump]
