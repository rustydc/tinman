"""Audio capture sensor using sounddevice.

Captures PCM audio from a microphone and publishes timestamped chunks.

Usage:
    # Record 10 seconds of audio
    tinman run tinman.sensors.audio:create_sensor --log-dir audio_logs/

    # Playback
    tinman playback tinman.sensors.audio:playback_node --from audio_logs/ --speed 1
"""

from __future__ import annotations

import asyncio
from typing import Annotated

import numpy as np

from tinman import In, Out, timer
from tinman.codecs.audio import AudioChunk, AudioChunkCodec


class AudioSensor:
    """Microphone capture node using sounddevice.

    Captures PCM audio and publishes AudioChunk messages to the "audio"
    channel. Each chunk corresponds to one sounddevice callback block.

    Example:
        >>> sensor = AudioSensor(sample_rate=48000, channels=1)
        >>> await run([sensor.run])
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 1,
        blocksize: int = 1024,
        dtype: str = "int16",
        device: int | str | None = None,
    ):
        """Initialize audio sensor.

        Args:
            sample_rate: Sample rate in Hz.
            channels: Number of channels (1=mono, 2=stereo).
            blocksize: Frames per callback block (e.g. 1024 = ~21ms at 48kHz).
            dtype: Sample format - 'int16' or 'float32'.
            device: Sounddevice device index or name (None = system default).
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = blocksize
        self.dtype = dtype
        self.device = device

    async def run(
        self,
        output: Annotated[Out[AudioChunk], "audio", AudioChunkCodec()],
    ) -> None:
        """Capture and publish audio chunks."""
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError(
                "sounddevice is required for audio capture. Install with: pip install sounddevice"
            )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

        def callback(indata, frames, time_info, status):
            """Called from audio thread — just enqueue a copy."""
            if status:
                print(f"🎤 ⚠️  {status}")
            loop.call_soon_threadsafe(queue.put_nowait, indata.copy())

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            blocksize=self.blocksize,
            device=self.device,
            callback=callback,
        )

        start_time = timer.time_ns()
        seq = 0

        print(
            f"🎤 Audio started "
            f"({self.sample_rate}Hz, {self.channels}ch, {self.dtype}, "
            f"blocksize={self.blocksize})"
        )

        with stream:
            while True:
                chunk_data = await queue.get()
                now = timer.time_ns()

                # Squeeze mono to 1D: (N, 1) -> (N,)
                if self.channels == 1:
                    chunk_data = chunk_data.squeeze(axis=1)

                chunk = AudioChunk(
                    timestamp_ns=now,
                    sample_rate=self.sample_rate,
                    channels=self.channels,
                    data=chunk_data,
                )
                await output.publish(chunk)
                seq += 1

                if seq % (self.sample_rate // self.blocksize) == 0:
                    elapsed = (now - start_time) / 1_000_000_000
                    print(f"🎤 {elapsed:.1f}s ({seq} chunks)")

        print(f"🎤 Audio stopped ({seq} chunks)")


async def audio_playback(
    input: Annotated[In[AudioChunk], "audio"],
) -> None:
    """Play back audio through speakers using sounddevice.

    Uses low-latency output and drops chunks that arrived while the stream
    was being initialized to stay in sync with video.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError(
            "sounddevice is required for audio playback. Install with: pip install sounddevice"
        )

    print("🔊 Audio playback started")
    loop = asyncio.get_running_loop()
    stream = None
    chunk_count = 0

    async for chunk in input:
        if stream is None:
            stream = sd.OutputStream(
                samplerate=chunk.sample_rate,
                channels=chunk.channels,
                dtype=chunk.data.dtype.name,
                latency="low",
            )
            stream.start()
            print(f"🔊 Playing: {chunk.sample_rate}Hz, {chunk.channels}ch, {chunk.data.dtype}")

            # Drop chunks that queued up during stream init to avoid
            # falling behind video.  Keep only this (latest) chunk.
            continue

        # Reshape mono back to (N, 1) for sounddevice
        data = chunk.data
        if chunk.channels == 1 and data.ndim == 1:
            data = data[:, np.newaxis]

        # Offload to thread — stream.write() blocks until PortAudio has buffer space
        await loop.run_in_executor(None, stream.write, data)
        chunk_count += 1

    if stream is not None:
        stream.stop()
        stream.close()
    print(f"🔊 Audio playback stopped ({chunk_count} chunks)")


# =============================================================================
# CLI-friendly exports
# =============================================================================


def create_sensor(
    sample_rate: int = 48000,
    channels: int = 1,
):
    """Factory to create an audio sensor node."""
    return AudioSensor(
        sample_rate=sample_rate,
        channels=channels,
    ).run
