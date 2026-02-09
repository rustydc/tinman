"""Audio codec for PCM audio data.

This codec efficiently serializes timestamped audio chunks using
NumpyArrayCodec for zero-copy PCM handling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .composite import DataclassCodec, IntCodec
from .numpy import NumpyArrayCodec


@dataclass
class AudioChunk:
    """A timestamped chunk of PCM audio.

    Attributes:
        timestamp_ns: Capture timestamp in nanoseconds (start of chunk)
        sample_rate: Sample rate in Hz (e.g. 48000)
        channels: Number of channels (1=mono, 2=stereo)
        data: PCM samples as numpy array.
              Mono: shape (num_samples,), dtype int16 or float32.
              Multi-channel: shape (num_samples, channels), dtype int16 or float32.
    """

    timestamp_ns: int
    sample_rate: int
    channels: int
    data: np.ndarray


def AudioChunkCodec():
    """Codec for timestamped PCM audio chunks.

    Efficiently serializes AudioChunk dataclass using DataclassCodec with
    NumpyArrayCodec for zero-copy PCM handling.

    Example:
        >>> from tinman.codecs.audio import AudioChunk, AudioChunkCodec
        >>> codec = AudioChunkCodec()
        >>> chunk = AudioChunk(
        ...     timestamp_ns=1000, sample_rate=48000, channels=1,
        ...     data=np.zeros(1024, dtype=np.int16),
        ... )
        >>> data = codec.encode(chunk)
        >>> decoded = codec.decode(data)
    """
    return DataclassCodec(
        AudioChunk,
        {
            "timestamp_ns": IntCodec(),
            "sample_rate": IntCodec(),
            "channels": IntCodec(),
            "data": NumpyArrayCodec(),
        },
    )
