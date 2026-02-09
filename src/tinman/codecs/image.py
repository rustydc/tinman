"""Image codec for webcam and other image data.

This codec efficiently serializes timestamped images using
NumpyArrayCodec for zero-copy image handling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .composite import DataclassCodec, IntCodec
from .numpy import NumpyArrayCodec


@dataclass
class Image:
    """A timestamped image.

    Attributes:
        timestamp_ns: Capture timestamp in nanoseconds
        seq: Sequential frame counter
        data: Image as numpy array (H, W, C) - typically BGR for OpenCV
    """

    timestamp_ns: int
    seq: int
    data: np.ndarray


def ImageCodec():
    """Codec for timestamped images.

    Efficiently serializes Image dataclass using DataclassCodec with
    NumpyArrayCodec for zero-copy image handling.

    Example:
        >>> from tinman.codecs.image import Image, ImageCodec
        >>> codec = ImageCodec()
        >>> img = Image(timestamp_ns=1000, seq=0, data=np.zeros((480, 640, 3), dtype=np.uint8))
        >>> data = codec.encode(img)
        >>> decoded = codec.decode(data)
    """
    return DataclassCodec(
        Image,
        {
            "timestamp_ns": IntCodec(),
            "seq": IntCodec(),
            "data": NumpyArrayCodec(),
        },
    )
