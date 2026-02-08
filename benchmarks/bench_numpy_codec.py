"""Benchmarks for NumpyArrayCodec performance."""

import numpy as np
import pytest

from tinman import ObLogReader, ObLogWriter
from tinman.codecs import NumpyArrayCodec


@pytest.mark.benchmark(group="numpy-write")
def test_numpy_codec_write_small(benchmark, tmp_path):
    """Benchmark writing small arrays (1KB)."""
    arr = np.random.rand(128).astype(np.float64)  # 1KB

    def write_arrays():
        path = tmp_path / "small.blog"
        with ObLogWriter(path, NumpyArrayCodec()) as writer:
            for _ in range(100):
                writer.write(arr)

    benchmark(write_arrays)


@pytest.mark.benchmark(group="numpy-write")
def test_numpy_codec_write_large(benchmark, tmp_path):
    """Benchmark writing large arrays (1MB)."""
    arr = np.random.rand(128, 1024).astype(np.float64)  # 1MB

    def write_arrays():
        path = tmp_path / "large.blog"
        with ObLogWriter(path, NumpyArrayCodec()) as writer:
            for _ in range(10):
                writer.write(arr)

    benchmark(write_arrays)


@pytest.mark.benchmark(group="numpy-read")
def test_numpy_codec_read_small(benchmark, tmp_path):
    """Benchmark reading small arrays (1KB)."""
    arr = np.random.rand(128).astype(np.float64)
    path = tmp_path / "small.blog"

    with ObLogWriter(path, NumpyArrayCodec()) as writer:
        for _ in range(100):
            writer.write(arr)

    def read_arrays():
        reader = ObLogReader(path)
        count = 0
        for _, _ in reader:
            count += 1
        return count

    benchmark(read_arrays)


@pytest.mark.benchmark(group="numpy-read")
def test_numpy_codec_read_large(benchmark, tmp_path):
    """Benchmark reading large arrays (1MB) - zero-copy."""
    arr = np.random.rand(128, 1024).astype(np.float64)
    path = tmp_path / "large.blog"

    with ObLogWriter(path, NumpyArrayCodec()) as writer:
        for _ in range(10):
            writer.write(arr)

    def read_arrays():
        reader = ObLogReader(path)
        arrays = []
        for _, a in reader:
            arrays.append(a)
        return len(arrays)

    benchmark(read_arrays)
