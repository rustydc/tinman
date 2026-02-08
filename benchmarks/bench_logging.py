"""Benchmarks for BlobLog write performance."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import pytest

from tinman.bloblog import BlobLogWriter


class TestWriterPerformance:
    """Benchmark BlobLog for various message sizes and patterns."""

    @pytest.fixture
    def tmp_log_dir(self):
        with TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.mark.benchmark(group="write-small")
    def test_write_small_messages(self, benchmark, tmp_log_dir):
        """Benchmark writing many small messages (100 bytes)."""

        def write_messages():
            path = tmp_log_dir / "bench.blog"
            with BlobLogWriter(path) as writer:
                for _ in range(1000):
                    writer.write(time_ns(), b"x" * 100)

        benchmark(write_messages)

    @pytest.mark.benchmark(group="write-medium")
    def test_write_medium_messages(self, benchmark, tmp_log_dir):
        """Benchmark writing medium messages (10KB)."""

        def write_messages():
            path = tmp_log_dir / "bench.blog"
            with BlobLogWriter(path) as writer:
                for _ in range(1000):
                    writer.write(time_ns(), b"x" * 10_000)

        benchmark(write_messages)

    @pytest.mark.benchmark(group="write-large")
    def test_write_large_messages(self, benchmark, tmp_log_dir):
        """Benchmark writing large messages (1MB)."""

        def write_messages():
            path = tmp_log_dir / "bench.blog"
            with BlobLogWriter(path) as writer:
                for _ in range(100):
                    writer.write(time_ns(), b"x" * 1_000_000)

        benchmark(write_messages)

    @pytest.mark.benchmark(group="write-burst")
    def test_write_burst(self, benchmark, tmp_log_dir):
        """Benchmark burst writing 10k messages (tests raw throughput)."""

        def write_burst():
            path = tmp_log_dir / "bench.blog"
            with BlobLogWriter(path) as writer:
                for _ in range(10_000):
                    writer.write(time_ns(), b"burst" * 20)

        benchmark(write_burst)

    @pytest.mark.benchmark(group="write-multi-channel")
    def test_write_multiple_channels(self, benchmark, tmp_log_dir):
        """Benchmark writing to 10 separate files."""

        def write_multi():
            writers = [BlobLogWriter(tmp_log_dir / f"channel_{i}.blog") for i in range(10)]
            try:
                for _ in range(1000):
                    for w in writers:
                        w.write(time_ns(), b"data" * 25)
            finally:
                for w in writers:
                    w.close()

        benchmark(write_multi)
