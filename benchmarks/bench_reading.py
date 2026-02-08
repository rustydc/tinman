"""Benchmarks for BlobLog read performance."""

from pathlib import Path
from time import time_ns

import pytest

from tinman.bloblog import BlobLogReader, BlobLogWriter


class TestReaderPerformance:
    """Benchmark BlobLog read operations."""

    @pytest.fixture(scope="class")
    def small_log_file(self, tmp_path_factory):
        """Create a log file with 10,000 small messages."""
        tmpdir = tmp_path_factory.mktemp("small_logs")
        path = Path(tmpdir) / "small.blog"
        with BlobLogWriter(path) as writer:
            for i in range(10_000):
                writer.write(time_ns(), f"message_{i}".encode())
        return path

    @pytest.fixture(scope="class")
    def large_log_file(self, tmp_path_factory):
        """Create a log file with 1,000 large messages (100KB each)."""
        tmpdir = tmp_path_factory.mktemp("large_logs")
        path = Path(tmpdir) / "large.blog"
        with BlobLogWriter(path) as writer:
            for i in range(1_000):
                writer.write(time_ns(), b"x" * 100_000)
        return path

    @pytest.mark.benchmark(group="read-small")
    def test_read_small_messages(self, benchmark, small_log_file):
        """Benchmark reading many small messages."""

        def read_all():
            count = 0
            with BlobLogReader(small_log_file) as reader:
                for _time, _data in reader:
                    count += 1
            return count

        result = benchmark(read_all)
        assert result == 10_000

    @pytest.mark.benchmark(group="read-throughput")
    def test_read_throughput(self, benchmark, large_log_file):
        """Measure read throughput with large messages (~100MB total)."""

        def measure_throughput():
            total_bytes = 0
            with BlobLogReader(large_log_file) as reader:
                for _time, data in reader:
                    total_bytes += len(data)
            return total_bytes

        result = benchmark(measure_throughput)
        # 1000 messages * 100KB = ~100MB
        assert result == 1_000 * 100_000
