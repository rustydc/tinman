from pathlib import Path
from time import time_ns

from tinman.bloblog import HEADER_STRUCT, BlobLogReader, BlobLogWriter


class TestBlobLogWriter:
    def test_write_single_blob(self, tmp_path: Path):
        path = tmp_path / "test.blog"
        with BlobLogWriter(path) as writer:
            writer.write(time_ns(), b"hello")

        data = path.read_bytes()
        assert len(data) == 16 + 5  # header + "hello"
        time, length = HEADER_STRUCT.unpack_from(data, 0)
        assert length == 5
        assert data[16:] == b"hello"
        assert time > 0

    def test_write_multiple_blobs(self, tmp_path: Path):
        path = tmp_path / "test.blog"
        with BlobLogWriter(path) as writer:
            for blob in [b"one", b"two", b"three"]:
                writer.write(time_ns(), blob)

        data = path.read_bytes()
        offset = 0
        expected = [b"one", b"two", b"three"]
        for expected_data in expected:
            time, length = HEADER_STRUCT.unpack_from(data, offset)
            offset += 16
            assert length == len(expected_data)
            assert data[offset : offset + length] == expected_data
            offset += length
        assert offset == len(data)

    def test_write_to_multiple_files(self, tmp_path: Path):
        path1 = tmp_path / "channel1.blog"
        path2 = tmp_path / "channel2.blog"
        with BlobLogWriter(path1) as w1, BlobLogWriter(path2) as w2:
            w1.write(time_ns(), b"channel1-data")
            w2.write(time_ns(), b"channel2-data")

        assert path1.exists()
        assert path2.exists()

        data1 = path1.read_bytes()
        _, length1 = HEADER_STRUCT.unpack_from(data1, 0)
        assert data1[16 : 16 + length1] == b"channel1-data"

        data2 = path2.read_bytes()
        _, length2 = HEADER_STRUCT.unpack_from(data2, 0)
        assert data2[16 : 16 + length2] == b"channel2-data"


class TestBlobLogReader:
    def test_read_single_blob(self, tmp_path: Path):
        path = tmp_path / "test.blog"

        with BlobLogWriter(path) as writer:
            writer.write(time_ns(), b"hello")

        results: list[tuple[int, bytes]] = []
        with BlobLogReader(path) as reader:
            for time, data in reader:
                results.append((time, bytes(data)))

        assert len(results) == 1
        assert results[0][1] == b"hello"
        assert results[0][0] > 0

    def test_read_multiple_blobs_in_order(self, tmp_path: Path):
        path = tmp_path / "test.blog"

        with BlobLogWriter(path) as writer:
            for blob in [b"first", b"second", b"third"]:
                writer.write(time_ns(), blob)

        results: list[bytes] = []
        with BlobLogReader(path) as reader:
            for _time, data in reader:
                results.append(bytes(data))

        assert results == [b"first", b"second", b"third"]

    def test_reader_without_context_manager(self, tmp_path: Path):
        """Reader works without 'with' statement (opens lazily)."""
        path = tmp_path / "test.blog"
        with BlobLogWriter(path) as writer:
            writer.write(time_ns(), b"lazy")

        reader = BlobLogReader(path)
        results = [bytes(d) for _, d in reader]
        assert results == [b"lazy"]


class TestRoundTrip:
    def test_large_data(self, tmp_path: Path):
        path = tmp_path / "test.blog"
        large_blob = b"x" * 1_000_000

        with BlobLogWriter(path) as writer:
            writer.write(time_ns(), large_blob)

        results: list[bytes] = []
        with BlobLogReader(path) as reader:
            for _time, data in reader:
                results.append(bytes(data))

        assert len(results) == 1
        assert results[0] == large_blob

    def test_many_small_writes(self, tmp_path: Path):
        path = tmp_path / "test.blog"
        count = 1000

        with BlobLogWriter(path) as writer:
            for i in range(count):
                writer.write(time_ns(), f"item-{i}".encode())

        results: list[bytes] = []
        with BlobLogReader(path) as reader:
            for _time, data in reader:
                results.append(bytes(data))

        assert len(results) == count
        for i, data in enumerate(results):
            assert data == f"item-{i}".encode()
