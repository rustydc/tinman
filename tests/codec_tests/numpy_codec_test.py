"""Tests for NumpyArrayCodec."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tinman import ObLogReader, ObLogWriter
from tinman.codecs import NumpyArrayCodec


class TestNumpyArrayCodec:
    """Test NumpyArrayCodec functionality."""

    def test_encode_decode_1d(self):
        """Test encoding and decoding 1D arrays."""
        codec = NumpyArrayCodec()
        arr = np.array([1, 2, 3, 4, 5], dtype=np.int32)

        encoded = codec.encode(arr)
        decoded = codec.decode(encoded)

        np.testing.assert_array_equal(arr, decoded)
        assert decoded.dtype == arr.dtype
        assert decoded.shape == arr.shape

    def test_encode_decode_2d(self):
        """Test encoding and decoding 2D arrays."""
        codec = NumpyArrayCodec()
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

        encoded = codec.encode(arr)
        decoded = codec.decode(encoded)

        np.testing.assert_array_equal(arr, decoded)
        assert decoded.dtype == arr.dtype
        assert decoded.shape == arr.shape

    def test_encode_decode_various_dtypes(self):
        """Test different numpy dtypes."""
        codec = NumpyArrayCodec()

        test_cases = [
            np.array([1, 2, 3], dtype=np.int8),
            np.array([1, 2, 3], dtype=np.int16),
            np.array([1, 2, 3], dtype=np.int32),
            np.array([1, 2, 3], dtype=np.int64),
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            np.array([True, False, True], dtype=np.bool_),
        ]

        for arr in test_cases:
            encoded = codec.encode(arr)
            decoded = codec.decode(encoded)
            np.testing.assert_array_equal(arr, decoded)
            assert decoded.dtype == arr.dtype

    def test_oblog_integration(self):
        """Test NumpyArrayCodec with ObLog."""
        with TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "arrays.blog"

            # Write arrays
            arrays = [
                np.array([1, 2, 3], dtype=np.int32),
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
            ]
            with ObLogWriter(log_path, NumpyArrayCodec()) as writer:
                for arr in arrays:
                    writer.write(arr)

            # Read arrays
            reader = ObLogReader(log_path)
            read_arrays = []
            for _, arr in reader:
                read_arrays.append(arr.copy())  # Copy to verify

            # Verify
            assert len(read_arrays) == len(arrays)
            for orig, read in zip(arrays, read_arrays):
                np.testing.assert_array_equal(orig, read)

    def test_zero_copy_view(self):
        """Verify decoded arrays are views."""
        with TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "arrays.blog"

            # Write
            with ObLogWriter(log_path, NumpyArrayCodec()) as writer:
                writer.write(np.array([1, 2, 3], dtype=np.int32))

            # Read
            reader = ObLogReader(log_path)
            for _, arr in reader:
                # Should be a view
                assert arr.base is not None
                # Should be read-only
                assert not arr.flags.writeable

    def test_empty_array(self):
        """Test encoding/decoding empty arrays."""
        codec = NumpyArrayCodec()
        arr = np.array([], dtype=np.float64)

        encoded = codec.encode(arr)
        decoded = codec.decode(encoded)

        np.testing.assert_array_equal(arr, decoded)
        assert decoded.dtype == arr.dtype
        assert decoded.shape == arr.shape

    def test_large_array(self):
        """Test encoding/decoding large arrays."""
        codec = NumpyArrayCodec()
        arr = np.random.rand(1000, 1000).astype(np.float32)

        encoded = codec.encode(arr)
        decoded = codec.decode(encoded)

        np.testing.assert_array_equal(arr, decoded)
        assert decoded.dtype == arr.dtype
        assert decoded.shape == arr.shape
