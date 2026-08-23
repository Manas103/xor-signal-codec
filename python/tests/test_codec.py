"""The Python side: is the read-back a view, and does the codec still round-trip.

The C++ suite already proves the format is correct against a reference
implementation. What is left to prove here is specific to the binding: that
`Decoded.values` aliases the decoder's buffer rather than copying it, that the
buffer outlives the Python objects that reference it, and that a stream encoded
from NumPy arrays comes back bit-identical when NumPy is the one doing the
comparison.
"""

import gc

import numpy as np
import pytest

N = 200_000


@pytest.fixture(scope="module")
def stream(xorsig):
    return xorsig.generate(xorsig.SignalKind.QuantizedSensor, N, 5)


# --------------------------------------------------------------------------
# The view is a view
# --------------------------------------------------------------------------


def test_values_alias_the_decoder_buffer(xorsig, stream):
    blob, _ = xorsig.encode(stream.timestamps, stream.values)
    decoded = xorsig.decode(blob)
    values = decoded.values
    assert values.__array_interface__["data"][0] == decoded.values_ptr
    assert decoded.timestamps.__array_interface__["data"][0] == decoded.timestamps_ptr


def test_repeated_access_returns_the_same_buffer(xorsig, stream):
    blob, _ = xorsig.encode(stream.timestamps, stream.values)
    decoded = xorsig.decode(blob)
    a = decoded.values
    b = decoded.values
    assert a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    assert a is not b


def test_views_are_read_only(xorsig, stream):
    blob, _ = xorsig.encode(stream.timestamps, stream.values)
    decoded = xorsig.decode(blob)
    view = decoded.values
    assert view.flags["WRITEABLE"] is False
    with pytest.raises(ValueError):
        view[0] = 1.0


def test_view_keeps_the_decoded_object_alive(xorsig, stream):
    blob, _ = xorsig.encode(stream.timestamps, stream.values)
    decoded = xorsig.decode(blob)
    view = decoded.values
    expected = float(view.sum())
    del decoded
    gc.collect()
    assert float(view.sum()) == expected


def test_len_matches_the_header(xorsig, stream):
    blob, _ = xorsig.encode(stream.timestamps, stream.values)
    assert xorsig.sample_count(blob) == N
    assert len(xorsig.decode(blob)) == N


# --------------------------------------------------------------------------
# The round trip is exact
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind_name",
    ["QuantizedSensor", "TickPrice", "Utilization", "SmoothPhysical", "HighEntropy"],
)
def test_round_trip_is_bit_exact(xorsig, kind_name):
    kind = getattr(xorsig.SignalKind, kind_name)
    original = xorsig.generate(kind, 50_000, 11)
    values = np.array(original.values)          # a real copy, so the comparison
    timestamps = np.array(original.timestamps)  # is against a snapshot

    blob, stats = xorsig.encode(original.timestamps, original.values)
    decoded = xorsig.decode(blob)

    # Bit patterns, not np.allclose. A lossless codec that returns a value
    # within 1e-15 is broken, and allclose would call it passing.
    assert np.array_equal(decoded.values.view(np.uint64), values.view(np.uint64))
    assert np.array_equal(decoded.timestamps, timestamps)
    assert stats.samples == 50_000


def test_nan_and_infinity_survive_as_bit_patterns(xorsig):
    raw = np.array(
        [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.5, np.float64(5e-324), np.nan],
        dtype=np.float64,
    )
    timestamps = np.arange(len(raw), dtype=np.int64) * 1000
    blob, _ = xorsig.encode(timestamps, raw)
    decoded = xorsig.decode(blob)
    assert np.array_equal(decoded.values.view(np.uint64), raw.view(np.uint64))
    # Specifically: -0.0 must not come back as 0.0.
    assert np.signbit(decoded.values[4])
    assert not np.signbit(decoded.values[3])


def test_empty_stream(xorsig):
    blob, stats = xorsig.encode(np.array([], dtype=np.int64), np.array([], dtype=np.float64))
    assert stats.samples == 0
    decoded = xorsig.decode(blob)
    assert len(decoded) == 0
    assert decoded.values.shape == (0,)


def test_mismatched_lengths_are_rejected(xorsig):
    with pytest.raises(Exception):
        xorsig.encode(np.arange(5, dtype=np.int64), np.zeros(4, dtype=np.float64))


def test_wrong_dtype_is_rejected(xorsig):
    with pytest.raises(Exception):
        xorsig.encode(np.arange(5, dtype=np.int32), np.zeros(5, dtype=np.float64))
    with pytest.raises(Exception):
        xorsig.encode(np.arange(5, dtype=np.int64), np.zeros(5, dtype=np.float32))


def test_corrupt_blob_is_rejected(xorsig):
    with pytest.raises(Exception):
        xorsig.decode(b"not an xsc stream at all, not even close")


# --------------------------------------------------------------------------
# The accounting is consistent between C++ and NumPy
# --------------------------------------------------------------------------


def test_stats_agree_with_the_encoded_size(xorsig, stream):
    blob, stats = xorsig.encode(stream.timestamps, stream.values)
    accounted = stats.header_bits + stats.timestamp_bits + stats.value_bits
    stored = len(blob) * 8
    assert stored >= accounted
    assert stored - accounted < 8  # at most one byte of tail padding


def test_value_paths_partition_the_samples(xorsig, stream):
    _, stats = xorsig.encode(stream.timestamps, stream.values)
    total = stats.value_zero_xor + stats.value_window_reuse + stats.value_new_window
    assert total == stats.samples - 1
    buckets = (stats.ts_dod_zero + stats.ts_dod_7 + stats.ts_dod_9 + stats.ts_dod_12
               + stats.ts_dod_64)
    assert buckets == stats.samples - 1


def test_quantized_sensor_beats_raw_float64(xorsig, stream):
    _, stats = xorsig.encode(stream.timestamps, stream.values)
    # The value stream is the part comparable to "64 bits raw". This asserts a
    # loose bound rather than the measured figure, so the test does not have to
    # be edited every time the encoder heuristic changes.
    assert stats.value_bits_per_sample < 20.0


def test_high_entropy_does_not_compress(xorsig):
    noise = xorsig.generate(xorsig.SignalKind.HighEntropy, 50_000, 3)
    _, stats = xorsig.encode(noise.timestamps, noise.values)
    # Documented failure case, asserted so it stays documented: XOR coding
    # cannot compress incompressible input and pays a small header tax to fail.
    assert stats.value_bits_per_sample > 64.0
