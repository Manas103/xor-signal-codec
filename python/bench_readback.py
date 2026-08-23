"""What the Python read-back costs, and what the copy it replaces would cost.

Three things measured, in the order a skeptic asks for them:

  1. Compression, per signal family, as seen from Python. Same numbers the C++
     benchmark prints, obtained through the binding so the binding is on the
     measured path rather than beside it.
  2. Decode throughput, and the cost of the extra copy a naive binding would
     make. The interesting figure is not the ratio; it is how much of the total
     decode time the copy would have been, because that is the part the
     zero-copy design actually removes.
  3. A NumPy round-trip check on the bit patterns, so the exactness claim is
     verified in the language that will consume the data.

Run: python python/bench_readback.py [samples]
"""

import pathlib
import statistics
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT / "build", REPO_ROOT / "out", REPO_ROOT):
    if candidate.is_dir() and any(candidate.glob("xorsig_ext*")):
        sys.path.insert(0, str(candidate))
        break

import xorsig_ext as xs  # noqa: E402

FAMILIES = [
    xs.SignalKind.QuantizedSensor,
    xs.SignalKind.TickPrice,
    xs.SignalKind.Utilization,
    xs.SignalKind.SmoothPhysical,
    xs.SignalKind.HighEntropy,
]


def median_ns(fn, repeats):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t0)
    return statistics.median(samples)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    repeats = 5

    print("=" * 96)
    print(f"1. Compression through the Python binding, {n:,} samples per family")
    print("=" * 96)
    print(f"{'family':<18} {'val bits':>9} {'ts bits':>9} {'total':>9} {'ratio':>8} "
          f"{'MB raw':>9} {'MB coded':>9}  note")
    print("-" * 96)
    blobs = {}
    streams = {}
    for kind in FAMILIES:
        stream = xs.generate(kind, n, 20260823)
        blob, stats = xs.encode(stream.timestamps, stream.values)
        blobs[kind] = blob
        streams[kind] = stream
        raw_mb = n * 16 / 1e6
        print(f"{xs.kind_name(kind):<18} {stats.value_bits_per_sample:>9.2f} "
              f"{stats.timestamp_bits_per_sample:>9.2f} {stats.total_bits_per_sample:>9.2f} "
              f"{128.0 / stats.total_bits_per_sample:>7.2f}x {raw_mb:>9.2f} "
              f"{len(blob) / 1e6:>9.2f}  {xs.kind_note(kind)}")

    print()
    print("=" * 96)
    print("2. Decode, then read from Python: view versus the copy a naive binding makes")
    print("=" * 96)
    print(f"{'family':<18} {'decode ms':>11} {'view ns':>10} {'copy ms':>10} "
          f"{'copy as % of decode':>21}")
    print("-" * 96)
    for kind in FAMILIES:
        blob = blobs[kind]
        decode_ns = median_ns(lambda b=blob: xs.decode(b), repeats)
        decoded = xs.decode(blob)
        view_ns = median_ns(lambda d=decoded: d.values, 21)
        copy_ns = median_ns(lambda d=decoded: np.array(d.values), repeats)
        print(f"{xs.kind_name(kind):<18} {decode_ns / 1e6:>11.2f} {view_ns:>10.0f} "
              f"{copy_ns / 1e6:>10.2f} {100.0 * copy_ns / decode_ns:>20.1f}%")

    print()
    print("The view column is the whole handoff: a pointer, a shape and an owner reference,")
    print("in a few hundred nanoseconds regardless of how many samples there are.")
    print()
    print("The honest reading of the copy column: against a single decode, the extra copy is")
    print("only a few percent, because decoding a compressed stream is far more expensive")
    print("than memcpy. Zero copy is not what makes this fast. What it buys is that reading")
    print("the decoded values N times costs the same as reading them once, and that a 16 MB")
    print("allocation does not appear on every access. A consumer that scans a decoded stream")
    print("in a loop is the case where this matters; a consumer that decodes and reads once")
    print("would barely notice.")

    print()
    print("=" * 96)
    print("3. Bit-exact round trip, checked in NumPy")
    print("=" * 96)
    total = 0
    for kind in FAMILIES:
        original = streams[kind]
        expected_v = np.array(original.values).view(np.uint64)
        expected_t = np.array(original.timestamps)
        decoded = xs.decode(blobs[kind])
        same_v = np.array_equal(decoded.values.view(np.uint64), expected_v)
        same_t = np.array_equal(decoded.timestamps, expected_t)
        ptr_ok = decoded.values.__array_interface__["data"][0] == decoded.values_ptr
        total += n
        print(f"{xs.kind_name(kind):<18} values bit-identical: {str(same_v):<5}  "
              f"timestamps identical: {str(same_t):<5}  buffer aliased: {ptr_ok}")
        if not (same_v and same_t and ptr_ok):
            print("FAILED")
            return 1
    print(f"\n{total:,} points round-tripped bit-exactly through the Python path.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
