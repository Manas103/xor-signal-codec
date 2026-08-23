// The 40M point bit-exact round trip.
//
// Runs in chunks so peak memory stays bounded (40M float64 plus 40M int64 is
// 640 MB of input alone; holding the encoded form and the decoded form as well
// would be gratuitous). Each chunk is encoded, decoded and compared bit for
// bit on the raw double representation, not with a tolerance, because a
// lossless codec that returns a value within 1e-15 has failed.
//
// A FNV-1a hash over the raw bytes of every input value and timestamp is
// carried across chunks and compared against the same hash over the decoded
// stream, so the check does not depend on the per-element comparison being
// written correctly: two independent reductions have to agree.
//
// Usage: roundtrip_verify [total_points] [chunk_points]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "signal_generator.hpp"
#include "xor_codec.hpp"

using namespace xsig;
using Clock = std::chrono::steady_clock;

namespace {

inline void fnv1a(uint64_t& h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
}

} // namespace

int main(int argc, char** argv) {
    size_t total = 40'000'000;
    size_t chunk = 2'000'000;
    if (argc > 1) total = std::strtoull(argv[1], nullptr, 10);
    if (argc > 2) chunk = std::strtoull(argv[2], nullptr, 10);

    std::printf("Bit-exact round trip over %zu points, %zu per chunk, across all five "
                "signal families.\n\n", total, chunk);

    uint64_t in_hash = 1469598103934665603ull;
    uint64_t out_hash = 1469598103934665603ull;
    uint64_t mismatches = 0;
    uint64_t done = 0;
    uint64_t encoded_bytes = 0;
    uint64_t value_bits = 0;
    uint64_t timestamp_bits = 0;
    uint32_t seed = 1;

    std::vector<int64_t> out_ts(chunk);
    std::vector<double> out_v(chunk);

    const auto t_start = Clock::now();
    while (done < total) {
        const size_t take = (total - done < chunk) ? (total - done) : chunk;
        const SignalKind kind = static_cast<SignalKind>(seed % 5);
        auto stream = generate(kind, take, seed);
        ++seed;

        Encoder enc(take);
        auto blob = enc.encode(stream.timestamps.data(), stream.values.data(), take);
        encoded_bytes += blob.size();
        value_bits += enc.stats().value_bits;
        timestamp_bits += enc.stats().timestamp_bits;

        const size_t got = Decoder::decode(blob.data(), blob.size(), out_ts.data(),
                                           out_v.data(), chunk);
        if (got != take) {
            std::printf("FAIL: chunk decoded %zu of %zu samples\n", got, take);
            return 1;
        }
        for (size_t i = 0; i < take; ++i) {
            const uint64_t a = bits_of(stream.values[i]);
            const uint64_t b = bits_of(out_v[i]);
            if (a != b || stream.timestamps[i] != out_ts[i]) {
                if (mismatches < 5) {
                    std::printf("MISMATCH at %llu: ts %lld vs %lld, bits %016llx vs %016llx\n",
                                (unsigned long long)(done + i),
                                (long long)stream.timestamps[i], (long long)out_ts[i],
                                (unsigned long long)a, (unsigned long long)b);
                }
                ++mismatches;
            }
            fnv1a(in_hash, &a, sizeof(a));
            fnv1a(in_hash, &stream.timestamps[i], sizeof(int64_t));
            fnv1a(out_hash, &b, sizeof(b));
            fnv1a(out_hash, &out_ts[i], sizeof(int64_t));
        }
        done += take;
        if (done % (chunk * 5) == 0 || done == total) {
            std::printf("  %llu / %llu points verified\n", (unsigned long long)done,
                        (unsigned long long)total);
        }
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();

    const double raw_bytes = static_cast<double>(total) * 16.0;
    std::printf("\nPoints:                %llu\n", (unsigned long long)done);
    std::printf("Elapsed:               %.2f s (%.2f M points/sec, encode + decode + compare)\n",
                elapsed, static_cast<double>(done) / elapsed / 1e6);
    std::printf("Raw size:              %.1f MB (16 bytes per point)\n", raw_bytes / 1e6);
    std::printf("Encoded size:          %.1f MB\n", static_cast<double>(encoded_bytes) / 1e6);
    std::printf("Overall ratio:         %.2fx\n", raw_bytes / static_cast<double>(encoded_bytes));
    std::printf("Value bits per point:  %.2f (against 64 raw)\n",
                static_cast<double>(value_bits) / static_cast<double>(done));
    std::printf("Timestamp bits/point:  %.2f (against 64 raw)\n",
                static_cast<double>(timestamp_bits) / static_cast<double>(done));
    std::printf("Input FNV-1a:          %016llx\n", (unsigned long long)in_hash);
    std::printf("Output FNV-1a:         %016llx\n", (unsigned long long)out_hash);
    std::printf("Element mismatches:    %llu\n", (unsigned long long)mismatches);

    if (mismatches == 0 && in_hash == out_hash) {
        std::printf("\nPASS: %llu points round-tripped bit-exactly.\n", (unsigned long long)done);
        return 0;
    }
    std::printf("\nFAIL\n");
    return 1;
}
