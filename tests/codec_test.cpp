// Hand-rolled check suite. No GoogleTest: this binary is also the one run
// under AddressSanitizer and UndefinedBehaviorSanitizer, and a suite with no
// framework is a suite where every allocation in the report belongs to the
// codec.
//
// Four layers, in increasing order of how much they would catch:
//   1. Bit-level round trips of the writer and reader on their own.
//   2. Hand-built streams with known pathological values (denormals, negative
//      zero, infinities, NaN payloads, INT64 extremes in the timestamps).
//   3. The oracle: byte-identical output against reference_codec.hpp, and
//      exact decode of the fast encoder's output by the reference decoder.
//   4. Randomized differential testing across all five signal families and a
//      fuzz stream of arbitrary bit patterns.
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "bitstream.hpp"
#include "reference_codec.hpp"
#include "signal_generator.hpp"
#include "xor_codec.hpp"

using namespace xsig;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

// Doubles are compared as bit patterns, never with a tolerance. This is a
// lossless codec; "close enough" is a failure.
bool same_bits(double a, double b) { return bits_of(a) == bits_of(b); }

std::vector<double> decode_values(const std::vector<uint8_t>& blob, size_t n,
                                  std::vector<int64_t>& ts_out) {
    std::vector<double> values(n);
    ts_out.assign(n, 0);
    const size_t got = Decoder::decode(blob.data(), blob.size(), ts_out.data(), values.data(), n);
    check(got == n, "decoder returned the encoded sample count");
    return values;
}

// ------------------------------------------------------------------ //

void test_bitstream() {
    BitWriter w;
    w.write(0b1011, 4);
    w.write(0, 1);
    w.write(0xDEADBEEFCAFEBABEull, 64);
    w.write(0b111, 3);
    auto bytes = w.take();

    BitReader r(bytes.data(), bytes.size());
    check(r.read(4) == 0b1011, "bitstream: 4-bit field");
    check(r.read(1) == 0, "bitstream: single zero bit");
    check(r.read(64) == 0xDEADBEEFCAFEBABEull, "bitstream: unaligned 64-bit field");
    check(r.read(3) == 0b111, "bitstream: trailing 3-bit field");

    // Every width from 1 to 64, at every starting alignment from 0 to 7.
    std::mt19937_64 rng(99);
    for (int pad = 0; pad < 8; ++pad) {
        for (int width = 1; width <= 64; ++width) {
            BitWriter bw;
            if (pad) bw.write(0, pad);
            const uint64_t value =
                width == 64 ? rng() : (rng() & ((uint64_t(1) << width) - 1));
            bw.write(value, width);
            auto b = bw.take();
            BitReader br(b.data(), b.size());
            if (pad) br.read(pad);
            const uint64_t got = br.read(width);
            check(got == value, "bitstream: width " + std::to_string(width) + " at pad " +
                                    std::to_string(pad));
        }
    }
}

void test_edge_values() {
    struct Case {
        const char* name;
        std::vector<double> values;
    };
    const double nan_payload = double_of(0x7FF8000000ABCDEFull);
    const std::vector<Case> cases = {
        {"empty", {}},
        {"single", {3.25}},
        {"constant", {1.5, 1.5, 1.5, 1.5, 1.5}},
        {"zero and negative zero", {0.0, -0.0, 0.0, -0.0}},
        {"infinities", {std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(), 0.0}},
        {"nan with payload", {nan_payload, nan_payload, 1.0}},
        {"denormals", {std::numeric_limits<double>::denorm_min(),
                       2.0 * std::numeric_limits<double>::denorm_min(), 0.0}},
        {"extremes", {std::numeric_limits<double>::max(),
                      std::numeric_limits<double>::lowest(),
                      std::numeric_limits<double>::min()}},
        {"alternating sign", {1.0, -1.0, 1.0, -1.0, 1.0}},
        {"all bits set", {double_of(~uint64_t(0)), double_of(0), double_of(~uint64_t(0))}},
    };

    for (const auto& c : cases) {
        std::vector<int64_t> ts(c.values.size());
        for (size_t i = 0; i < ts.size(); ++i) ts[i] = 1000 + static_cast<int64_t>(i) * 7;
        Encoder enc;
        auto blob = enc.encode(ts.data(), c.values.data(), c.values.size());
        if (c.values.empty()) {
            check(Decoder::sample_count(blob.data(), blob.size()) == 0,
                  std::string("edge: ") + c.name + " reports zero samples");
            continue;
        }
        std::vector<int64_t> got_ts;
        auto got = decode_values(blob, c.values.size(), got_ts);
        bool ok = true;
        for (size_t i = 0; i < c.values.size(); ++i) {
            if (!same_bits(got[i], c.values[i])) ok = false;
            if (got_ts[i] != ts[i]) ok = false;
        }
        check(ok, std::string("edge: ") + c.name + " round-trips bit-exactly");
    }
}

// Builds a timestamp series with exactly the requested delta-of-delta values,
// so a bucket boundary can be hit on purpose rather than by construction luck.
std::vector<int64_t> timestamps_from_dods(int64_t t0, const std::vector<int64_t>& dods) {
    std::vector<int64_t> ts;
    ts.push_back(t0);
    int64_t delta = 0;
    int64_t t = t0;
    for (int64_t dod : dods) {
        delta += dod;
        t += delta;
        ts.push_back(t);
    }
    return ts;
}

void test_dod_bucket_boundaries() {
    // Every bucket edge, inside and one past. The first version of this codec
    // used the Gorilla paper's [-63, 64] and produced -64 for an input of +64,
    // which only these six values catch.
    const std::vector<int64_t> edges = {
        0,     1,     -1,
        63,    64,    -64,   -65,
        255,   256,   -256,  -257,
        2047,  2048,  -2048, -2049,
        1'000'000, -1'000'000,
        (int64_t(1) << 40), -(int64_t(1) << 40),
    };
    for (int64_t edge : edges) {
        // A large base delta keeps every timestamp non-decreasing even when the
        // delta-of-delta is a large negative number.
        std::vector<int64_t> dods = {int64_t(1) << 42, edge, 0, edge, -edge};
        auto ts = timestamps_from_dods(0, dods);
        std::vector<double> values(ts.size());
        for (size_t i = 0; i < values.size(); ++i) values[i] = 100.0 + 0.5 * double(i);

        Encoder enc;
        auto blob = enc.encode(ts.data(), values.data(), ts.size());
        std::vector<int64_t> got_ts;
        auto got = decode_values(blob, ts.size(), got_ts);
        bool ok = got_ts == ts;
        for (size_t i = 0; ok && i < values.size(); ++i) {
            if (!same_bits(got[i], values[i])) ok = false;
        }
        check(ok, "dod boundary " + std::to_string(edge) + " round-trips");

        auto slow = reference::encode(ts, values);
        check(blob == slow, "dod boundary " + std::to_string(edge) +
                                " matches the reference encoding");
    }
}

void test_timestamp_shapes() {
    struct Case {
        const char* name;
        std::vector<int64_t> ts;
    };
    const std::vector<Case> cases = {
        {"regular", {0, 100, 200, 300, 400, 500}},
        {"repeated", {5, 5, 5, 5}},
        {"one-tick drift", {0, 100, 201, 303, 406, 510}},
        {"dod at the 7-bit boundary", {0, 1000, 2000, 3064, 4128}},
        {"dod at the 9-bit boundary", {0, 1000, 2000, 3256, 4512}},
        {"dod at the 12-bit boundary", {0, 1000, 2000, 5048, 8096}},
        {"huge jump", {0, 1, 2, 9'000'000'000'000'000'000LL}},
        {"negative epoch", {-9'000'000'000'000'000LL, -8'000'000'000'000'000LL, 0, 1}},
    };
    for (const auto& c : cases) {
        std::vector<double> values(c.ts.size());
        for (size_t i = 0; i < values.size(); ++i) values[i] = 1.0 + 0.01 * double(i);
        Encoder enc;
        auto blob = enc.encode(c.ts.data(), values.data(), c.ts.size());
        std::vector<int64_t> got_ts;
        auto got = decode_values(blob, c.ts.size(), got_ts);
        bool ok = got_ts == c.ts;
        for (size_t i = 0; i < values.size(); ++i) {
            if (!same_bits(got[i], values[i])) ok = false;
        }
        check(ok, std::string("timestamps: ") + c.name);
    }
}

void test_against_reference() {
    for (int k = 0; k < 5; ++k) {
        const SignalKind kind = static_cast<SignalKind>(k);
        auto stream = generate(kind, 20'000, 1234u + static_cast<uint32_t>(k));

        Encoder enc;
        auto fast = enc.encode(stream.timestamps.data(), stream.values.data(),
                               stream.values.size());
        auto slow = reference::encode(stream.timestamps, stream.values);
        check(fast == slow, std::string("oracle: byte-identical encoding for ") +
                                kind_name(kind));

        std::vector<int64_t> ref_ts;
        std::vector<double> ref_values;
        reference::decode(fast, ref_ts, ref_values);
        bool ok = ref_ts == stream.timestamps && ref_values.size() == stream.values.size();
        for (size_t i = 0; ok && i < ref_values.size(); ++i) {
            if (!same_bits(ref_values[i], stream.values[i])) ok = false;
        }
        check(ok, std::string("oracle: reference decoder reproduces ") + kind_name(kind));

        std::vector<int64_t> fast_ts;
        auto fast_values = decode_values(fast, stream.values.size(), fast_ts);
        ok = fast_ts == stream.timestamps;
        for (size_t i = 0; ok && i < fast_values.size(); ++i) {
            if (!same_bits(fast_values[i], stream.values[i])) ok = false;
        }
        check(ok, std::string("fast decoder reproduces ") + kind_name(kind));
    }
}

void test_fuzz_bit_patterns() {
    // Arbitrary bit patterns as doubles, including NaNs and denormals, with
    // arbitrary timestamp gaps. This is the case a hand-written table of edge
    // values will not think of.
    std::mt19937_64 rng(20260823);
    for (int round = 0; round < 40; ++round) {
        const size_t n = 1 + (rng() % 500);
        std::vector<int64_t> ts(n);
        std::vector<double> values(n);
        int64_t t = static_cast<int64_t>(rng() % 1'000'000);
        for (size_t i = 0; i < n; ++i) {
            t += static_cast<int64_t>(rng() % 1'000'000);
            ts[i] = t;
            uint64_t bits = rng();
            // Round to a small number of distinct exponents so runs of similar
            // magnitude actually occur; pure noise never exercises the window
            // reuse path.
            if (round % 2 == 0) bits = (bits & 0x000FFFFFFFFFFFFFull) | (uint64_t(0x3FD) << 52);
            values[i] = double_of(bits);
        }
        Encoder enc;
        auto blob = enc.encode(ts.data(), values.data(), n);
        auto slow = reference::encode(ts, values);
        if (blob != slow) {
            check(false, "fuzz: encoder disagreed with reference at round " +
                             std::to_string(round));
            continue;
        }
        std::vector<int64_t> got_ts;
        auto got = decode_values(blob, n, got_ts);
        bool ok = got_ts == ts;
        for (size_t i = 0; ok && i < n; ++i) {
            if (!same_bits(got[i], values[i])) ok = false;
        }
        check(ok, "fuzz: round " + std::to_string(round) + " round-trips");
    }
}

void test_stats_add_up() {
    auto stream = generate(SignalKind::TickPrice, 50'000, 7u);
    Encoder enc;
    auto blob = enc.encode(stream.timestamps.data(), stream.values.data(),
                           stream.values.size());
    const CodecStats& s = enc.stats();
    check(s.samples == stream.values.size(), "stats: sample count");
    const uint64_t accounted = s.header_bits + s.timestamp_bits + s.value_bits;
    // Encoded bytes carry the accounted bits plus at most 7 bits of padding.
    const uint64_t stored = static_cast<uint64_t>(blob.size()) * 8;
    check(stored >= accounted && stored - accounted < 8,
          "stats: accounted bits match the encoded size to within one byte of padding");
    check(s.value_zero_xor + s.value_window_reuse + s.value_new_window == s.samples - 1,
          "stats: every value after the first took exactly one of the three paths");
    check(s.ts_dod_zero + s.ts_dod_7 + s.ts_dod_9 + s.ts_dod_12 + s.ts_dod_64 == s.samples - 1,
          "stats: every timestamp after the first took exactly one bucket");
}

void test_rejects_bad_input() {
    std::vector<int64_t> ts = {100, 50};
    std::vector<double> values = {1.0, 2.0};
    bool threw = false;
    try {
        Encoder enc;
        enc.encode(ts.data(), values.data(), 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "encoder rejects decreasing timestamps");

    threw = false;
    try {
        std::vector<uint8_t> junk(64, 0xAB);
        std::vector<int64_t> out_ts(8);
        std::vector<double> out_v(8);
        Decoder::decode(junk.data(), junk.size(), out_ts.data(), out_v.data(), 8);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "decoder rejects a blob with the wrong magic");

    threw = false;
    try {
        auto stream = generate(SignalKind::TickPrice, 100, 3u);
        Encoder enc;
        auto blob = enc.encode(stream.timestamps.data(), stream.values.data(), 100);
        std::vector<int64_t> out_ts(10);
        std::vector<double> out_v(10);
        Decoder::decode(blob.data(), blob.size(), out_ts.data(), out_v.data(), 10);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "decoder refuses to overrun a short output buffer");
}

void test_truncated_stream_is_caught() {
    auto stream = generate(SignalKind::QuantizedSensor, 5'000, 42u);
    Encoder enc;
    auto blob = enc.encode(stream.timestamps.data(), stream.values.data(), 5'000);
    // Every truncation point must raise rather than read past the buffer. This
    // is the check that has any chance of catching a bounds bug before ASan
    // does, and it is the reason BitReader bounds-checks at all.
    int caught = 0;
    int attempts = 0;
    for (size_t cut = blob.size() / 2; cut < blob.size(); cut += 37) {
        ++attempts;
        std::vector<int64_t> out_ts(5'000);
        std::vector<double> out_v(5'000);
        try {
            Decoder::decode(blob.data(), cut, out_ts.data(), out_v.data(), 5'000);
        } catch (const std::exception&) {
            ++caught;
        }
    }
    check(attempts > 0 && caught == attempts,
          "every truncated prefix raises instead of reading past the end (" +
              std::to_string(caught) + "/" + std::to_string(attempts) + ")");
}

} // namespace

int main() {
    std::printf("xor-signal-codec check suite\n");
    test_bitstream();
    test_edge_values();
    test_timestamp_shapes();
    test_dod_bucket_boundaries();
    test_against_reference();
    test_fuzz_bit_patterns();
    test_stats_add_up();
    test_rejects_bad_input();
    test_truncated_stream_is_caught();

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
