// Compression ratio and throughput, per signal family.
//
// Reports bits per value for the value stream on its own and for the whole
// encoded stream including timestamps, because those are different numbers and
// only one of them is comparable to "64 bits raw". Also reports where the bits
// went, so a reader can see whether a good ratio came from long identical runs
// or from genuinely tight XOR windows.
//
// Usage: codec_bench [samples_per_family]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "signal_generator.hpp"
#include "xor_codec.hpp"

using namespace xsig;
using Clock = std::chrono::steady_clock;

namespace {

struct Row {
    std::string name;
    std::string note;
    CodecStats stats;
    size_t bytes;
    double encode_mb_s;
    double decode_mb_s;
    double encode_msamples_s;
    double decode_msamples_s;
};

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    size_t n = 2'000'000;
    if (argc > 1) n = std::strtoull(argv[1], nullptr, 10);

    std::printf("xor-signal-codec benchmark: %zu samples per family\n", n);
    std::printf("Raw size per sample: 64 bits of float64 value + 64 bits of int64 timestamp.\n\n");

    std::vector<Row> rows;
    for (int k = 0; k < 5; ++k) {
        const SignalKind kind = static_cast<SignalKind>(k);
        auto stream = generate(kind, n, 20260823u + static_cast<uint32_t>(k));

        Encoder enc(n);
        auto t0 = Clock::now();
        auto blob = enc.encode(stream.timestamps.data(), stream.values.data(), n);
        const double encode_s = seconds_since(t0);

        std::vector<int64_t> out_ts(n);
        std::vector<double> out_v(n);
        t0 = Clock::now();
        const size_t got = Decoder::decode(blob.data(), blob.size(), out_ts.data(),
                                           out_v.data(), n);
        const double decode_s = seconds_since(t0);

        if (got != n) {
            std::printf("ERROR: decoder returned %zu of %zu samples for %s\n", got, n,
                        kind_name(kind));
            return 1;
        }
        for (size_t i = 0; i < n; ++i) {
            if (bits_of(out_v[i]) != bits_of(stream.values[i]) || out_ts[i] != stream.timestamps[i]) {
                std::printf("ERROR: round-trip mismatch at %zu for %s\n", i, kind_name(kind));
                return 1;
            }
        }

        const double raw_mb = static_cast<double>(n) * 16.0 / 1e6;
        rows.push_back(Row{kind_name(kind), kind_note(kind), enc.stats(), blob.size(),
                           raw_mb / encode_s, raw_mb / decode_s,
                           static_cast<double>(n) / encode_s / 1e6,
                           static_cast<double>(n) / decode_s / 1e6});
    }

    std::printf("%-18s %10s %10s %10s %10s %9s  %s\n", "family", "val bits", "ts bits",
                "total bits", "ratio", "size MB", "note");
    std::printf("%s\n", std::string(112, '-').c_str());
    for (const auto& r : rows) {
        const double total_raw_bits = 128.0; // value + timestamp
        std::printf("%-18s %10.2f %10.2f %10.2f %9.2fx %9.2f  %s\n", r.name.c_str(),
                    r.stats.value_bits_per_sample(), r.stats.timestamp_bits_per_sample(),
                    r.stats.total_bits_per_sample(),
                    total_raw_bits / r.stats.total_bits_per_sample(),
                    static_cast<double>(r.bytes) / 1e6, r.note.c_str());
    }

    std::printf("\n%-18s %14s %14s %14s %14s\n", "family", "encode MB/s", "decode MB/s",
                "encode Ms/s", "decode Ms/s");
    std::printf("%s\n", std::string(80, '-').c_str());
    for (const auto& r : rows) {
        std::printf("%-18s %14.1f %14.1f %14.2f %14.2f\n", r.name.c_str(), r.encode_mb_s,
                    r.decode_mb_s, r.encode_msamples_s, r.decode_msamples_s);
    }

    std::printf("\nWhere the value bits went (counts per family)\n");
    std::printf("%-18s %14s %14s %14s\n", "family", "xor == 0", "window reuse", "new window");
    std::printf("%s\n", std::string(64, '-').c_str());
    for (const auto& r : rows) {
        std::printf("%-18s %14llu %14llu %14llu\n", r.name.c_str(),
                    (unsigned long long)r.stats.value_zero_xor,
                    (unsigned long long)r.stats.value_window_reuse,
                    (unsigned long long)r.stats.value_new_window);
    }

    std::printf("\nTimestamp delta-of-delta bucket usage\n");
    std::printf("%-18s %10s %10s %10s %10s %10s\n", "family", "0 bits", "7 bits", "9 bits",
                "12 bits", "64 bits");
    std::printf("%s\n", std::string(74, '-').c_str());
    for (const auto& r : rows) {
        std::printf("%-18s %10llu %10llu %10llu %10llu %10llu\n", r.name.c_str(),
                    (unsigned long long)r.stats.ts_dod_zero,
                    (unsigned long long)r.stats.ts_dod_7,
                    (unsigned long long)r.stats.ts_dod_9,
                    (unsigned long long)r.stats.ts_dod_12,
                    (unsigned long long)r.stats.ts_dod_64);
    }

    std::printf("\nMB/s figures are against the 16 bytes per sample the raw form would use,\n");
    std::printf("so they measure work done, not bytes written.\n");


    // Timestamp resolution is the knob that decides whether delta-of-delta is
    // worth having. Everything above stamps in nanoseconds, which is the worst
    // case and the one a tick capture actually uses. This sweep shows what the
    // same arrival pattern costs at coarser resolutions.
    std::printf("\nTimestamp cost against stamping resolution (tick-price family, "
                "identical arrivals)\n");
    std::printf("%-14s %10s %12s %12s %12s %12s %12s\n", "resolution", "ts bits",
                "0-bit", "7-bit", "9-bit", "12-bit", "64-bit");
    std::printf("%s\n", std::string(92, '-').c_str());
    struct Res {
        const char* name;
        int64_t tick_ns;
    };
    const Res resolutions[] = {
        {"1 ns", 1},         {"1 us", 1'000},       {"100 us", 100'000},
        {"1 ms", 1'000'000}, {"10 ms", 10'000'000}, {"1 s", 1'000'000'000},
    };
    const size_t sweep_n = n < 500'000 ? n : 500'000;
    for (const auto& res : resolutions) {
        auto stream = generate(SignalKind::TickPrice, sweep_n, 20260824u, 0.6, res.tick_ns);
        Encoder enc(sweep_n);
        auto blob = enc.encode(stream.timestamps.data(), stream.values.data(), sweep_n);
        (void)blob;
        const CodecStats& st = enc.stats();
        std::printf("%-14s %10.2f %12llu %12llu %12llu %12llu %12llu\n", res.name,
                    st.timestamp_bits_per_sample(), (unsigned long long)st.ts_dod_zero,
                    (unsigned long long)st.ts_dod_7, (unsigned long long)st.ts_dod_9,
                    (unsigned long long)st.ts_dod_12, (unsigned long long)st.ts_dod_64);
    }
    std::printf("\nThe values are identical in every row; only the stamping changes. At "
                "nanosecond\nresolution every delta-of-delta lands in the 64-bit bucket "
                "and the timestamps cost\nmore than the raw int64 they replace.\n");
    return 0;
}
