// Synthetic irregular signal streams.
//
// Compression ratio is a property of the data, not of the codec, so a single
// number here would be meaningless. Five families are generated, chosen to span
// the range from "XOR compression is obviously the right tool" to "XOR
// compression actively makes this larger", and every result table reports all
// five. The adversarial one is not a footnote; it is a row.
//
// All of them are irregularly timed: inter-arrival gaps are drawn from a
// distribution rather than fixed, which is what makes the delta-of-delta
// timestamp encoding load-bearing instead of decorative.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace xsig {

enum class SignalKind {
    QuantizedSensor,   // temperature-like, 2 decimal places, slow drift
    TickPrice,         // mid price on a 0.01 grid, occasional jumps
    Utilization,       // bounded 0..100, 1 decimal place, mean reverting
    SmoothPhysical,    // full-precision but very smooth: sum of a few sinusoids
    HighEntropy,       // uniform random doubles: the case XOR coding loses
};

inline const char* kind_name(SignalKind k) {
    switch (k) {
        case SignalKind::QuantizedSensor: return "quantized-sensor";
        case SignalKind::TickPrice: return "tick-price";
        case SignalKind::Utilization: return "utilization";
        case SignalKind::SmoothPhysical: return "smooth-physical";
        case SignalKind::HighEntropy: return "high-entropy";
    }
    return "?";
}

inline const char* kind_note(SignalKind k) {
    switch (k) {
        case SignalKind::QuantizedSensor:
            return "2dp sensor reading, slow drift, long identical runs";
        case SignalKind::TickPrice:
            return "0.01 price grid, small moves, occasional jumps";
        case SignalKind::Utilization:
            return "1dp bounded 0-100, mean reverting";
        case SignalKind::SmoothPhysical:
            return "full float64 precision, smooth, no quantization";
        case SignalKind::HighEntropy:
            return "uniform random float64: the adversarial case";
    }
    return "";
}

struct GeneratedStream {
    std::vector<int64_t> timestamps;
    std::vector<double> values;
};

// gap_jitter controls how irregular the arrivals are. 0.0 gives a regular
// series (delta-of-delta collapses to a single bit per sample); 1.0 gives gaps
// that vary by an order of magnitude.
// tick_ns is the timestamp resolution the producer stamps at. It has nothing
// to do with the values and everything to do with whether delta-of-delta helps:
// a stream whose arrival jitter is milliseconds, stamped in nanoseconds, has
// delta-of-deltas in the millions and cannot use any bucket but the 64-bit one.
inline GeneratedStream generate(SignalKind kind, size_t n, uint32_t seed,
                                double gap_jitter = 0.6, int64_t tick_ns = 1) {
    std::mt19937_64 rng(seed);
    GeneratedStream out;
    out.timestamps.resize(n);
    out.values.resize(n);
    if (n == 0) return out;

    std::lognormal_distribution<double> gap(std::log(1'000'000.0), gap_jitter);
    std::normal_distribution<double> step(0.0, 1.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<uint64_t> raw_bits(0, ~uint64_t(0));

    int64_t t = 1'700'000'000'000'000'000LL; // an arbitrary but realistic epoch ns
    double level = 0.0;
    switch (kind) {
        case SignalKind::QuantizedSensor: level = 21.37; break;
        case SignalKind::TickPrice: level = 187.42; break;
        case SignalKind::Utilization: level = 42.0; break;
        case SignalKind::SmoothPhysical: level = 0.0; break;
        case SignalKind::HighEntropy: level = 0.0; break;
    }

    if (tick_ns < 1) tick_ns = 1;
    for (size_t i = 0; i < n; ++i) {
        t += static_cast<int64_t>(gap(rng));
        out.timestamps[i] = (t / tick_ns) * tick_ns;

        double v = 0.0;
        switch (kind) {
            case SignalKind::QuantizedSensor: {
                if (unit(rng) < 0.25) level += 0.01 * std::round(step(rng));
                v = std::round(level * 100.0) / 100.0;
                break;
            }
            case SignalKind::TickPrice: {
                double move = step(rng);
                if (unit(rng) < 0.002) move *= 25.0; // occasional jump
                level += 0.01 * std::round(move);
                v = std::round(level * 100.0) / 100.0;
                break;
            }
            case SignalKind::Utilization: {
                level += 0.1 * std::round(step(rng) * 3.0) - 0.02 * (level - 42.0);
                if (level < 0.0) level = 0.0;
                if (level > 100.0) level = 100.0;
                v = std::round(level * 10.0) / 10.0;
                break;
            }
            case SignalKind::SmoothPhysical: {
                const double x = static_cast<double>(i) * 1e-3;
                v = 3.5 * std::sin(x) + 0.75 * std::sin(7.3 * x + 0.4) +
                    0.125 * std::cos(29.1 * x);
                break;
            }
            case SignalKind::HighEntropy: {
                uint64_t bits = raw_bits(rng);
                // Force a finite double: clear the exponent-all-ones patterns.
                bits &= ~(uint64_t(0x7FF) << 52);
                bits |= (uint64_t(0x3FF) << 52);
                std::memcpy(&v, &bits, sizeof(v));
                break;
            }
        }
        out.values[i] = v;
    }
    return out;
}

} // namespace xsig
