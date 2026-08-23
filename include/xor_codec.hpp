// Gorilla-style XOR compression for irregularly timestamped float64 streams.
//
// The observation the whole scheme rests on: consecutive samples of a real
// signal are close, and two nearby IEEE-754 doubles share their sign, exponent
// and most of their high mantissa bits. XOR them and the result is a short run
// of meaningful bits surrounded by zeros. Store the position and the length of
// that run instead of 64 bits.
//
// Facebook's Gorilla paper does this for a regularly sampled monitoring stream.
// The stream here is irregular: the samples arrive when something happened, not
// on a tick, so the timestamps cannot be implied by position and have to be
// encoded too. Delta-of-delta handles that, and this implementation reports the
// timestamp cost separately from the value cost, because a bits-per-value
// number that quietly excludes timestamps is a number that will not survive
// being asked "per value including what?".
//
// Format (all bit fields written most significant first):
//
//   header   magic 'X''S''C''1', version u8, count u64, t0 i64, v0 f64 bits
//   per sample i >= 1:
//     timestamp delta-of-delta dod = (t[i] - t[i-1]) - (t[i-1] - t[i-2]),
//     with t[-1] chosen so the first delta is encoded as a delta-of-delta
//     against a zero previous delta:
//       '0'                     dod == 0
//       '10'   +  7 bits        dod in [-64, 63]
//       '110'  +  9 bits        dod in [-256, 255]
//       '1110' + 12 bits        dod in [-2048, 2047]
//       '1111' + 64 bits        anything else
//
//     value XOR x = bits(v[i]) ^ bits(v[i-1]):
//       '0'                     x == 0
//       '10'  + meaningful bits x fits inside the previous leading/trailing window
//       '11'  + 5 bits leading + 6 bits length + meaningful bits
//
// The bucket ranges above are plain two's complement, not the [-63, 64] the
// Gorilla paper prints. See the Findings section of the README: the paper's
// asymmetric range does not fit in a raw n-bit field, and copying it verbatim
// produces a codec that is correct on every input except exactly the boundary.
//
// The two-bit '10' case is the one that matters. Runs of samples that move
// within the same order of magnitude keep reusing one window, so the per-sample
// cost collapses to two bits plus the mantissa bits that actually changed.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "bitstream.hpp"

namespace xsig {

constexpr uint32_t kMagic = 0x58534331u; // 'X' 'S' 'C' '1'
constexpr uint8_t kVersion = 1;

inline uint64_t bits_of(double v) {
    uint64_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline double double_of(uint64_t b) {
    double v;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

// Counts, per stream, where the bits went. Encoders fill this in so the
// benchmark can attribute cost instead of reporting one aggregate ratio.
struct CodecStats {
    uint64_t samples = 0;
    uint64_t header_bits = 0;
    uint64_t timestamp_bits = 0;
    uint64_t value_bits = 0;
    uint64_t value_zero_xor = 0;      // sample identical to the previous one
    uint64_t value_window_reuse = 0;  // fit inside the previous leading/trailing window
    uint64_t value_new_window = 0;    // had to re-describe the window
    uint64_t ts_dod_zero = 0;
    uint64_t ts_dod_7 = 0;
    uint64_t ts_dod_9 = 0;
    uint64_t ts_dod_12 = 0;
    uint64_t ts_dod_64 = 0;

    double value_bits_per_sample() const { return per_sample(value_bits); }
    double timestamp_bits_per_sample() const { return per_sample(timestamp_bits); }
    double total_bits_per_sample() const {
        return per_sample(header_bits + timestamp_bits + value_bits);
    }

private:
    double per_sample(uint64_t bits) const {
        if (samples == 0) return 0.0;
        const double denom = static_cast<double>(samples);
        return static_cast<double>(bits) / denom;
    }
};

namespace detail {

// The range an n-bit two's complement field can actually hold. The Gorilla
// paper says [-63, 64] for the 7-bit bucket; that is 128 distinct values only
// if you count wrong, and storing +64 in seven raw bits reads back as -64.
inline bool fits(int64_t dod, int bits) {
    const int64_t low = -(int64_t(1) << (bits - 1));
    const int64_t high = (int64_t(1) << (bits - 1)) - 1;
    return dod >= low && dod <= high;
}

inline uint64_t zigzagless(int64_t dod, int bits) {
    // Two's complement truncated to `bits`; the reader sign-extends.
    return static_cast<uint64_t>(dod) & ((uint64_t(1) << bits) - 1);
}

inline int64_t sign_extend(uint64_t raw, int bits) {
    const uint64_t sign = uint64_t(1) << (bits - 1);
    if (raw & sign) {
        return static_cast<int64_t>(raw | ~((uint64_t(1) << bits) - 1));
    }
    return static_cast<int64_t>(raw);
}

inline int leading_zeros64(uint64_t x) {
    if (x == 0) return 64;
    int n = 0;
    while ((x & (uint64_t(1) << 63)) == 0) { x <<= 1; ++n; }
    return n;
}

inline int trailing_zeros64(uint64_t x) {
    if (x == 0) return 64;
    int n = 0;
    while ((x & 1) == 0) { x >>= 1; ++n; }
    return n;
}

} // namespace detail

struct Sample {
    int64_t timestamp_ns;
    double value;
};

class Encoder {
public:
    explicit Encoder(size_t reserve_bytes = 1 << 16) : writer_(reserve_bytes) {}

    // Encodes a whole stream. Timestamps must be non-decreasing; the codec does
    // not sort, because a codec that silently reorders its input is a codec
    // that hides a bug in the producer.
    std::vector<uint8_t> encode(const int64_t* timestamps, const double* values, size_t n) {
        stats_ = CodecStats{};
        stats_.samples = n;

        writer_.write(kMagic, 32);
        writer_.write(kVersion, 8);
        writer_.write(static_cast<uint64_t>(n), 64);
        stats_.header_bits = 32 + 8 + 64;
        if (n == 0) {
            return writer_.take();
        }
        writer_.write(static_cast<uint64_t>(timestamps[0]), 64);
        writer_.write(bits_of(values[0]), 64);
        stats_.header_bits += 128;

        int64_t prev_ts = timestamps[0];
        int64_t prev_delta = 0;
        uint64_t prev_bits = bits_of(values[0]);
        int prev_leading = 64;   // 64 means "no window established yet"
        int prev_trailing = 0;

        for (size_t i = 1; i < n; ++i) {
            if (timestamps[i] < prev_ts) {
                throw std::invalid_argument("timestamps must be non-decreasing");
            }
            const uint64_t before_ts = writer_.bit_count();
            const int64_t delta = timestamps[i] - prev_ts;
            const int64_t dod = delta - prev_delta;
            encode_dod(dod);
            prev_delta = delta;
            prev_ts = timestamps[i];
            stats_.timestamp_bits += writer_.bit_count() - before_ts;

            const uint64_t before_val = writer_.bit_count();
            const uint64_t cur_bits = bits_of(values[i]);
            encode_value(cur_bits ^ prev_bits, prev_leading, prev_trailing);
            prev_bits = cur_bits;
            stats_.value_bits += writer_.bit_count() - before_val;
        }
        return writer_.take();
    }

    std::vector<uint8_t> encode(const std::vector<Sample>& samples) {
        std::vector<int64_t> ts(samples.size());
        std::vector<double> vs(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            ts[i] = samples[i].timestamp_ns;
            vs[i] = samples[i].value;
        }
        return encode(ts.data(), vs.data(), samples.size());
    }

    const CodecStats& stats() const { return stats_; }

private:
    void encode_dod(int64_t dod) {
        if (dod == 0) {
            writer_.write_bit(0);
            ++stats_.ts_dod_zero;
        } else if (detail::fits(dod, 7)) {
            writer_.write(0b10, 2);
            writer_.write(detail::zigzagless(dod, 7), 7);
            ++stats_.ts_dod_7;
        } else if (detail::fits(dod, 9)) {
            writer_.write(0b110, 3);
            writer_.write(detail::zigzagless(dod, 9), 9);
            ++stats_.ts_dod_9;
        } else if (detail::fits(dod, 12)) {
            writer_.write(0b1110, 4);
            writer_.write(detail::zigzagless(dod, 12), 12);
            ++stats_.ts_dod_12;
        } else {
            writer_.write(0b1111, 4);
            writer_.write(static_cast<uint64_t>(dod), 64);
            ++stats_.ts_dod_64;
        }
    }

    void encode_value(uint64_t x, int& prev_leading, int& prev_trailing) {
        if (x == 0) {
            writer_.write_bit(0);
            ++stats_.value_zero_xor;
            return;
        }
        int leading = detail::leading_zeros64(x);
        const int trailing = detail::trailing_zeros64(x);
        // Gorilla caps the leading-zero field at 5 bits, so 31 is the largest
        // value that round-trips. Clamping costs at most a few wasted bits and
        // keeps the field width fixed, which is the trade the paper makes.
        if (leading > 31) leading = 31;

        // Reuse the previous window only when it is actually cheaper. Gorilla
        // reuses whenever the new run fits, which is the wrong call when the
        // previous window was wide and this run is narrow: 2 bits plus a
        // 40-bit window beats 13 bits plus a 6-bit one only if you do not do
        // the arithmetic. Costing both and picking the smaller is a pure
        // encoder-side decision; the decoder reads the control bit either way,
        // so the format does not change.
        const bool can_reuse =
            prev_leading != 64 && leading >= prev_leading && trailing >= prev_trailing;
        const int reuse_cost = 1 + (64 - prev_leading - prev_trailing);
        const int fresh_cost = 1 + 5 + 6 + (64 - leading - trailing);

        writer_.write_bit(1);
        if (can_reuse && reuse_cost <= fresh_cost) {
            writer_.write_bit(0);
            const int width = 64 - prev_leading - prev_trailing;
            writer_.write(x >> prev_trailing, width);
            ++stats_.value_window_reuse;
        } else {
            writer_.write_bit(1);
            const int width = 64 - leading - trailing;
            writer_.write(static_cast<uint64_t>(leading), 5);
            // Width is in [1, 64]; 64 would not fit in 6 bits, and a width of
            // 64 can only happen when leading == trailing == 0, so the paper's
            // trick of storing width-1 is not used here. Storing (width & 63)
            // is unambiguous because width == 0 is impossible for x != 0.
            writer_.write(static_cast<uint64_t>(width & 63), 6);
            writer_.write(x >> trailing, width);
            prev_leading = leading;
            prev_trailing = trailing;
            ++stats_.value_new_window;
        }
    }

    BitWriter writer_;
    CodecStats stats_{};
};

class Decoder {
public:
    // Decodes into caller-provided buffers. Returns the sample count.
    // Separate from any container so the Python binding can decode straight
    // into the single allocation it will hand NumPy.
    static size_t decode(const uint8_t* data, size_t size, int64_t* timestamps_out,
                         double* values_out, size_t capacity) {
        BitReader reader(data, size);
        const uint64_t magic = reader.read(32);
        if (magic != kMagic) throw std::runtime_error("not an XSC1 stream");
        const uint64_t version = reader.read(8);
        if (version != kVersion) throw std::runtime_error("unsupported XSC version");
        const uint64_t n = reader.read(64);
        if (n == 0) return 0;
        if (n > capacity) throw std::runtime_error("output buffer too small");

        int64_t ts = static_cast<int64_t>(reader.read(64));
        uint64_t vbits = reader.read(64);
        timestamps_out[0] = ts;
        values_out[0] = double_of(vbits);

        int64_t delta = 0;
        int leading = 64;
        int trailing = 0;

        for (uint64_t i = 1; i < n; ++i) {
            int64_t dod = 0;
            if (reader.read_bit() == 1) {
                if (reader.read_bit() == 0) {
                    dod = detail::sign_extend(reader.read(7), 7);
                } else if (reader.read_bit() == 0) {
                    dod = detail::sign_extend(reader.read(9), 9);
                } else if (reader.read_bit() == 0) {
                    dod = detail::sign_extend(reader.read(12), 12);
                } else {
                    dod = static_cast<int64_t>(reader.read(64));
                }
            }
            delta += dod;
            ts += delta;
            timestamps_out[i] = ts;

            if (reader.read_bit() == 1) {
                if (reader.read_bit() == 1) {
                    leading = static_cast<int>(reader.read(5));
                    int width = static_cast<int>(reader.read(6));
                    if (width == 0) width = 64;
                    trailing = 64 - leading - width;
                }
                const int width = 64 - leading - trailing;
                const uint64_t meaningful = reader.read(width);
                vbits ^= meaningful << trailing;
            }
            values_out[i] = double_of(vbits);
        }
        return static_cast<size_t>(n);
    }

    static uint64_t sample_count(const uint8_t* data, size_t size) {
        BitReader reader(data, size);
        if (reader.read(32) != kMagic) throw std::runtime_error("not an XSC1 stream");
        reader.read(8);
        return reader.read(64);
    }
};

} // namespace xsig
