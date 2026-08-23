// The oracle: the same format, implemented the stupidest way that works.
//
// Every bit goes through a std::vector<bool>, one push_back per bit, with no
// word accumulation, no shifting tricks and no attempt to be fast. It is
// roughly thirty times slower than the real codec and that is the point: when
// the fast encoder and this one disagree, the fast one is wrong, and the
// difference is localizable to a single bit offset rather than to "somewhere
// in the stream".
//
// Written from the format comment in xor_codec.hpp rather than from that
// file's code, so a misreading of the format shows up as a disagreement
// instead of being copied into both implementations. Two checks use it:
//
//   1. reference_encode(x) must be byte-identical to Encoder::encode(x).
//   2. reference_decode(Encoder::encode(x)) must reproduce x exactly, bit for
//      bit on the doubles, not within a tolerance.
//
// A tolerance would be the wrong check. This is a lossless codec; if a value
// comes back within 1e-15 it is broken.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "xor_codec.hpp"

namespace xsig {
namespace reference {

using Bits = std::vector<bool>;

inline void put(Bits& bits, uint64_t value, int count) {
    for (int i = count - 1; i >= 0; --i) {
        bits.push_back(((value >> i) & 1) != 0);
    }
}

inline std::vector<uint8_t> pack(const Bits& bits) {
    std::vector<uint8_t> out((bits.size() + 7) / 8, 0);
    for (size_t i = 0; i < bits.size(); ++i) {
        if (bits[i]) out[i / 8] |= static_cast<uint8_t>(1u << (7 - (i % 8)));
    }
    return out;
}

inline int count_leading_zeros(uint64_t x) {
    for (int i = 63; i >= 0; --i) {
        if ((x >> i) & 1) return 63 - i;
    }
    return 64;
}

inline int count_trailing_zeros(uint64_t x) {
    for (int i = 0; i < 64; ++i) {
        if ((x >> i) & 1) return i;
    }
    return 64;
}

inline std::vector<uint8_t> encode(const std::vector<int64_t>& timestamps,
                                   const std::vector<double>& values) {
    if (timestamps.size() != values.size()) throw std::invalid_argument("length mismatch");
    const size_t n = timestamps.size();
    Bits bits;
    put(bits, kMagic, 32);
    put(bits, kVersion, 8);
    put(bits, n, 64);
    if (n == 0) return pack(bits);
    put(bits, static_cast<uint64_t>(timestamps[0]), 64);
    put(bits, bits_of(values[0]), 64);

    int64_t prev_ts = timestamps[0];
    int64_t prev_delta = 0;
    uint64_t prev_bits = bits_of(values[0]);
    int prev_leading = 64;
    int prev_trailing = 0;

    for (size_t i = 1; i < n; ++i) {
        const int64_t delta = timestamps[i] - prev_ts;
        const int64_t dod = delta - prev_delta;
        prev_delta = delta;
        prev_ts = timestamps[i];

        if (dod == 0) {
            put(bits, 0, 1);
        } else if (dod >= -64 && dod <= 63) {
            put(bits, 0b10, 2);
            put(bits, static_cast<uint64_t>(dod) & 0x7F, 7);
        } else if (dod >= -256 && dod <= 255) {
            put(bits, 0b110, 3);
            put(bits, static_cast<uint64_t>(dod) & 0x1FF, 9);
        } else if (dod >= -2048 && dod <= 2047) {
            put(bits, 0b1110, 4);
            put(bits, static_cast<uint64_t>(dod) & 0xFFF, 12);
        } else {
            put(bits, 0b1111, 4);
            put(bits, static_cast<uint64_t>(dod), 64);
        }

        const uint64_t cur = bits_of(values[i]);
        const uint64_t x = cur ^ prev_bits;
        prev_bits = cur;
        if (x == 0) {
            put(bits, 0, 1);
            continue;
        }
        int leading = count_leading_zeros(x);
        if (leading > 31) leading = 31;
        const int trailing = count_trailing_zeros(x);
        const bool can_reuse =
            prev_leading != 64 && leading >= prev_leading && trailing >= prev_trailing;
        const int reuse_cost = 1 + (64 - prev_leading - prev_trailing);
        const int fresh_cost = 1 + 5 + 6 + (64 - leading - trailing);
        put(bits, 1, 1);
        if (can_reuse && reuse_cost <= fresh_cost) {
            put(bits, 0, 1);
            put(bits, x >> prev_trailing, 64 - prev_leading - prev_trailing);
        } else {
            const int width = 64 - leading - trailing;
            put(bits, 1, 1);
            put(bits, static_cast<uint64_t>(leading), 5);
            put(bits, static_cast<uint64_t>(width & 63), 6);
            put(bits, x >> trailing, width);
            prev_leading = leading;
            prev_trailing = trailing;
        }
    }
    return pack(bits);
}

class SlowReader {
public:
    SlowReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}
    uint64_t get(int count) {
        uint64_t out = 0;
        for (int i = 0; i < count; ++i) {
            if (pos_ >= size_ * 8) throw std::out_of_range("reference reader ran off the end");
            const uint8_t byte = data_[pos_ / 8];
            const int bit = (byte >> (7 - (pos_ % 8))) & 1;
            out = (out << 1) | static_cast<uint64_t>(bit);
            ++pos_;
        }
        return out;
    }
    int bit() { return static_cast<int>(get(1)); }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

inline int64_t widen(uint64_t raw, int width) {
    const uint64_t sign = uint64_t(1) << (width - 1);
    if (raw & sign) return static_cast<int64_t>(raw) - static_cast<int64_t>(sign << 1);
    return static_cast<int64_t>(raw);
}

inline void decode(const std::vector<uint8_t>& blob, std::vector<int64_t>& timestamps,
                   std::vector<double>& values) {
    SlowReader reader(blob.data(), blob.size());
    if (reader.get(32) != kMagic) throw std::runtime_error("not an XSC1 stream");
    if (reader.get(8) != kVersion) throw std::runtime_error("unsupported XSC version");
    const uint64_t n = reader.get(64);
    timestamps.clear();
    values.clear();
    if (n == 0) return;
    timestamps.reserve(n);
    values.reserve(n);

    int64_t ts = static_cast<int64_t>(reader.get(64));
    uint64_t vbits = reader.get(64);
    timestamps.push_back(ts);
    values.push_back(double_of(vbits));

    int64_t delta = 0;
    int leading = 64;
    int trailing = 0;

    for (uint64_t i = 1; i < n; ++i) {
        int64_t dod = 0;
        if (reader.bit() == 0) {
            dod = 0;
        } else if (reader.bit() == 0) {
            dod = widen(reader.get(7), 7);
        } else if (reader.bit() == 0) {
            dod = widen(reader.get(9), 9);
        } else if (reader.bit() == 0) {
            dod = widen(reader.get(12), 12);
        } else {
            dod = static_cast<int64_t>(reader.get(64));
        }
        delta += dod;
        ts += delta;
        timestamps.push_back(ts);

        if (reader.bit() == 1) {
            if (reader.bit() == 1) {
                leading = static_cast<int>(reader.get(5));
                int width = static_cast<int>(reader.get(6));
                if (width == 0) width = 64;
                trailing = 64 - leading - width;
            }
            const int width = 64 - leading - trailing;
            vbits ^= reader.get(width) << trailing;
        }
        values.push_back(double_of(vbits));
    }
}

} // namespace reference
} // namespace xsig
