// Bit-level writer and reader.
//
// The codec spends all of its time here, so the writer accumulates into a
// 64-bit register and flushes whole words rather than touching a byte per bit.
// The reader mirrors it with a 64-bit lookahead. Both are deliberately small
// and deliberately boring: every interesting decision in this project is in
// xor_codec.hpp, and a bit writer that is clever is a bit writer that is wrong.
//
// Bit order is most significant first within each byte, so a stream written by
// this and read by the reference reader in reference_codec.hpp (which walks one
// bit at a time with shifts and no word tricks) agree by construction. That
// agreement is what the oracle test checks.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xsig {

class BitWriter {
public:
    explicit BitWriter(size_t reserve_bytes = 1024) { bytes_.reserve(reserve_bytes); }

    // Writes the low `count` bits of `value`, most significant of those first.
    void write(uint64_t value, int count) {
        if (count <= 0) return;
        if (count > 64) throw std::invalid_argument("BitWriter::write count > 64");
        if (count < 64) value &= (uint64_t(1) << count) - 1;

        int room = 64 - used_;
        if (count <= room) {
            acc_ = (count == 64) ? value : ((acc_ << count) | value);
            used_ += count;
        } else {
            int high = count - room;             // bits that go into the current word
            uint64_t high_part = value >> high;  // top `room` bits of value
            acc_ = (acc_ << room) | high_part;
            used_ = 64;
            flush_word();
            acc_ = value & ((uint64_t(1) << high) - 1);
            used_ = high;
        }
        if (used_ == 64) flush_word();
        bit_count_ += count;
    }

    void write_bit(int bit) { write(static_cast<uint64_t>(bit & 1), 1); }

    // Pads the final partial byte with zeros. Idempotent.
    void finish() {
        if (finished_) return;
        while (used_ % 8 != 0) write_bit(0);
        while (used_ > 0) {
            int shift = used_ - 8;
            bytes_.push_back(static_cast<uint8_t>((acc_ >> shift) & 0xFF));
            used_ -= 8;
        }
        acc_ = 0;
        finished_ = true;
    }

    const std::vector<uint8_t>& bytes() const { return bytes_; }
    std::vector<uint8_t> take() { finish(); return std::move(bytes_); }
    uint64_t bit_count() const { return bit_count_; }

private:
    void flush_word() {
        for (int shift = 56; shift >= 0; shift -= 8) {
            bytes_.push_back(static_cast<uint8_t>((acc_ >> shift) & 0xFF));
        }
        acc_ = 0;
        used_ = 0;
    }

    std::vector<uint8_t> bytes_;
    uint64_t acc_ = 0;
    int used_ = 0;
    uint64_t bit_count_ = 0;
    bool finished_ = false;
};

class BitReader {
public:
    BitReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    uint64_t read(int count) {
        if (count <= 0) return 0;
        if (count > 64) throw std::invalid_argument("BitReader::read count > 64");
        uint64_t out = 0;
        int remaining = count;
        while (remaining > 0) {
            if (bit_pos_ >= size_ * 8) throw std::out_of_range("BitReader ran off the end");
            size_t byte_index = bit_pos_ >> 3;
            int bit_in_byte = static_cast<int>(bit_pos_ & 7);
            int available = 8 - bit_in_byte;
            int take = remaining < available ? remaining : available;
            uint8_t byte = data_[byte_index];
            int shift = available - take;
            uint64_t chunk = (byte >> shift) & ((1u << take) - 1);
            out = (out << take) | chunk;
            bit_pos_ += static_cast<size_t>(take);
            remaining -= take;
        }
        return out;
    }

    int read_bit() { return static_cast<int>(read(1)); }
    size_t bit_pos() const { return bit_pos_; }
    bool exhausted() const { return bit_pos_ >= size_ * 8; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t bit_pos_ = 0;
};

} // namespace xsig
