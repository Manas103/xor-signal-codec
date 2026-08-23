// nanobind bindings. The decoded stream is read from Python without a copy.
//
// The claim needs stating precisely, because "zero copy" is used loosely and
// this is not a memory-mapped format. Decoding a compressed stream has to
// materialize the values somewhere: the bits on disk are not float64s and no
// amount of pointer arithmetic makes them so. What is avoided is the *second*
// copy, the one a naive binding pays when it builds a std::vector and then
// converts it to a Python list or a fresh NumPy array. Here the decoder writes
// straight into the two buffers that Python will view, and `values` hands back
// an ndarray aliasing that exact memory.
//
// Decoded owns those buffers; every ndarray is constructed with the Decoded
// Python object as its `owner`, so nanobind keeps it alive for as long as any
// view survives, and the scalar type is const so NumPy marks the arrays
// non-writeable. `values_ptr()` exists purely so the test suite can assert
// address equality, which is the only evidence that "no copy" means anything.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "signal_generator.hpp"
#include "xor_codec.hpp"

namespace nb = nanobind;
using namespace xsig;

// Not in an anonymous namespace: nanobind needs a linkable type name to bind
// std::unique_ptr<Decoded> return values, and an anonymous-namespace type fails
// the conversion at call time rather than at build time.
namespace xsigpy {

using ValueArray = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig>;
using TimeArray = nb::ndarray<nb::numpy, const int64_t, nb::ndim<1>, nb::c_contig>;

// Holds one decoded stream. Deliberately not convertible to a list or a tuple:
// every accessor is a view, so there is no path through this class that
// silently copies.
struct Decoded {
    std::vector<int64_t> timestamps;
    std::vector<double> values;

    size_t size() const { return values.size(); }
};

using InputTimes = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using InputValues = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

} // namespace xsigpy

using namespace xsigpy;

NB_MODULE(xorsig_ext, m) {
    m.doc() =
        "Gorilla-style XOR codec for irregularly timestamped float64 streams.\n"
        "Decoded streams are read back as NumPy views over the decoder's own buffers.";

    nb::class_<CodecStats>(m, "CodecStats")
        .def_ro("samples", &CodecStats::samples)
        .def_ro("header_bits", &CodecStats::header_bits)
        .def_ro("timestamp_bits", &CodecStats::timestamp_bits)
        .def_ro("value_bits", &CodecStats::value_bits)
        .def_ro("value_zero_xor", &CodecStats::value_zero_xor)
        .def_ro("value_window_reuse", &CodecStats::value_window_reuse)
        .def_ro("value_new_window", &CodecStats::value_new_window)
        .def_ro("ts_dod_zero", &CodecStats::ts_dod_zero)
        .def_ro("ts_dod_7", &CodecStats::ts_dod_7)
        .def_ro("ts_dod_9", &CodecStats::ts_dod_9)
        .def_ro("ts_dod_12", &CodecStats::ts_dod_12)
        .def_ro("ts_dod_64", &CodecStats::ts_dod_64)
        .def_prop_ro("value_bits_per_sample", &CodecStats::value_bits_per_sample)
        .def_prop_ro("timestamp_bits_per_sample", &CodecStats::timestamp_bits_per_sample)
        .def_prop_ro("total_bits_per_sample", &CodecStats::total_bits_per_sample)
        .def("__repr__", [](const CodecStats& s) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "CodecStats(samples=%llu, value_bits_per_sample=%.2f, "
                          "timestamp_bits_per_sample=%.2f)",
                          (unsigned long long)s.samples, s.value_bits_per_sample(),
                          s.timestamp_bits_per_sample());
            return std::string(buf);
        });

    nb::class_<Decoded>(m, "Decoded")
        .def("__len__", &Decoded::size)
        .def_prop_ro(
            "values",
            [](nb::object self) {
                Decoded& d = nb::cast<Decoded&>(self);
                return ValueArray(d.values.data(), {d.values.size()}, self);
            },
            "Read-only NumPy view of the decoded values. Aliases the decoder's buffer.")
        .def_prop_ro(
            "timestamps",
            [](nb::object self) {
                Decoded& d = nb::cast<Decoded&>(self);
                return TimeArray(d.timestamps.data(), {d.timestamps.size()}, self);
            },
            "Read-only NumPy view of the decoded timestamps.")
        .def_prop_ro("values_ptr",
                     [](Decoded& d) { return reinterpret_cast<uintptr_t>(d.values.data()); },
                     "Address of the value buffer, so a test can prove no copy happened.")
        .def_prop_ro("timestamps_ptr", [](Decoded& d) {
            return reinterpret_cast<uintptr_t>(d.timestamps.data());
        });

    m.def(
        "encode",
        [](InputTimes timestamps, InputValues values) {
            if (timestamps.shape(0) != values.shape(0)) {
                throw std::invalid_argument("timestamps and values must be the same length");
            }
            const size_t n = static_cast<size_t>(values.shape(0));
            Encoder enc(n * 8 + 64);
            std::vector<uint8_t> blob;
            CodecStats stats;
            {
                nb::gil_scoped_release release;
                blob = enc.encode(timestamps.data(), values.data(), n);
                stats = enc.stats();
            }
            // bytes() copies once, which is unavoidable: Python's bytes is
            // immutable and owns its buffer. The zero-copy claim in this module
            // is about the decode path, and saying so here is cheaper than
            // being asked about it later.
            nb::bytes payload(reinterpret_cast<const char*>(blob.data()), blob.size());
            return nb::make_tuple(payload, stats);
        },
        nb::arg("timestamps").noconvert(), nb::arg("values").noconvert(),
        "Encode a stream. Returns (bytes, CodecStats). Input arrays must be C-contiguous "
        "int64 and float64; a float32 or int32 array is rejected rather than silently "
        "widened, because a codec that quietly changes your dtype is a data-loss bug "
        "waiting for a different day.");

    m.def(
        "decode",
        [](nb::bytes blob) {
            const auto* data = reinterpret_cast<const uint8_t*>(blob.c_str());
            const size_t size = blob.size();
            auto out = std::make_unique<Decoded>();
            {
                nb::gil_scoped_release release;
                const uint64_t n = Decoder::sample_count(data, size);
                out->timestamps.resize(n);
                out->values.resize(n);
                // Decodes straight into the buffers Python will view. There is
                // no intermediate container and no second pass.
                Decoder::decode(data, size, out->timestamps.data(), out->values.data(),
                                static_cast<size_t>(n));
            }
            return out;
        },
        nb::arg("blob"), "Decode into a Decoded object whose arrays are views, not copies.");

    m.def(
        "sample_count",
        [](nb::bytes blob) {
            return Decoder::sample_count(reinterpret_cast<const uint8_t*>(blob.c_str()),
                                         blob.size());
        },
        nb::arg("blob"), "Read the sample count out of the header without decoding.");

    // Exposed so the Python tests and the Python-side benchmark generate the
    // same streams the C++ benchmark does, rather than a NumPy approximation of
    // them that would quietly compress differently.
    nb::enum_<SignalKind>(m, "SignalKind")
        .value("QuantizedSensor", SignalKind::QuantizedSensor)
        .value("TickPrice", SignalKind::TickPrice)
        .value("Utilization", SignalKind::Utilization)
        .value("SmoothPhysical", SignalKind::SmoothPhysical)
        .value("HighEntropy", SignalKind::HighEntropy);

    m.def(
        "generate",
        [](SignalKind kind, size_t n, uint32_t seed, double gap_jitter, int64_t tick_ns) {
            auto out = std::make_unique<Decoded>();
            {
                nb::gil_scoped_release release;
                auto stream = generate(kind, n, seed, gap_jitter, tick_ns);
                out->timestamps = std::move(stream.timestamps);
                out->values = std::move(stream.values);
            }
            return out;
        },
        nb::arg("kind"), nb::arg("n"), nb::arg("seed") = (uint32_t)1,
        nb::arg("gap_jitter") = 0.6, nb::arg("tick_ns") = (int64_t)1,
        "Generate one of the five synthetic signal families, as views.");

    m.def("kind_name", [](SignalKind k) { return std::string(kind_name(k)); });
    m.def("kind_note", [](SignalKind k) { return std::string(kind_note(k)); });
}
