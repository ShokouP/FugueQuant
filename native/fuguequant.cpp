// SPDX-License-Identifier: Apache-2.0
// Portable scalar reference for the FugueQuant packet ABI.
// Implements the conventions in fuguequant/_codec.py and csrc/read35.c.
#include "fuguequant.h"

#include <float.h>
#include <limits.h>
#include <string.h>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "FugueQuant requires precise floating point. Disable fast math."
#endif

static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
              FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53,
              "FugueQuant requires binary32 and binary64");

namespace {

struct Wide { uint64_t lo, hi; };

#include "codebooks.inc"

struct Packet { size_t values, bytes; };

Packet packet(uint32_t d) {
    switch (d) {
        case 16:  return Packet{256, 258};
        case 32:  return Packet{256, 130};
        case 64:  return Packet{1024, 258};
        case 128: return Packet{128, 18};
        default:  return Packet{0, 0};
    }
}

// The file is little-endian. Packet starts have no alignment requirement.
uint64_t read64(const uint8_t *p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

Wide read128(const uint8_t *p) {
    return Wide{read64(p), read64(p + 8)};
}

uint16_t read16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0] | (uint32_t(p[1]) << 8));
}

float as_float(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

uint32_t bits_of(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

float decode_gain(uint16_t h) {
    // Validation permits both signs of zero and finite positive binary16.
    if (h == 0x8000u) return as_float(0x80000000u);
    const uint32_t exponent = (h >> 10) & 31u;
    const uint32_t mantissa = h & 1023u;
    if (!exponent) return float(mantissa) * (1.0f / 16777216.0f);
    return as_float(((exponent + 112u) << 23) | (mantissa << 13));
}

uint16_t as_bf16(float value) {
    const uint32_t bits = bits_of(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

bool ge(Wide a, Wide b) {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

Wide add(Wide a, Wide b) {
    const uint64_t lo = a.lo + b.lo;
    return Wide{lo, a.hi + b.hi + uint64_t(lo < a.lo)};
}

Wide sub(Wide a, Wide b) {
    return Wide{a.lo - b.lo, a.hi - b.hi - uint64_t(a.lo < b.lo)};
}

Wide reduced_sum(Wide a, Wide b, Wide q) {
    // Both inputs are below a modulus smaller than 2^127.
    Wide s = add(a, b);
    return ge(s, q) ? sub(s, q) : s;
}

uint32_t rounded_digit(Wide r, Wide q) {
    // Round 2^32 r / q to the nearest integer, then retain the low word.
    uint32_t digit = 0;
    for (unsigned bit = 0; bit < 32; ++bit) {
        r = add(r, r);
        digit <<= 1;
        if (ge(r, q)) {
            r = sub(r, q);
            ++digit;
        }
    }
    return digit + uint32_t(ge(add(r, r), q));
}

template <size_t D> struct Digits {
    uint32_t values[16][256][D];

    Digits(Wide q, const Wide (&basis)[D]) {
        for (size_t i = 0; i < D; ++i) {
            Wide unit = basis[i];
            for (size_t j = 0; j < 16; ++j) {
                Wide r = {0, 0};
                for (size_t k = 0; k < 256; ++k) {
                    values[j][k][i] = rounded_digit(r, q);
                    r = reduced_sum(r, unit, q);
                }
                unit = r;
            }
        }
    }
};

// Built once during C++ runtime startup. Keep both tables read-only during
// decode, without a per-call guard or a platform-specific threading library.
const Digits<16> lut16(modulus_16, basis_16);
const Digits<32> lut32(modulus_32, basis_32);

float repair(const uint8_t *p, Wide unit, Wide q) {
    // Resolve the side of the centered wrap with the exact residue.
    Wide r = {0, 0};
    for (size_t j = 0; j < 16; ++j) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            if ((p[j] >> bit) & 1u) r = reduced_sum(r, unit, q);
            unit = reduced_sum(unit, unit, q);
        }
    }
    return ge(q, add(r, r)) ? 0.5f : -0.5f;
}

template <size_t D>
void continuant(const uint8_t *p, Wide q, const Wide (&basis)[D],
                float beta, float gain, float *out, const Digits<D> &lut) {
    uint32_t acc[D] = {};
    for (size_t j = 0; j < 16; ++j)
        for (size_t i = 0; i < D; ++i) acc[i] += lut.values[j][p[j]][i];
    for (size_t i = 0; i < D; ++i) {
        const uint32_t u = acc[i];
        const int64_t v = u < 0x80000000u ? int64_t(u) : int64_t(u) - INT64_C(4294967296);
        float x = float(v) * (1.0f / 4294967296.0f);
        if (u > 0x80000000u - 10u && u < 0x80000000u + 10u)
            x = repair(p, basis[i], q);
        // Both factors are separately rounded to FP32 before the FP64 expression.
        const float bx = beta * x;
        const float xx = x * x;
        out[i] = float(double(bx) * double(xx) + double(x)) * gain;
    }
}

void orbit(const uint8_t *p, unsigned rate, const uint32_t *palette,
           float gain, float *out) {
    unsigned state = (p[15] >> 3) & 15u;
    const unsigned mask = (1u << rate) - 1u;
    for (unsigned bit = 0; bit < 128; bit += rate) {
        const unsigned next = (p[bit >> 3] >> (bit & 7u)) & mask;
        const unsigned edge = state | (next << 4);
        const unsigned table = bit + rate == 128 ? (16u << rate) : 0u;
        *out++ = as_float(palette[table + edge]) * gain;
        state = edge >> rate;
    }
}

void inverse_walsh(float *x) {
    for (unsigned k = 1; k < 32; k *= 2) {
        for (unsigned i = 0; i < 32; i += 2 * k) {
            for (unsigned j = i; j < i + k; ++j) {
                const float a = x[j], b = x[j + k];
                x[j] = a + b;
                x[j + k] = a - b;
            }
        }
    }
    for (unsigned i = 0; i < 32; ++i) {
        const float value = x[i] * 0.1767766952966369f;
        x[i] = ((0x3a7df192u >> i) & 1u) ? -value : value;
    }
}

int validate_packet(const uint8_t *p, uint32_t d, Packet spec) {
    const uint16_t h = read16(p + spec.bytes - 2);
    if (h >= 0x7c00u && h != 0x8000u) return FQ_E_GAIN;
    const Wide orbit_limit = {UINT64_MAX, UINT64_C(0x7fffffffffffffff)};
    const Wide limit = d == 16 ? modulus_16 : (d == 32 ? modulus_32 : orbit_limit);
    for (size_t j = 0; j < spec.bytes - 2; j += 16)
        if (ge(read128(p + j), limit)) return FQ_E_CODE;
    return FQ_OK;
}

void decode_packet(const uint8_t *p, uint32_t d, Packet spec, float *weights) {
    const float gain = decode_gain(read16(p + spec.bytes - 2));
    for (size_t i = 0; i < spec.values; i += d, p += 16) {
        switch (d) {
            case 16: continuant(p, modulus_16, basis_16, beta_16, gain, weights + i, lut16); break;
            case 32: continuant(p, modulus_32, basis_32, beta_32, gain, weights + i, lut32); break;
            case 64: orbit(p, 2, orbit_64, gain, weights + i); break;
            case 128: orbit(p, 1, orbit_128, gain, weights + i); break;
        }
    }
    for (size_t j = 0; j < spec.values; j += 32) inverse_walsh(weights + j);
}

// A range is expressed in physical packet bytes and logical scalar positions.
// Preflight all touched packets before changing any destination.
int process(const void *data, size_t bytes, size_t offset, uint32_t d, size_t first,
            size_t count, float *f32, uint16_t *bf16, const float *x, double *dot) {
    if (!data || !count || (!f32 && !bf16 && !(x && dot))) return FQ_E_ARGUMENT;
    const Packet spec = packet(d);
    if (!spec.bytes) return FQ_E_DIMENSION;
    if (offset > bytes || count > SIZE_MAX / sizeof(float) || first > SIZE_MAX - count)
        return FQ_E_RANGE;
    const size_t start = first / spec.values;
    const size_t end = (first + count - 1) / spec.values;
    if (end >= (bytes - offset) / spec.bytes) return FQ_E_RANGE;
    const uint8_t *base = static_cast<const uint8_t *>(data) + offset;
    for (size_t i = start; i <= end; ++i) {
        const int rc = validate_packet(base + i * spec.bytes, d, spec);
        if (rc != FQ_OK) return rc;
    }
    if (x) {
        for (size_t i = 0; i < count; ++i)
            if ((bits_of(x[i]) & 0x7f800000u) == 0x7f800000u) return FQ_E_VECTOR;
    }

    float weights[1024];
    double sum = 0.0;
    size_t skip = first % spec.values;
    size_t at = 0;
    for (size_t i = start; i <= end; ++i) {
        decode_packet(base + i * spec.bytes, d, spec, weights);
        const size_t avail = spec.values - skip;
        const size_t n = count - at < avail ? count - at : avail;
        if (f32) {
            memcpy(f32 + at, weights + skip, n * sizeof(float));
        } else if (bf16) {
            for (size_t j = 0; j < n; ++j) bf16[at + j] = as_bf16(weights[skip + j]);
        } else {
            for (size_t j = 0; j < n; ++j)
                sum += double(weights[skip + j]) * double(x[at + j]);
        }
        at += n;
        skip = 0;
    }
    if (dot) *dot = sum;
    return FQ_OK;
}

}  // namespace

extern "C" {

uint32_t fq_abi_version(void) { return FQ_ABI_VERSION; }
size_t fq_packet_bytes(uint32_t d) { return packet(d).bytes; }
size_t fq_packet_values(uint32_t d) { return packet(d).values; }

const char *fq_status_string(int status) {
    switch (status) {
        case FQ_OK: return "success";
        case FQ_E_ARGUMENT: return "null pointer or zero count";
        case FQ_E_DIMENSION: return "unsupported coding dimension";
        case FQ_E_RANGE: return "invalid range or truncated packet";
        case FQ_E_CODE: return "invalid or reserved codeword";
        case FQ_E_GAIN: return "invalid packet gain";
        case FQ_E_VECTOR: return "nonfinite vector input";
        default: return "unknown FugueQuant status";
    }
}

int fq_decode_f32(const void *data, size_t bytes, size_t offset, uint32_t d,
                  size_t first, size_t count, float *out) {
    return process(data, bytes, offset, d, first, count, out, nullptr, nullptr, nullptr);
}

int fq_decode_bf16(const void *data, size_t bytes, size_t offset, uint32_t d,
                   size_t first, size_t count, uint16_t *out) {
    return process(data, bytes, offset, d, first, count, nullptr, out, nullptr, nullptr);
}

int fq_dot_f32(const void *data, size_t bytes, size_t offset, uint32_t d,
               size_t first, size_t count, const float *x, double *out) {
    return process(data, bytes, offset, d, first, count, nullptr, nullptr, x, out);
}

}  // extern "C"
