/* SPDX-License-Identifier: Apache-2.0 */
/* A bounded caller of the public ABI 1 decoder. Compile with precise FP. */
#include "dot_many.h"
#include <string.h>

#if FQ_ABI_VERSION != 1u
# error "This extension requires FugueQuant packet ABI 1."
#endif
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
# error "Disable fast math, reassociation and implicit contraction."
#endif

static int finite_block(const float *x, size_t n) {
    size_t i;
    unsigned bad = 0;
    for (i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, x + i, sizeof u);
        bad |= (u & 0x7f800000u) == 0x7f800000u;
    }
    return !bad;
}

/* Parallelism across vectors only. A lane's sum is never reset or regrouped
 * at a packet boundary. */
static void add_block(const float *w, const float *x, size_t stride,
                      size_t k, size_t n, double *s) {
    size_t i;
    for (; k >= 4; k -= 4) {
        double a = s[0], b = s[1], c = s[2], e = s[3];
        const float *x1 = x + stride, *x2 = x1 + stride, *x3 = x2 + stride;
        for (i = 0; i < n; ++i) {
            const double u = w[i];
            a += u * x[i];
            b += u * x1[i];
            c += u * x2[i];
            e += u * x3[i];
        }
        s[0] = a; s[1] = b; s[2] = c; s[3] = e;
        if (k == 4) return;
        x += 4 * stride;
        s += 4;
    }
    for (; k > 0; --k) {
        double a = *s;
        for (i = 0; i < n; ++i) a += (double)w[i] * x[i];
        *s++ = a;
        if (k > 1) x += stride;
    }
}

int fqsci_dot_many_f32(const void *data, size_t bytes, size_t offset,
                       uint32_t d, size_t first, size_t count,
                       const float *vectors, size_t nrhs, double *out) {
    float w[1024];
    double sums[8] = {0.0};
    size_t width, span, at = 0;
    int valid = 1;
    if (!data || !vectors || !out || !count || !nrhs || nrhs > 8)
        return FQ_E_ARGUMENT;
    width = fq_packet_bytes(d);
    span = fq_packet_values(d);
    if (!width || !span || span > sizeof w / sizeof *w)
        return FQ_E_DIMENSION;
    if (offset > bytes || count > SIZE_MAX / sizeof(float) / nrhs ||
        first > SIZE_MAX - count ||
        (first + count - 1) / span >= (bytes - offset) / width)
        return FQ_E_RANGE;

    while (at < count) {
        const size_t start = first + at;
        const size_t left = span - start % span;
        const size_t n = count - at < left ? count - at : left;
        const int rc = fq_decode_f32(data, bytes, offset, d, start, n, w);
        if (rc != FQ_OK) return rc;
        /* Keep checking later packets after a vector error. As in ABI 1,
         * packet errors take precedence over a nonfinite vector. */
        if (valid) {
            size_t v;
            for (v = 0; v < nrhs; ++v)
                if (!finite_block(vectors + v * count + at, n)) {
                    valid = 0;
                    break;
                }
            if (valid) add_block(w, vectors + at, count, nrhs, n, sums);
        }
        at += n;
    }
    if (!valid) return FQ_E_VECTOR;
    memcpy(out, sums, nrhs * sizeof *sums);
    return FQ_OK;
}
