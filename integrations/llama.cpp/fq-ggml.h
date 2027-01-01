/* SPDX-License-Identifier: Apache-2.0 */
/* Private read-only FQ hooks. Included by ggml C units after ggml.h. */
#ifndef FQ_GGML_BRIDGE_H
#define FQ_GGML_BRIDGE_H

#include "fuguequant.h"
#include <float.h>

static inline size_t fq_ggml_row_bytes(uint32_t d, int64_t n) {
    const size_t block = fq_packet_values(d);
    const size_t width = fq_packet_bytes(d);
    GGML_ASSERT(block && width && n > 0 && (uint64_t)n % block == 0);
    GGML_ASSERT((uint64_t)n / block <= SIZE_MAX / width);
    return (size_t)((uint64_t)n / block) * width;
}

static inline bool fq_ggml_valid(uint32_t d, const void *p, size_t bytes) {
    const size_t block = fq_packet_values(d);
    const size_t width = fq_packet_bytes(d);
    float tmp[1024];
    if (!p || !width || !bytes || bytes % width != 0 || !block || block > 1024) return false;
    for (size_t offset = 0; offset < bytes; offset += width) {
        if (fq_decode_f32(p, bytes, offset, d, 0, block, tmp) != FQ_OK) return false;
    }
    return true;
}

/* nrows=1 means the caller has already applied the weight and input strides. */
#define FQ_GGML_HOOKS(D)                                                              \
    static inline void fq_to_float_##D(const void *p, float *out, int64_t n) {          \
        const size_t bytes = fq_ggml_row_bytes(D, n);                                 \
        int rc = fq_decode_f32(p, bytes, 0, D, 0, (size_t)n, out);                    \
        if (rc != FQ_OK) GGML_ABORT("FQ decode: %s", fq_status_string(rc));           \
    }                                                                                 \
    static inline void fq_dot_##D(int n, float *s, size_t bs, const void *w,           \
                                   size_t bx, const void *x, size_t by, int nrc) {     \
        (void)bs; (void)bx; (void)by;                                                 \
        GGML_ASSERT(nrc == 1);                                                        \
        const size_t bytes = fq_ggml_row_bytes(D, n);                                 \
        double result;                                                                \
        int rc = fq_dot_f32(w, bytes, 0, D, 0, (size_t)n, (const float *)x, &result);  \
        if (rc != FQ_OK) GGML_ABORT("FQ dot: %s", fq_status_string(rc));              \
        GGML_ASSERT(result <= FLT_MAX && result >= -FLT_MAX);                         \
        *s = (float)result;                                                           \
    }

FQ_GGML_HOOKS(16)
FQ_GGML_HOOKS(32)
FQ_GGML_HOOKS(64)
FQ_GGML_HOOKS(128)
#undef FQ_GGML_HOOKS
#endif
