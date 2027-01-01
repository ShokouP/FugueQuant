/* SPDX-License-Identifier: Apache-2.0 */
/* FugueQuant CPU packet decoder, ABI 1. See docs/SDK-ABI.md. */
#ifndef FUGUEQUANT_NATIVE_H_INCLUDED
#define FUGUEQUANT_NATIVE_H_INCLUDED

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(FQ_BUILD_SHARED)
#define FQ_API __declspec(dllexport)
#elif defined(_WIN32) && defined(FQ_USE_SHARED)
#define FQ_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#define FQ_API __attribute__((visibility("default")))
#else
#define FQ_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FQ_ABI_VERSION 1u

enum fq_status {
    FQ_OK = 0,
    FQ_E_ARGUMENT = 1,
    FQ_E_DIMENSION = 2,
    FQ_E_RANGE = 3,
    FQ_E_CODE = 4,
    FQ_E_GAIN = 5,
    FQ_E_VECTOR = 6
};

FQ_API uint32_t fq_abi_version(void);
FQ_API const char *fq_status_string(int status);
/* Return zero for unsupported d. */
FQ_API size_t fq_packet_bytes(uint32_t d);
FQ_API size_t fq_packet_values(uint32_t d);

/* data[0..bytes) is a readable byte buffer. offset is the byte index of
 * the first packet in a homogeneous run. first and count are scalar units
 * relative to that packet. count must be positive. Restrict the range to
 * real positions of this run, excluding padding. Only touched packets are
 * checked. No header is parsed. All output is in native host byte order.
 *
 * Inputs must remain stable. Supply disjoint, suitably aligned typed output
 * storage for count elements. No output is changed on a nonzero return.
 */
FQ_API int fq_decode_f32(const void *data, size_t bytes, size_t offset, uint32_t d,
                         size_t first, size_t count, float *out);
FQ_API int fq_decode_bf16(const void *data, size_t bytes, size_t offset, uint32_t d,
                          size_t first, size_t count, uint16_t *out);

/* Sum decoded FP32 weights times x[0..count) in order in a double. The
 * output is one double. x must be finite. Same packet and range rules. */
FQ_API int fq_dot_f32(const void *data, size_t bytes, size_t offset, uint32_t d,
                      size_t first, size_t count, const float *x, double *out);

#ifdef __cplusplus
}
#endif
#endif
