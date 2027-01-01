/* SPDX-License-Identifier: Apache-2.0 */
/* Optional CPU operations using the unchanged FugueQuant packet ABI 1. */
#ifndef FQSCI_DOT_MANY_H_INCLUDED
#define FQSCI_DOT_MANY_H_INCLUDED

#include "../fuguequant.h"

#if defined(_WIN32) && defined(FQSCI_BUILD_SHARED)
# define FQSCI_API __declspec(dllexport)
#elif defined(_WIN32) && defined(FQSCI_USE_SHARED)
# define FQSCI_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
# define FQSCI_API __attribute__((visibility("default")))
#else
# define FQSCI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* One homogeneous packet range, as in fq_dot_f32. vectors is a contiguous
 * row-major [nrhs][count] array of finite float values, 1 <= nrhs <= 8.
 * out has space for nrhs doubles. Use stable inputs and disjoint, naturally
 * aligned typed buffers. Packet bytes may start at any byte offset.
 * Return an fq_status. A nonzero status leaves all output bytes unchanged.
 * The caller checks the run boundary and excludes logical tail padding.
 */
FQSCI_API int fqsci_dot_many_f32(const void *data, size_t bytes, size_t offset,
                                uint32_t d, size_t first, size_t count,
                                const float *vectors, size_t nrhs, double *out);

#ifdef __cplusplus
}
#endif
#endif
