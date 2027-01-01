/* SPDX-License-Identifier: Apache-2.0 */
/* A C caller operating on an unaligned, valid d128 packet. */
#include "fuguequant.h"
#include <stdio.h>

int main(void) {
    /* One unrelated byte, one zero codeword, then a binary16 gain of 1. */
    uint8_t buffer[19] = {0};
    const float x[4] = {1.0f, -0.5f, 0.25f, 2.0f};
    float w[4];
    uint16_t b[4];
    double dot = 0.0, reference = 0.0;
    int rc;
    unsigned i;
    buffer[0] = 0xab;
    buffer[18] = 0x3c;
    if (fq_abi_version() != FQ_ABI_VERSION || fq_packet_bytes(128) != 18 ||
        fq_packet_values(128) != 128) return 1;
    rc = fq_decode_f32(buffer, sizeof buffer, 1, 128, 124, 4, w);
    if (!rc) rc = fq_decode_bf16(buffer, sizeof buffer, 1, 128, 124, 4, b);
    if (!rc) rc = fq_dot_f32(buffer, sizeof buffer, 1, 128, 124, 4, x, &dot);
    if (rc) {
        fprintf(stderr, "FQ error: %s\n", fq_status_string(rc));
        return 1;
    }
    for (i = 0; i < 4; ++i) reference += (double)w[i] * x[i];
    printf("w[124] = %.9g, BF16 = 0x%04x, dot = %.17g\n",
           (double)w[0], (unsigned)b[0], dot);
    return reference == dot && dot != 0.0 ? 0 : 1;
}
