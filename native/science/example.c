/* SPDX-License-Identifier: Apache-2.0 */
/* Two unaligned d128 packets, both unit gain. The range crosses the seam. */
#include "dot_many.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t blob[37] = {0};
    const float x[8] = {1, -0.5f, 0.25f, 2, 3, -1, 0, 0.125f};
    double y[2], ref;
    size_t j;
    int rc;
    blob[0] = 0xab;
    blob[18] = blob[36] = 0x3c;
    blob[19] = 0x5a;
    if (fq_abi_version() != 1) return 1;
    rc = fqsci_dot_many_f32(blob, sizeof blob, 1, 128, 126, 4, x, 2, y);
    if (rc) {
        fprintf(stderr, "FQ error: %s\n", fq_status_string(rc));
        return 1;
    }
    for (j = 0; j < 2; ++j) {
        rc = fq_dot_f32(blob, sizeof blob, 1, 128, 126, 4, x + 4 * j, &ref);
        if (rc || memcmp(y + j, &ref, sizeof ref)) return 1;
        printf("dot[%u] = %.17g\n", (unsigned)j, y[j]);
    }
    return 0;
}
