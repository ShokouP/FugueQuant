/* SPDX-License-Identifier: Apache-2.0 */
/* C99 functional test. Build normally against the add-on, or define
 * FQSCI_TRACE and link only ABI 1 to check every call into the decoder. */
#include "dot_many.h"
#include <stdio.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #cond); return 1; \
} } while (0)

static unsigned batches, dots, packets, failures;

#ifdef FQSCI_TRACE
static size_t next, left, calls;
static int wrong;
static int observed(const void *p, size_t bytes, size_t offset, uint32_t d,
                    size_t first, size_t n, float *out) {
    size_t span = fq_packet_values(d);
    size_t room = span - next % span;
    size_t take = room < left ? room : left;
    if (first != next || n != take || n == 0) wrong = 1;
    next += take;
    left -= take;
    ++calls;
    return fq_decode_f32(p, bytes, offset, d, first, n, out);
}
#define fq_decode_f32 observed
#include "dot_many.c"
#undef fq_decode_f32
#endif

enum { PAD = 3, NPACK = 6, LIMIT = 1024 * NPACK };
static unsigned char data[PAD + 258 * NPACK];
static float x[LIMIT * 8];

static void make_input(size_t width) {
    static const unsigned gain[NPACK] = {0x3c00,0,0x8000,1,0x7bff,0x38b7};
    uint32_t t = 9341;
    size_t i, j;
    memset(data, 0, sizeof data);
    for (i = 0; i < NPACK; ++i) {
        unsigned char *p = data + PAD + i * width;
        for (j = 0; j < width - 2; ++j) {
            t = t * 1664525u + 1013904223u;
            if ((j & 15u) < 8u) p[j] = (unsigned char)(t >> 24);
        }
        p[width-2] = (unsigned char)gain[i];
        p[width-1] = (unsigned char)(gain[i] >> 8);
    }
    for (i = 0; i < LIMIT * 8; ++i) {
        t = t * 1664525u + 1013904223u;
        x[i] = (float)((int)(t % 10007) - 5003) / 997.0f;
    }
}

static int good(uint32_t d, size_t first, size_t n, size_t k) {
    const size_t width = fq_packet_bytes(d), span = fq_packet_values(d);
    const size_t bytes = PAD + NPACK * width;
    const size_t touched = (first + n - 1) / span - first / span + 1;
    double y[10], ref;
    size_t i;
    int rc;
    for (i = 0; i < 10; ++i) y[i] = 35.25;
#ifdef FQSCI_TRACE
    next = first; left = n; calls = 0; wrong = 0;
#endif
    rc = fqsci_dot_many_f32(data, bytes, PAD, d, first, n, x, k, y + 1);
    CHECK(rc == FQ_OK);
#ifdef FQSCI_TRACE
    CHECK(!wrong && !left && calls == touched && next == first + n);
#endif
    CHECK(y[0] == 35.25);
    for (i = k+1; i < 10; ++i) CHECK(y[i] == 35.25);
    for (i = 0; i < k; ++i) {
        rc = fq_dot_f32(data, bytes, PAD, d, first, n, x + i * n, &ref);
        CHECK(rc == FQ_OK && memcmp(&ref, y + 1 + i, sizeof ref) == 0);
        if (first >= span && first+n <= 3*span) CHECK(ref == 0.0);
    }
    ++batches;
    dots += (unsigned)k;
    packets += (unsigned)touched;
    return 0;
}

static int bad(const void *p, size_t bytes, size_t offset, uint32_t d, size_t first,
               size_t n, const float *v, size_t k, int expect) {
    double out[8], copy[8];
    int rc;
    size_t i;
    for (i = 0; i < 8; ++i) out[i] = (double)i - 42.25;
    memcpy(copy, out, sizeof out);
    rc = fqsci_dot_many_f32(p, bytes, offset, d, first, n, v, k, out);
    CHECK(rc == expect && memcmp(out, copy, sizeof out) == 0);
    ++failures;
    return 0;
}

static int run(uint32_t d) {
    const size_t w = fq_packet_bytes(d), s = fq_packet_values(d);
    const size_t len = PAD + NPACK * w;
    const size_t intervals[][2] = {
        {0,1},{1,s-1},{s-1,2},{s+3,2*s-3},{2*s+1,s-1},{4*s-7,s+4},
        {5*s+17,23},{0,6*s},{3*s,s},{6*s-1,1},{23,5*s+34}
    };
    size_t j,k;
    uint32_t invalid = 0x7fc00000u;
    make_input(w);
    for (j = 0; j < sizeof intervals / sizeof intervals[0]; ++j)
        for (k = 1; k <= 8; ++k)
            CHECK(!good(d, intervals[j][0], intervals[j][1], k));

    CHECK(!bad(NULL,len,PAD,d,0,1,x,1,FQ_E_ARGUMENT));
    CHECK(!bad(data,len,PAD,d,0,1,NULL,1,FQ_E_ARGUMENT));
    CHECK(fqsci_dot_many_f32(data,len,PAD,d,0,1,x,1,NULL) == FQ_E_ARGUMENT);
    ++failures;
    CHECK(!bad(data,len,PAD,d,0,0,x,1,FQ_E_ARGUMENT));
    CHECK(!bad(data,len,PAD,d,0,1,x,0,FQ_E_ARGUMENT));
    CHECK(!bad(data,len,PAD,d,0,1,x,9,FQ_E_ARGUMENT));
    CHECK(!bad(data,len,PAD,1,0,1,x,1,FQ_E_DIMENSION));
    CHECK(!bad(data,len,len+1,d,0,1,x,1,FQ_E_RANGE));
    CHECK(!bad(data,len,PAD,d,SIZE_MAX,1,x,1,FQ_E_RANGE));
    CHECK(!bad(data,len,PAD,d,0,SIZE_MAX/8,x,8,FQ_E_RANGE));
    CHECK(!bad(data,len-1,PAD,d,0,6*s,x,8,FQ_E_RANGE));
    CHECK(!bad(data,len,PAD,d,6*s-1,2,x,8,FQ_E_RANGE));

    memcpy(x+8*6*s-1,&invalid,sizeof invalid);
    CHECK(!bad(data,len,PAD,d,0,6*s,x,8,FQ_E_VECTOR));
    invalid = 0x7f800000u;
    memcpy(x,&invalid,sizeof invalid);
    CHECK(!bad(data,len,PAD,d,0,6*s,x,8,FQ_E_VECTOR));
    data[len-1] = 0x7cu;
    CHECK(!bad(data,len,PAD,d,0,6*s,x,8,FQ_E_GAIN));
    make_input(w);
    data[len-1] = 0x7cu;
    CHECK(!bad(data,len,PAD,d,0,6*s,x,8,FQ_E_GAIN));
    CHECK(!good(d,0,5*s,8));
    make_input(w);
    memset(data+PAD+5*w,0xff,16);
    CHECK(!bad(data,len,PAD,d,0,6*s,x,8,FQ_E_CODE));
    make_input(w);
    memset(data+PAD,0xff,16);
    CHECK(!good(d,s+3,3*s,7));
    return 0;
}

int main(void) {
    CHECK(fq_abi_version() == FQ_ABI_VERSION);
    CHECK(!run(16) && !run(32) && !run(64) && !run(128));
    printf("batches=%u ordered_dots=%u packet_calls=%u errors=%u",
           batches,dots,packets,failures);
#ifdef FQSCI_TRACE
    puts(" traced");
#else
    puts(" expected");
#endif
    return 0;
}
