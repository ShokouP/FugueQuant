// SPDX-License-Identifier: Apache-2.0
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Small integration check only. Feed trusted test fixtures, never a checkpoint.
static void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "FQ check failed: %s\n", message);
        std::exit(1);
    }
}

static uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static const ggml_type types[] = {
    GGML_TYPE_FQ16, GGML_TYPE_FQ32, GGML_TYPE_FQ64, GGML_TYPE_FQ128
};

static std::vector<uint8_t> example_file() {
    ggml_context *ctx = ggml_init({1024 * 1024, nullptr, false});
    gguf_context *file = gguf_init_empty();
    gguf_set_val_u32(file, "fuguequant.abi", 1);
    gguf_set_val_str(file, "fuguequant.format", "fq-packet-v1");
    std::vector<ggml_tensor *> weights;
    for (auto type : types) {
        ggml_tensor *w = ggml_new_tensor_2d(ctx, type, 1024, 3);
        ggml_set_name(w, ggml_type_name(type));
        uint8_t *p = static_cast<uint8_t *>(w->data);
        const size_t block = ggml_type_size(type);
        for (size_t i = 0; i < ggml_nbytes(w); i += block) {
            for (size_t j = 0; j < block - 2; ++j) {
                p[i + j] = uint8_t((i + j) * 37 + 11);
                if (j % 16 == 15) p[i + j] &= 31;
            }
            p[i + block - 2] = uint8_t(i);
            p[i + block - 1] = 0x3c;
        }
        weights.push_back(w);
        gguf_add_tensor(file, w);
    }
    const size_t header = gguf_get_meta_size(file);
    const size_t alignment = gguf_get_alignment(file);
    std::vector<uint8_t> data(header);
    gguf_get_meta_data(file, data.data());
    for (size_t i = 0; i < weights.size(); ++i) {
        const size_t pos = header + gguf_get_tensor_offset(file, i);
        const size_t len = ggml_nbytes(weights[i]);
        data.resize(pos + ((len + alignment - 1) / alignment) * alignment);
        std::memcpy(data.data() + pos, weights[i]->data, len);
    }
    gguf_free(file);
    ggml_free(ctx);
    return data;
}

static std::vector<uint8_t> read_small_file(const char *path) {
    FILE *input = std::fopen(path, "rb");
    require(input != nullptr, "cannot open fixture");
    require(std::fseek(input, 0, SEEK_END) == 0, "seek");
    const long length = std::ftell(input);
    require(length > 0 && length <= (4 << 20), "fixture must be positive and <= 4 MiB");
    std::rewind(input);
    std::vector<uint8_t> data(static_cast<size_t>(length));
    require(std::fread(data.data(), 1, data.size(), input) == data.size(), "short file");
    std::fclose(input);
    return data;
}

static void check_matrix(ggml_tensor *w, ggml_backend_t cpu,
                         const std::vector<uint8_t>& reference) {
    require(w && w->ne[0] > 0 && w->ne[0] <= 4096 && w->ne[1] > 0 &&
            w->ne[1] <= 32 && w->ne[2] == 1 && w->ne[3] == 1, "expected a tiny matrix");
    const int n = (int) w->ne[0], m = (int) w->ne[1], ncols = 3;
    require(reference.empty() || reference.size() == size_t(n) * m * sizeof(float),
            "wrong reference length");
    const size_t row = ggml_row_size(w->type, n);
    const auto *traits = ggml_get_type_traits(w->type);
    const auto *kernel = ggml_get_type_traits_cpu(w->type);
    require(ggml_is_quantized(w->type) && traits->to_float && !traits->from_float_ref &&
            kernel->vec_dot && kernel->vec_dot_type == GGML_TYPE_F32 &&
            !kernel->from_float && kernel->nrows == 1, "weight registration");
    require(ggml_nbytes(w) == row * m &&
            ggml_validate_row_data(w->type, w->data, ggml_nbytes(w)), "packet validation");
    const auto *bytes = static_cast<const uint8_t *>(w->data);
    std::vector<uint8_t> bad(bytes, bytes + row);
    bad.back() = 0xff;
    require(!ggml_validate_row_data(w->type, bad.data(), row), "bad gain accepted");
    std::memcpy(bad.data(), bytes, row);
    std::memset(bad.data(), 0xff, 16);
    require(!ggml_validate_row_data(w->type, bad.data(), row), "bad code accepted");
    require(!ggml_validate_row_data(w->type, bytes, row - 1), "partial packet accepted");

    ggml_context *ctx = ggml_init({8 * 1024 * 1024, nullptr, false});
    ggml_tensor *rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, ncols);
    float *x = static_cast<float *>(rhs->data);
    for (int c = 0; c < ncols; ++c)
        for (int i = 0; i < n; ++i) x[c*n+i] = float((17*i + 7*c) % 41 - 20) / 16.0f;
    ggml_tensor *product = ggml_mul_mat(ctx, w, rhs);
    ggml_tensor *half_rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, ncols);
    require(!ggml_backend_supports_op(cpu, ggml_mul_mat(ctx, w, half_rhs)),
            "unsupported F16 activation advertised");

    // Also exercise the quantized GET_ROWS path and a 2-expert stack. Expert 1
    // is expert 0 with its rows reversed. Token 2 uses the GGML -1 sentinel.
    ggml_tensor *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    const int32_t rows[] = {m - 1, 0};
    std::memcpy(ids->data, rows, sizeof rows);
    ggml_tensor *gather = ggml_get_rows(ctx, w, ids);
    ggml_tensor *experts = ggml_new_tensor_3d(ctx, w->type, n, m, 2);
    auto *stack = static_cast<uint8_t *>(experts->data);
    std::memcpy(stack, bytes, row * m);
    for (int i = 0; i < m; ++i)
        std::memcpy(stack + (m + i) * row, bytes + (m - 1 - i) * row, row);
    ggml_tensor *routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, ncols);
    const int32_t assignment[] = {0, 1, -1};
    std::memcpy(routes->data, assignment, sizeof assignment);
    ggml_tensor *tokens = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, ncols);
    std::memcpy(tokens->data, x, n * ncols * sizeof(float));
    ggml_tensor *selected = ggml_mul_mat_id(ctx, experts, tokens, routes);

    ggml_cgraph *graph = ggml_new_graph(ctx);
    for (ggml_tensor *op : {product, gather, selected}) {
        require(ggml_backend_supports_op(cpu, op), "CPU rejected an expected operation");
        ggml_build_forward_expand(graph, op);
    }
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "GGML compute");
    const float *z = static_cast<float *>(product->data);
    const float *got = static_cast<float *>(gather->data);
    const float *routed = static_cast<float *>(selected->data);
    std::vector<float> decoded(n);
    for (int j = 0; j < m; ++j) {
        const uint8_t *p = bytes + j * row;
        traits->to_float(p, decoded.data(), n);
        if (!reference.empty())
            require(std::memcmp(decoded.data(), reference.data() + j * n * sizeof(float),
                                n * sizeof(float)) == 0, "FP32 reference mismatch");
        for (int r = 0; r < 2; ++r) {
            if (rows[r] == j)
                require(std::memcmp(decoded.data(), got + r * n, n * sizeof(float)) == 0, "GET_ROWS");
        }
        for (int c = 0; c < ncols; ++c) {
            double ordered = 0;
            for (int i = 0; i < n; ++i) ordered += double(decoded[i]) * double(x[c*n+i]);
            float dot;
            kernel->vec_dot(n, &dot, 0, p, 0, x + c*n, 0, 1);
            require(bits(dot) == bits(float(ordered)), "vec_dot");
            require(bits(z[c*m+j]) == bits(dot), "MUL_MAT");
            int target = c == 1 ? m - 1 - j : j;
            require(bits(routed[c*m+target]) == bits(c == 2 ? 0.0f : dot), "MUL_MAT_ID");
        }
    }
    // One line per FQ tensor in file order. Emit exact FP32 bits for an external oracle.
    std::printf("FQ %d %d %d", (int)w->type, n, m);
    for (int i = 0; i < ncols*m; ++i) std::printf(" %08x", (unsigned)bits(z[i]));
    std::printf("\n");
    ggml_free(ctx);
}

int main(int argc, char **argv) {
    require(argc <= 3, "usage: fq_ggml_check [small.gguf [reference.f32]]");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "CPU init");
    ggml_backend_cpu_set_n_threads(cpu, 1);
    const auto input = argc == 1 ? example_file() : read_small_file(argv[1]);
    const auto reference = argc == 3 ? read_small_file(argv[2]) : std::vector<uint8_t>();
    ggml_context *loaded = nullptr;
    gguf_context *model = gguf_init_from_buffer(input.data(), input.size(), {false, &loaded});
    require(model && loaded, "GGUF reader rejected the fixture");
    int seen = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(model); ++i) {
        const auto type = gguf_get_tensor_type(model, i);
        if (type < GGML_TYPE_FQ16 || type > GGML_TYPE_FQ128) continue;
        ggml_tensor *w = ggml_get_tensor(loaded, gguf_get_tensor_name(model, i));
        require(w && w->type == type && gguf_get_tensor_size(model, i) == ggml_nbytes(w), "GGUF charge");
        check_matrix(w, cpu, reference);
        ++seen;
    }
    require(argc == 1 ? seen == 4 : seen > 0, "missing private test tensors");
    require(reference.empty() || seen == 1, "expected one referenced tensor");
    gguf_free(model);
    ggml_free(loaded);
    ggml_backend_free(cpu);
    return 0;
}
