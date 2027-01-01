// SPDX-License-Identifier: Apache-2.0
// This program only evaluates four fixed token IDs in trusted synthetic fixtures.
#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

static std::vector<float> run(const char * path, bool packed) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!header || gguf_get_n_tensors(header.get()) != 12)
        throw std::runtime_error("unexpected GGUF tensor directory");
    int d16 = 0, d32 = 0, d64 = 0, f16 = 0, f32 = 0;
    for (int i = 0; i != 12; ++i) {
        switch (gguf_get_tensor_type(header.get(), i)) {
            case GGML_TYPE_FQ16:  ++d16; break;
            case GGML_TYPE_FQ32:  ++d32; break;
            case GGML_TYPE_FQ64:  ++d64; break;
            case GGML_TYPE_F16:   ++f16; break;
            case GGML_TYPE_F32:   ++f32; break;
            default: throw std::runtime_error("unexpected GGUF tensor type");
        }
    }
    if (f32 != 3 || (packed ? (d16 != 2 || d32 != 6 || d64 != 1) : f16 != 9))
        throw std::runtime_error("wrong reference or packed input");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.check_tensors = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) throw std::runtime_error("load failed");
    const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (vocab != 288) throw std::runtime_error("use the supplied tiny synthetic model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("context failed");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("batch allocation failed");
    for (int id : {1, 7, 14, 9}) {
        const int i = llama_batch_ext_add_token(batch.get(), 0, id);
        if (i < 0 || !llama_batch_ext_set_output_logits(batch.get(), i, true))
            throw std::runtime_error("invalid batch");
    }
    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        throw std::runtime_error("decode failed");
    std::vector<float> values;
    for (int i = 0; i < 4; ++i) {
        auto * scores = llama_get_logits_ith(ctx.get(), i);
        if (scores == nullptr) throw std::runtime_error("no logits");
        for (int j = 0; j < vocab; ++j) {
            if (!std::isfinite(scores[j])) throw std::runtime_error("non-finite logit");
            values.push_back(scores[j]);
        }
    }
    return values;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: fq-llama-smoke reference.gguf private.gguf\n");
        return 2;
    }
    llama_backend_init();
    int status = 0;
    try {
        auto ref = run(argv[1], false);
        auto out = run(argv[2], true);
        if (ref.size() != out.size()) throw std::runtime_error("logit size mismatch");
        double peak = 0.0, mse = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double e = double(out[i]) - ref[i];
            peak = std::max(peak, std::abs(e));
            mse += e * e;
        }
        std::printf("logits=%zu max_abs=%.9g rmse=%.9g\n", ref.size(), peak,
                    std::sqrt(mse / ref.size()));
        // Smoke bound for this single fixture only. F16 and FP32 products differ.
        if (peak > 0.01) throw std::runtime_error("unexpected logit discrepancy");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        status = 1;
    }
    llama_backend_free();
    return status;
}
