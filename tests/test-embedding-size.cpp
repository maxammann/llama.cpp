#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// A small BERT fixture with independently controlled embedding and classifier widths.
static llama_model_ptr make_model(const std::string & path, enum llama_pooling_type pooling,
        uint32_t n_classes = 1, uint32_t n_embd_out = 0, bool head = true, uint32_t n_labels = 0) {
    gguf_context_ptr meta(gguf_init_empty());
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, false}));
    gguf_set_val_str(meta.get(), "general.architecture", "bert");
    gguf_set_val_u32(meta.get(), "bert.context_length", 32);
    gguf_set_val_u32(meta.get(), "bert.embedding_length", 8);
    gguf_set_val_u32(meta.get(), "bert.feed_forward_length", 16);
    gguf_set_val_u32(meta.get(), "bert.block_count", 1);
    gguf_set_val_u32(meta.get(), "bert.attention.head_count", 2);
    gguf_set_val_f32(meta.get(), "bert.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_bool(meta.get(), "bert.attention.causal", false);
    gguf_set_val_u32(meta.get(), "bert.pooling_type", pooling);
    if (n_embd_out) {
        gguf_set_val_u32(meta.get(), "bert.embedding_length_out", n_embd_out);
    }
    if (n_labels) {
        std::vector<const char *> labels(n_labels, "label");
        gguf_set_arr_str(meta.get(), "bert.classifier.output_labels", labels.data(), labels.size());
    }
    const char * tokens[] = {"[UNK]", "[CLS]", "[SEP]", "[PAD]", "a", "b", "c", "d"};
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "bert");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tokens, 8);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.token_type_count", 2);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.cls_token_id", 1);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.seperator_token_id", 2);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.padding_token_id", 3);

    auto tensor = [&](const std::string & name, int64_t n0, int64_t n1 = 1, bool norm = false) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = norm ? 1.0f : 0.01f * std::sin((float) i + 1);
        }
        gguf_add_tensor(meta.get(), t);
    };
    tensor("token_embd.weight", 8, 8);
    tensor("position_embd.weight", 8, 32);
    tensor("token_types.weight", 8, 2);
    tensor("token_embd_norm.weight", 8, 1, true);
    tensor("token_embd_norm.bias", 8);
    for (const char * name : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        tensor(std::string("blk.0.") + name + ".weight", 8, 8);
    }
    for (const char * name : {"attn_output_norm", "layer_output_norm"}) {
        tensor(std::string("blk.0.") + name + ".weight", 8, 1, true);
        tensor(std::string("blk.0.") + name + ".bias", 8);
    }
    tensor("blk.0.ffn_up.weight", 8, 16);
    tensor("blk.0.ffn_down.weight", 16, 8);
    if (head) {
        tensor("cls.output.weight", 8, n_classes);
    }
    if (n_embd_out && n_embd_out != 8) {
        tensor("dense_2.weight", 8, n_embd_out);
    }
    GGML_ASSERT(gguf_write_to_file(meta.get(), path.c_str(), false));
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_load_from_file(path.c_str(), params));
}

static void check_output(llama_model * model, enum llama_pooling_type pooling, size_t expected, bool encode) {
    auto params = llama_context_default_params();
    params.n_ctx = 32;
    params.n_batch = 8;
    params.n_ubatch = 8;
    params.n_seq_max = 2;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    params.embeddings = true;
    params.pooling_type = pooling;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    GGML_ASSERT(ctx);

    size_t n_embd = 123;
    GGML_ASSERT(llama_get_embeddings_seq_with_size(ctx.get(), 0, &n_embd) == nullptr);
    GGML_ASSERT(n_embd == 0);
    llama_batch_ext * batch = llama_batch_ext_init(ctx.get());
    GGML_ASSERT(batch);
    for (int i = 0; i < 4; i++) {
        const llama_pos pos = i % 2;
        GGML_ASSERT(llama_batch_ext_add_token(batch, i / 2, 4 + i) == i);
        GGML_ASSERT(llama_batch_ext_set_pos(batch, i, &pos));
        GGML_ASSERT(llama_batch_ext_set_output_embd(batch, i, true));
    }
    GGML_ASSERT(llama_process(ctx.get(), encode ? LLAMA_PROCESS_TYPE_ENCODE : LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
    for (llama_seq_id seq : {0, 1}) {
        const float * embd = llama_get_embeddings_seq_with_size(ctx.get(), seq, &n_embd);
        GGML_ASSERT(n_embd == expected);
        if (pooling == LLAMA_POOLING_TYPE_NONE) {
            GGML_ASSERT(embd == nullptr);
        } else {
            GGML_ASSERT(embd != nullptr);
            GGML_ASSERT(embd == llama_get_embeddings_seq(ctx.get(), seq));
            GGML_ASSERT(embd == llama_get_embeddings_seq_with_size(ctx.get(), seq, nullptr));
            for (size_t i = 0; i < n_embd; i++) {
                GGML_ASSERT(std::isfinite(embd[i]));
            }
        }
    }
    n_embd = 123;
    GGML_ASSERT(llama_get_embeddings_seq_with_size(ctx.get(), 99, &n_embd) == nullptr);
    GGML_ASSERT(n_embd == 0);
    llama_batch_ext_free(batch);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const std::string path = (std::filesystem::temp_directory_path() /
        ("test-embedding-size-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    for (uint32_t n_classes : {1u, 2u}) {
        auto model = make_model(path, LLAMA_POOLING_TYPE_RANK, n_classes, 0, true, n_classes == 1 ? 0 : n_classes);
        GGML_ASSERT(model);
        for (bool encode : {false, true}) {
            check_output(model.get(), LLAMA_POOLING_TYPE_RANK, n_classes, encode);
            for (auto pooling : {LLAMA_POOLING_TYPE_MEAN, LLAMA_POOLING_TYPE_CLS, LLAMA_POOLING_TYPE_LAST}) {
                check_output(model.get(), pooling, 8, encode);
            }
            check_output(model.get(), LLAMA_POOLING_TYPE_NONE, 0, encode);
        }
        if (argc == 2 && n_classes == 1) {
            std::filesystem::copy_file(path, argv[1], std::filesystem::copy_options::overwrite_existing);
        }
    }
    GGML_ASSERT(!make_model(path, LLAMA_POOLING_TYPE_RANK, 1, 8192));
    GGML_ASSERT(!make_model(path, LLAMA_POOLING_TYPE_RANK, 1, 0, false));
    GGML_ASSERT(!make_model(path, LLAMA_POOLING_TYPE_RANK, 1, 0, true, 2));

    // Context overrides must reject incompatible metadata, too.
    for (bool head : {false, true}) {
        auto model = make_model(path, LLAMA_POOLING_TYPE_MEAN, 1, head ? 8192 : 0, head);
        GGML_ASSERT(model);
        auto params = llama_context_default_params();
        params.n_ctx = 32;
        params.embeddings = true;
        params.pooling_type = LLAMA_POOLING_TYPE_RANK;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        GGML_ASSERT(!ctx);
    }
    std::filesystem::remove(path);
    printf("embedding size tests passed\n");
    return 0;
}
