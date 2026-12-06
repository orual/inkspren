#include "bridge.h"

#include "dflash2_mtp.h"
#include "dspark_mtp.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <variant>

namespace {
using namespace inkling;
constexpr int embedding_bytes = 1296;

void check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

void describe(char *error, size_t capacity, const char *message) {
    std::snprintf(error, capacity, "%s", message);
}

template <typename Submit>
int guard(char *error, size_t capacity, Submit submit) noexcept {
    try {
        submit();
        return 0;
    } catch (const std::exception &e) {
        describe(error, capacity, e.what());
    } catch (...) {
        describe(error, capacity, "native draft operation failed");
    }
    return -1;
}
} // namespace

struct InkDraft {
    explicit InkDraft(const InkDraftConfig &config)
        : stream(static_cast<hipStream_t>(config.stream)), embedding(config.embedding) {}

    explicit InkDraft(const InkDraft &owner)
        : stream(owner.stream), embedding(owner.embedding), packed_row(owner.packed_row),
          owns_operands(false) {}

    ~InkDraft() {
        (void)hipStreamSynchronize(stream);
        producer.emplace<std::monostate>();
        if (!owns_operands) return;
        if (packed_row) (void)hipFree(packed_row);
        if (weights.tok_embd.qs) (void)hipFree(weights.tok_embd.qs);
        if (weights.tok_embd.d) (void)hipFree(weights.tok_embd.d);
        if (weights.lm_head.qs) (void)hipFree(weights.lm_head.qs);
        if (weights.lm_head.d) (void)hipFree(weights.lm_head.d);
        if (weights.tok_norm) (void)hipFree(weights.tok_norm);
    }

    void open(const InkDraftConfig &config) {
        check(hipMalloc(&weights.tok_norm, N_EMBD * sizeof(float)));
        operand_bytes += N_EMBD * sizeof(float);
        check(hipMemcpyAsync(weights.tok_norm, config.norm, N_EMBD * sizeof(float),
                             hipMemcpyHostToDevice, stream));
        check(hipMalloc(&packed_row, embedding_bytes));
        operand_bytes += embedding_bytes;
        weights.tok_embd.rows = weights.lm_head.rows = VOCAB_UNPADDED;
        weights.tok_embd.K = weights.lm_head.K = N_EMBD;
        weights.tok_embd.packed = packed_row;
        weights.lm_head.packed = config.head;
        weights.lm_head.packed_ty = config.head_ty;
        if (config.kind == INK_DRAFT_DSPARK) {
            auto &d = producer.emplace<DSparkDrafter>();
            if (!d.init(config.weights_path, config.shortlist_path, weights,
                        config.target_extent, VOCAB_UNPADDED, stream)) {
                throw std::runtime_error("could not initialise DSpark weights, shortlist, or HIP state");
            }
        } else {
            check(hipMemcpyAsync(packed_row,
                                 config.embedding + size_t(DFlash2Drafter::MASK_TOK_ID) * embedding_bytes,
                                 embedding_bytes, hipMemcpyHostToDevice, stream));
            auto &d = producer.emplace<DFlash2Drafter>();
            if (!d.init(config.weights_path, weights, config.target_extent, VOCAB_UNPADDED, stream)) {
                throw std::runtime_error("could not initialise DFlash2 weights or HIP state");
            }
        }
    }

    void reset() {
        ds_or_df([](auto &d) { d.reset(); });
        check(hipGetLastError());
    }

    void commit(const uint16_t *features, const int32_t *ids, int32_t pos, int32_t n) {
        ds_or_df([&](auto &d) {
            if (d.length() != pos) throw std::runtime_error("draft commit does not start at its frontier");
            d.note_tokens(ids, n);
            d.commit(features, n, pos);
            check(hipGetLastError());
            if (d.length() != pos + n) throw std::runtime_error("draft commit did not advance its frontier");
        });
    }

    DSparkDraft propose(int32_t root, int32_t pos, float temp, float top_p, uint64_t rng_seed) {
        if (root < 0 || root >= VOCAB_UNPADDED) throw std::runtime_error("invalid draft root ID");
        return ds_or_df([&](auto &d) {
            if (d.length() != pos) throw std::runtime_error("draft root does not match the committed frontier");
            if (packed_row) {
                check(hipMemcpyAsync(packed_row, embedding + size_t(root) * embedding_bytes,
                                     embedding_bytes, hipMemcpyHostToDevice, stream));
            }
            DSparkDraft draft{};
            if constexpr (std::is_same_v<std::decay_t<decltype(d)>, DFlash2Drafter>) {
                draft = d.draft(root, pos, temp, top_p, rng_seed);
            } else {
                draft = d.draft(root, pos);
            }
            check(hipGetLastError());
            if (!draft.tokens) throw std::runtime_error("draft did not return device proposals");
            return draft;
        });
    }

    size_t bytes() const {
        if (const auto *d = std::get_if<DSparkDrafter>(&producer)) return d->vram_bytes();
        return std::get<DFlash2Drafter>(producer).vram_bytes();
    }

    hipStream_t stream;
    const uint8_t *embedding;
    ModelWeights weights{};
    std::variant<std::monostate, DSparkDrafter, DFlash2Drafter> producer;
    uint8_t *packed_row = nullptr;
    size_t operand_bytes = 0;
    bool owns_operands = true;

    size_t context_bytes() const {
        if (const auto *d = std::get_if<DSparkDrafter>(&producer)) return d->context_bytes();
        return std::get<DFlash2Drafter>(producer).context_bytes();
    }

private:
    template <typename F>
    auto ds_or_df(F f) -> decltype(f(std::declval<DSparkDrafter &>())) {
        if (auto *d = std::get_if<DSparkDrafter>(&producer)) return f(*d);
        return f(std::get<DFlash2Drafter>(producer));
    }
};

extern "C" InkDraft *ink_draft_open(const InkDraftConfig *config, char *error, size_t len) {
    std::unique_ptr<InkDraft> draft;
    const int status = guard(error, len, [&] {
        if ((config->kind != INK_DRAFT_DSPARK && config->kind != INK_DRAFT_DFLASH2) ||
            (config->kind == INK_DRAFT_DSPARK) != (config->shortlist_path != nullptr)) {
            throw std::runtime_error("invalid native draft backend and shortlist combination");
        }
        draft = std::make_unique<InkDraft>(*config);
        draft->open(*config);
    });
    return status == 0 ? draft.release() : nullptr;
}

extern "C" InkDraft *ink_draft_fork_context(const InkDraft *owner, char *error, size_t len) {
    std::unique_ptr<InkDraft> draft;
    const int status = guard(error, len, [&] {
        draft = std::make_unique<InkDraft>(*owner);
        if (const auto *d = std::get_if<DSparkDrafter>(&owner->producer)) {
            draft->producer.emplace<DSparkDrafter>().fork_context(*d);
        } else {
            draft->producer.emplace<DFlash2Drafter>().fork_context(std::get<DFlash2Drafter>(owner->producer));
        }
    });
    return status == 0 ? draft.release() : nullptr;
}

extern "C" size_t ink_draft_context_bytes(const InkDraft *draft) {
    return draft->context_bytes();
}

extern "C" void ink_draft_close(InkDraft *draft) { delete draft; }

extern "C" int ink_draft_reset(InkDraft *draft, char *error, size_t len) {
    return guard(error, len, [&] { draft->reset(); });
}

extern "C" int ink_draft_seek_empty(InkDraft *draft, int32_t pos, char *error, size_t len) {
    int supported = 1;
    const int rc = guard(error, len, [&] {
        if (auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
            d->seek_empty(pos);
            check(hipGetLastError());
            supported = 0;
        } else if (std::holds_alternative<DSparkDrafter>(draft->producer)) {
            supported = 1;
        } else {
            throw std::runtime_error("native draft producer is closed");
        }
    });
    return rc == 0 ? supported : rc;
}

extern "C" int ink_draft_supports_seek_empty(const InkDraft *draft) {
    return std::holds_alternative<DFlash2Drafter>(draft->producer) ? 1 : 0;
}

extern "C" int ink_draft_commit(InkDraft *draft, const uint16_t *features,
                                const int32_t *ids, int32_t pos, int32_t n,
                                char *error, size_t len) {
    return guard(error, len, [&] { draft->commit(features, ids, pos, n); });
}

extern "C" int ink_draft_propose(InkDraft *draft, int32_t root, int32_t pos,
                                 float temp, float top_p, uint64_t rng_seed,
                                 const int32_t **tokens, const float **conf,
                                 const int32_t **cand_idx, const float **cand_probs,
                                 char *error, size_t len) {
    *tokens = nullptr;
    if (conf) *conf = nullptr;
    if (cand_idx) *cand_idx = nullptr;
    if (cand_probs) *cand_probs = nullptr;
    return guard(error, len, [&] {
        const auto result = draft->propose(root, pos, temp, top_p, rng_seed);
        *tokens = result.tokens;
        if (conf) *conf = result.conf;
        if (cand_idx) *cand_idx = result.cand_idx;
        if (cand_probs) *cand_probs = result.cand_probs;
    });
}

extern "C" int ink_draft_read_dists(InkDraft *draft, int32_t steps,
                                    int32_t *idx_out, float *probs_out,
                                    char *error, size_t len) {
    if (steps <= 0 || steps > INK_DRAFT_PROPOSAL) return 0;
    const auto *df = std::get_if<DFlash2Drafter>(&draft->producer);
    if (!df) return 1;
    const size_t n = (size_t)steps * 16;
    return guard(error, len, [&] {
        check(hipMemcpyAsync(idx_out, df->debug_cand_idx(), n * sizeof(int32_t),
                             hipMemcpyDeviceToHost, draft->stream));
        check(hipMemcpyAsync(probs_out, df->debug_cand_probs(), n * sizeof(float),
                             hipMemcpyDeviceToHost, draft->stream));
        check(hipStreamSynchronize(draft->stream));
    });
}

extern "C" void ink_draft_bytes(const InkDraft *draft, size_t bytes[2]) {
    bytes[0] = draft->bytes();
    bytes[1] = draft->operand_bytes;
}

struct InkDraftCheckpoint {
    std::variant<DSparkDrafter::Checkpoint, DFlash2Drafter::Checkpoint> state;
};

// Both producers expose the same frontier contract: a host-RAM image of exactly
// one committed frontier, and 0 bytes when `pos` is not that frontier yet.
extern "C" size_t ink_draft_checkpoint_bytes(const InkDraft *draft, int32_t pos) {
    if (const auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
        const size_t bytes = d->checkpoint_bytes(pos);
        return bytes == 0 ? 0 : bytes - sizeof(DSparkDrafter::Checkpoint) + sizeof(InkDraftCheckpoint);
    }
    if (const auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
        const size_t bytes = d->checkpoint_bytes(pos);
        return bytes == 0 ? 0 : bytes - sizeof(DFlash2Drafter::Checkpoint) + sizeof(InkDraftCheckpoint);
    }
    return 0;
}

extern "C" InkDraftCheckpoint *ink_draft_checkpoint_save(InkDraft *draft, int32_t pos,
                                                        char *error, size_t len) {
    std::unique_ptr<InkDraftCheckpoint> ckpt;
    const int rc = guard(error, len, [&] {
        ckpt = std::make_unique<InkDraftCheckpoint>();
        auto &state = ckpt->state;
        if (auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
            if (d->checkpoint_bytes(pos) == 0) throw std::runtime_error("DSpark checkpoint frontier mismatch");
            if (!d->save_checkpoint(state.emplace<DSparkDrafter::Checkpoint>())) {
                throw std::runtime_error("DSpark checkpoint download failed");
            }
        } else if (auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
            if (d->checkpoint_bytes(pos) == 0) throw std::runtime_error("DFlash2 checkpoint frontier mismatch");
            if (!d->save_checkpoint(state.emplace<DFlash2Drafter::Checkpoint>())) {
                throw std::runtime_error("DFlash2 checkpoint download failed");
            }
        } else {
            throw std::runtime_error("native draft producer is closed");
        }
    });
    if (rc == 0) return ckpt.release();
    // An earlier copy may still be using the image's buffers.
    (void)hipStreamSynchronize(draft->stream);
    return nullptr;
}

extern "C" int ink_draft_checkpoint_restore(InkDraft *draft, const InkDraftCheckpoint *ckpt,
                                           char *error, size_t len) {
    const int rc = guard(error, len, [&] {
        if (auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
            const auto *state = std::get_if<DSparkDrafter::Checkpoint>(&ckpt->state);
            if (state == nullptr) throw std::runtime_error("DSpark draft cannot restore a DFlash2 checkpoint");
            if (!d->restore_checkpoint(*state)) throw std::runtime_error("DSpark checkpoint upload failed");
        } else if (auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
            const auto *state = std::get_if<DFlash2Drafter::Checkpoint>(&ckpt->state);
            if (state == nullptr) throw std::runtime_error("DFlash2 draft cannot restore a DSpark checkpoint");
            if (!d->restore_checkpoint(*state)) throw std::runtime_error("DFlash2 checkpoint upload failed");
        } else {
            throw std::runtime_error("native draft producer is closed");
        }
        check(hipGetLastError());
    });
    if (rc != 0) (void)hipStreamSynchronize(draft->stream);
    return rc;
}

extern "C" void ink_draft_checkpoint_close(InkDraftCheckpoint *ckpt) { delete ckpt; }
