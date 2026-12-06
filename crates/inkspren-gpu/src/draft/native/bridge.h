#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct InkDraft InkDraft;
typedef struct InkDraftCheckpoint InkDraftCheckpoint;

enum { INK_DRAFT_DSPARK = 1, INK_DRAFT_DFLASH2 = 2, INK_DRAFT_PROPOSAL = 7 };

typedef struct {
    uint32_t kind;
    int32_t target_extent; /* Only shrinks DSpark history for a shorter target. */
    const char *weights_path;
    const char *shortlist_path; /* DSpark only. */
    void *stream;
    const uint8_t *embedding; /* Host mapped Q4_K rows, 1296 bytes per row. */
    const uint8_t *head;      /* Resident device Q5_K or Q6_K rows. */
    uint32_t head_ty;         /* GGUF type id for head (13=Q5_K, 14=Q6_K). */
    const float *norm;        /* Host F32 token RMSNorm, 2304 values. */
} InkDraftConfig;

/* All device operations use config.stream. No exception crosses this boundary.
 * The stream and target operands must outlive the handle. Errors write a diagnostic
 * into the caller's bounded buffer. No output lease is published on failure. */
InkDraft *ink_draft_open(const InkDraftConfig *, char *error, size_t error_len);
InkDraft *ink_draft_fork_context(const InkDraft *, char *error, size_t error_len);
size_t ink_draft_context_bytes(const InkDraft *);
void ink_draft_close(InkDraft *);
int ink_draft_reset(InkDraft *, char *error, size_t error_len);
/* Seek DFlash2's tagged SWA ring to `pos` with empty history (0 = ok, 1 = unsupported, -1 = error). */
int ink_draft_seek_empty(InkDraft *, int32_t pos, char *error, size_t error_len);
int ink_draft_supports_seek_empty(const InkDraft *);
int ink_draft_commit(InkDraft *, const uint16_t *features, const int32_t *ids,
                     int32_t pos, int32_t n, char *error, size_t error_len);
/* Borrowed device [7] tokens + optional [7] conf + optional [7*16] cand_idx/cand_probs;
 * consume on stream before another draft, reset, or close. */
int ink_draft_propose(InkDraft *, int32_t root, int32_t pos, float temp, float top_p,
                      uint64_t rng_seed, const int32_t **tokens, const float **conf,
                      const int32_t **cand_idx, const float **cand_probs,
                      char *error, size_t error_len);
/* Copy `steps * 16` (1..=7) DFlash2 candidate IDs and sampling probs to host (0 = ok, 1 = unsupported). */
int ink_draft_read_dists(InkDraft *, int32_t steps, int32_t *idx_out, float *probs_out,
                         char *error, size_t error_len);
void ink_draft_bytes(const InkDraft *, size_t bytes[2]);
/* RAM-only drafter image, compatible only with its creating producer. */
size_t ink_draft_checkpoint_bytes(const InkDraft *, int32_t pos);
InkDraftCheckpoint *ink_draft_checkpoint_save(InkDraft *, int32_t pos, char *error, size_t len);
int ink_draft_checkpoint_restore(InkDraft *, const InkDraftCheckpoint *, char *error, size_t len);
void ink_draft_checkpoint_close(InkDraftCheckpoint *);

#ifdef __cplusplus
}
#endif
