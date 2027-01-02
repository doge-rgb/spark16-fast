#ifndef S16_FAST_H_
#define S16_FAST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * spark16-fast Layout-Locked Stable C ABI (Version 1)
 *
 * Loaded via dlopen(..., RTLD_NOW | RTLD_NODELETE) or direct link by `front/`
 * (`s16-serve`, zero-dependency C++20 HTTP/SSE + XTML + BPE server):
 *   - Rank 0 runs HTTP/SSE (0.0.0.0:8199 via cluster launcher) + lockstep engine driver.
 *   - Ranks 1..15 run `--worker` lockstep mode with ZERO open HTTP ports.
 * ============================================================================ */

#define S16_ABI_VERSION 1u

/* Engine Capability Bitmask (s16_engine_info_t::capabilities) */
#define S16_CAP_K2K8_RDMA          (1ULL << 0) /* 16-node K2xK8 4-HCA ConnectX-7 RoCEv2 */
#define S16_CAP_SIM_FABRIC         (1ULL << 1) /* Host/SHM SimulatedK2K8Fabric active */
#define S16_CAP_OWNER_CACHE_8      (1ULL << 2) /* 8-way intra-switch MLA OwnerCache (5200B/tok) */
#define S16_CAP_DELTA_LOG_KDA      (1ULL << 3) /* Delta-Log Replay KDA tree commit (C<=256) */
#define S16_CAP_DSPARK_TREE        (1ULL << 4) /* BF16 DSpark Markov + confidence_head W<=32 tree */
#define S16_CAP_RADIX_KDA_SNAP     (1ULL << 5) /* Co-snapshotted MLA/DSA + KDA Radix prefix cache */
#define S16_CAP_MOONVIT3D          (1ULL << 6) /* Multimodal MoonViT3d + PatchMergerMLPV2 */
#define S16_CAP_JSON_GRAMMAR       (1ULL << 7) /* </think>-deferred constrained JSON schema mask */
#define S16_CAP_VRM_THERMAL_PACE   (1ULL << 8) /* Closed-loop acpitz <= 81.5 C prefill guard */
#define S16_CAP_GPU_DIRECT         (1ULL << 10) /* OpenRM queue on the active runner */
#define S16_CAP_GPU_CUDA           (1ULL << 11) /* CUDA reference runner */
#define S16_CAP_CPU_PARITY_PROBE   (1ULL << 9) /* Layer/state inspection probe for oracle tests */

/* s16_init_cfg_t::init_flags */
#define S16_INIT_FLAG_WORKER       (1u << 0) /* Worker rank (1..W-1), polls RDMA ctrl ring */
#define S16_INIT_FLAG_SIM_FABRIC   (1u << 1) /* Use in-process/SHM SimulatedK2K8Fabric */
#define S16_INIT_FLAG_CPU_BACKEND  (1u << 2) /* Execute layers via CPU reference backend */
#define S16_INIT_FLAG_DSPARK       (1u << 3) /* Enable companion DSpark speculative drafter */
#define S16_INIT_FLAG_VISION       (1u << 4) /* Enable MoonViT3d multimodal encoder */
#define S16_INIT_FLAG_DENSE_MXFP8  (1u << 5) /* Opt-in lossy --dense-mxfp8 (default OFF = BF16!) */
#define S16_INIT_FLAG_VRM_PACE     (1u << 6) /* Enforce acpitz <= 81.5 C closed-loop pacing */
#define S16_INIT_FLAG_MINI_GOLDEN  (1u << 7) /* Use synthetic mini_golden() config */
#define S16_INIT_FLAG_MICRO_16RANK (1u << 8) /* Use synthetic micro_16rank() config */
#define S16_INIT_FLAG_REPLICATE_MLA (1u << 9) /* Keep all MLA pages local for bounded KV pools */

/* Honor an explicit EP16 request even when the checkpoint has TP2 half-experts. */
#define S16_INIT_FLAG_REQUIRE_EP16 (1u << 10)

/* s16_submit_opts_t::req_flags */
#define S16_REQ_FLAG_IGNORE_EOS      (1u << 0)
#define S16_REQ_FLAG_THINKING_ON     (1u << 1)
#define S16_REQ_FLAG_GRAMMAR_ACTIVE  (1u << 2)
#define S16_REQ_FLAG_RETURN_LOGPROBS (1u << 3)
#define S16_REQ_FLAG_NO_PREFIX_CACHE (1u << 4)
#define S16_REQ_FLAG_SPEC_TREE       (1u << 5)
#define S16_REQ_FLAG_SEED_SET        (1u << 6) /* Treat seed=0 as explicit */
#define S16_REQ_FLAG_PENALIZE_RECENT_TAIL (1u << 7) /* Seed penalties from the last 512 prompt tokens */

/* s16_step_token_t::token_flags */
#define S16_TOK_FLAG_IS_SPECIAL      (1u << 0) /* Genuine special/XTML control token provenance */
#define S16_TOK_FLAG_IN_THINK        (1u << 1) /* Emitted inside <|open|>think...<|close|>think */
#define S16_TOK_FLAG_FINISHED_EOS    (1u << 2)
#define S16_TOK_FLAG_FINISHED_LENGTH (1u << 3)
#define S16_TOK_FLAG_FINISHED_STOP   (1u << 4)
#define S16_TOK_FLAG_SPEC_ACCEPTED   (1u << 5)
#define S16_TOK_FLAG_PREFILL_DONE    (1u << 6)

typedef enum s16_status_t {
    S16_OK                   = 0,
    S16_ERR_ABI_MISMATCH     = 1,
    S16_ERR_INVALID_ARG      = 2,
    S16_ERR_IO               = 3,
    S16_ERR_PACK_CORRUPT     = 4,
    S16_ERR_STARTUP_DISAGREE = 5,
    S16_ERR_OOM_UMA_FLOOR    = 6,
    S16_ERR_RDMA_FAULT       = 7,
    S16_ERR_THERMAL_TRIP     = 8,
    S16_ERR_SLOT_FULL        = 9,
    S16_ERR_NOT_FOUND        = 10,
    S16_ERR_INTERNAL         = 11,
    S16_ERR_KV_FULL          = 12
} s16_status_t;

typedef struct s16_engine_s s16_engine_t;

/* 1. s16_init_cfg_t: Exact 128 bytes, align 8 */
typedef struct s16_init_cfg_t {
    uint32_t    abi_version;          /*   0..4   : S16_ABI_VERSION (1) */
    uint32_t    struct_size;          /*   4..8   : sizeof(s16_init_cfg_t) == 128 */
    uint32_t    rank;                 /*   8..12  : 0..world_size-1 */
    uint32_t    world_size;           /*  12..16  : 1..16 */
    uint32_t    ep_size;              /*  16..20  : 8 or 16 */
    uint32_t    moe_tp_size;          /*  20..24  : 2 or 1 */
    uint32_t    max_slots;            /*  24..28  : 1..256 (default 64, scales to 256) */
    uint32_t    max_model_len;        /*  28..32  : 1048576 */
    uint32_t    kv_pool_tokens;       /*  32..36  : 1049600 */
    uint32_t    max_tree_nodes;       /*  36..40  : 1..32 (default 24) */
    uint32_t    prefill_chunk_tokens; /*  40..44  : default 2048..4096 */
    uint32_t    init_flags;           /*  44..48  : S16_INIT_FLAG_* */
    const char* pack_path;            /*  48..56  : rank{r}.s16p path */
    const char* dspark_pack_path;     /*  56..64  : optional DSpark pack path */
    const char* vision_pack_path;     /*  64..72  : optional MoonViT3d pack path */
    const char* cluster_conf_path;    /*  72..80  : cluster.conf path */
    const char* tokenizer_path;       /*  80..88  : tiktoken.model path */
    void*       external_fabric_hub;  /*  88..96  : optional in-process SimulatedK2K8Hub* */
    uint64_t    uma_free_floor_bytes; /*  96..104 : 10 GiB minimum GB10 MemAvailable reserve */
    float       vrm_pace_hold_c;      /* 104..108 : 81.5f */
    uint32_t    gpc_clock_cap_mhz;    /* 108..112 : 2200 */
    uint64_t    reserved[2];          /* 112..128 : must be 0 */
} s16_init_cfg_t;

/* 2. s16_engine_info_t: Exact 128 bytes, align 8 */
typedef struct s16_engine_info_t {
    uint32_t abi_version;        /*   0..4   */
    uint32_t world_size;         /*   4..8   */
    uint32_t rank;               /*   8..12  */
    uint32_t ep_size;            /*  12..16  */
    uint32_t moe_tp_size;        /*  16..20  */
    uint32_t num_layers;         /*  20..24  */
    uint32_t hidden_size;        /*  24..28  */
    uint32_t vocab_size;         /*  28..32  */
    uint32_t max_model_len;      /*  32..36  */
    uint32_t kv_pool_tokens;     /*  36..40  */
    uint32_t max_slots;          /*  40..44  */
    uint32_t max_tree_nodes;     /*  44..48  */
    uint64_t capabilities;       /*  48..56  : S16_CAP_* */
    uint64_t startup_digest;     /*  56..64  */
    uint64_t pack_digest;        /*  64..72  */
    uint64_t cache_namespace_id; /*  72..80  */
    char     model_id[48];       /*  80..128 */
} s16_engine_info_t;

/* 3. s16_submit_opts_t: Exact 80 bytes, align 8 */
typedef struct s16_submit_opts_t {
    uint64_t request_id;          /*  0..8  */
    uint64_t cache_salt_hash;     /*  8..16 */
    uint64_t seed;                /* 16..24 */
    uint32_t max_new_tokens;      /* 24..28 */
    float    temperature;         /* 28..32 */
    float    top_p;               /* 32..36 */
    int32_t  top_k;               /* 36..40 */
    float    presence_penalty;    /* 40..44 */
    float    frequency_penalty;   /* 44..48 */
    uint32_t req_flags;           /* 48..52 : S16_REQ_FLAG_* */
    uint8_t  verify_mode;         /* 52..53 : SpecVerifyMode */
    uint8_t  thinking_effort;     /* 53..54 : 0=none, 1=low, 2=medium, 3=high, 4=max */
    uint8_t  top_logprobs;        /* 54..55 : 0..20 */
    uint8_t  num_stop_tokens;     /* 55..56 : 0..4 */
    int32_t  stop_token_ids[4];   /* 56..72 */
    uint32_t max_spec_tree_nodes; /* 72..76 : per-request tree cap (0 = engine default) */
    uint32_t reserved_zero;       /* 76..80 */
} s16_submit_opts_t;

/* 4. s16_step_token_t: Exact 40 bytes, align 8 */
typedef struct s16_step_token_t {
    uint64_t request_id;           /*  0..8  */
    int32_t  slot;                 /*  8..12 */
    int32_t  seq_pos;              /* 12..16 */
    int32_t  token_id;             /* 16..20 */
    uint32_t token_flags;          /* 20..24 : S16_TOK_FLAG_* */
    float    logprob;              /* 24..28 */
    uint16_t draft_tree_size;      /* 28..30 */
    uint16_t accepted_in_step;     /* 30..32 */
    uint32_t prompt_tokens;        /* 32..36 */
    uint32_t cached_prefix_tokens; /* 36..40 */
} s16_step_token_t;

/* 5. s16_metrics_t: Exact 128 bytes, align 8 */
typedef struct s16_metrics_t {
    uint64_t steps_total;              /*   0..8   */
    uint64_t prefill_tokens_total;     /*   8..16  */
    uint64_t emitted_tokens_total;     /*  16..24  */
    uint64_t draft_tokens_total;       /*  24..32  */
    uint64_t accepted_tokens_total;    /*  32..40  */
    uint64_t prefix_cache_hit_tokens;  /*  40..48  */
    uint64_t prefix_cache_miss_tokens; /*  48..56  */
    uint64_t kda_snapshots_stored;     /*  56..64  */
    uint64_t rdma_bytes_tx_total;      /*  64..72  */
    uint64_t rdma_bytes_rx_total;      /*  72..80  */
    uint64_t uma_allocated_bytes;      /*  80..88  */
    uint64_t uma_available_bytes;      /*  88..96  */
    uint32_t active_slots;             /*  96..100 */
    uint32_t kv_used_pages;            /* 100..104 */
    uint32_t kv_free_pages;            /* 104..108 */
    uint32_t rdma_fault_code;          /* 108..112 */
    float    last_step_ms;             /* 112..116 */
    float    mean_accept_len;          /* 116..120 */
    float    max_vrm_acpitz_c;         /* 120..124 */
    float    max_gpu_temp_c;           /* 124..128 */
} s16_metrics_t;

/* 6. s16_image_ref_t: Exact 64 bytes, align 8 */
typedef struct s16_image_ref_t {
    const uint8_t* pixels_or_bytes;      /*  0..8  */
    uint64_t       byte_len;             /*  8..16 */
    uint64_t       content_sha256_lo;    /* 16..24 */
    uint64_t       content_sha256_hi;    /* 24..32 */
    uint32_t       width;                /* 32..36 */
    uint32_t       height;               /* 36..40 */
    uint32_t       temporal_frames;      /* 40..44 : 1..4 for MoonViT3d */
    uint32_t       media_token_offset;   /* 44..48 : start index of <|media_pad|> span */
    uint32_t       num_media_pad_tokens; /* 48..52 : (H/14/2) * (W/14/2) */
    uint32_t       pixel_format;         /* 52..56 : 0=RGB8_HWC, 1=F32_CHW_NORM, 2=ENCODED */
    uint64_t       reserved_zero;        /* 56..64 */
} s16_image_ref_t;

/* 7. s16_parity_probe_t: Exact 64 bytes, align 8 */
typedef enum s16_probe_kind_t {
    S16_PROBE_FINAL_LOGITS     = 0,
    S16_PROBE_LAYER_ATTN_OUT   = 1,
    S16_PROBE_LAYER_FFN_OUT    = 2,
    S16_PROBE_ATTNRES_MIXTURE  = 3,
    S16_PROBE_KDA_SSM_STATE    = 4,
    S16_PROBE_DSA_TOPK_INDICES = 5
} s16_probe_kind_t;

typedef struct s16_parity_probe_t {
    int32_t  slot;           /*  0..4  */
    int32_t  layer_idx;      /*  4..8  : 0..92, or -1 for final logits */
    int32_t  token_pos;      /*  8..12 */
    uint32_t probe_kind;     /* 12..16 : s16_probe_kind_t */
    float*   out_f32_buf;    /* 16..24 */
    uint64_t out_buf_elems;  /* 24..32 */
    uint64_t written_elems;  /* 32..40 */
    double   l2_norm;        /* 40..48 */
    float    max_abs_val;    /* 48..52 */
    uint32_t attn_res_nvb;   /* 52..56 */
    uint64_t state_fnv1a64;  /* 56..64 */
} s16_parity_probe_t;

#ifdef __cplusplus
static_assert(sizeof(s16_init_cfg_t)     == 128 && alignof(s16_init_cfg_t)     == 8, "s16_init_cfg_t ABI lock");
static_assert(sizeof(s16_engine_info_t)  == 128 && alignof(s16_engine_info_t)  == 8, "s16_engine_info_t ABI lock");
static_assert(sizeof(s16_submit_opts_t)  == 80  && alignof(s16_submit_opts_t)  == 8, "s16_submit_opts_t ABI lock");
static_assert(sizeof(s16_step_token_t)   == 40  && alignof(s16_step_token_t)   == 8, "s16_step_token_t ABI lock");
static_assert(sizeof(s16_metrics_t)      == 128 && alignof(s16_metrics_t)      == 8, "s16_metrics_t ABI lock");
static_assert(sizeof(s16_image_ref_t)    == 64  && alignof(s16_image_ref_t)    == 8, "s16_image_ref_t ABI lock");
static_assert(sizeof(s16_parity_probe_t) == 64  && alignof(s16_parity_probe_t) == 8, "s16_parity_probe_t ABI lock");
#else
_Static_assert(sizeof(s16_init_cfg_t)     == 128, "s16_init_cfg_t ABI lock");
_Static_assert(sizeof(s16_engine_info_t)  == 128, "s16_engine_info_t ABI lock");
_Static_assert(sizeof(s16_submit_opts_t)  == 80,  "s16_submit_opts_t ABI lock");
_Static_assert(sizeof(s16_step_token_t)   == 40,  "s16_step_token_t ABI lock");
_Static_assert(sizeof(s16_metrics_t)      == 128, "s16_metrics_t ABI lock");
_Static_assert(sizeof(s16_image_ref_t)    == 64,  "s16_image_ref_t ABI lock");
_Static_assert(sizeof(s16_parity_probe_t) == 64,  "s16_parity_probe_t ABI lock");
#endif

/* ============================================================================
 * Core & dlsym-Loadable Extern "C" Entrypoints
 * ============================================================================ */

uint32_t     s16_abi_version(void);
const char*  s16_status_str(s16_status_t status);

s16_status_t s16_engine_create(const s16_init_cfg_t* cfg, s16_engine_t** out_engine);
void         s16_engine_destroy(s16_engine_t* engine);
s16_status_t s16_engine_info(const s16_engine_t* engine, s16_engine_info_t* out_info);

s16_status_t s16_engine_submit(
    s16_engine_t* engine,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_submit_opts_t* opts);

s16_status_t s16_engine_submit_multimodal(
    s16_engine_t* engine,
    const int32_t* token_ids,
    uint32_t num_tokens,
    const s16_image_ref_t* images,
    uint32_t num_images,
    const s16_submit_opts_t* opts);

s16_status_t s16_engine_step(
    s16_engine_t* engine,
    s16_step_token_t* out_tokens,
    uint32_t max_out_tokens,
    uint32_t* out_num_tokens);

s16_status_t s16_engine_idle_tick(s16_engine_t* engine, uint32_t budget_us);
s16_status_t s16_engine_cancel(s16_engine_t* engine, uint64_t request_id);
s16_status_t s16_engine_metrics(const s16_engine_t* engine, s16_metrics_t* out_metrics);

/* Optional extension entrypoints probed via dlsym (gated by S16_CAP_*) */
/* Returns the latched engine fault, plus the last complete cluster sensor
 * sample time in steady-clock milliseconds (zero if unavailable). */
s16_status_t s16_engine_health(const s16_engine_t* engine, uint64_t* out_sensor_monotonic_ms);
s16_status_t s16_engine_set_pace_deadline_us(s16_engine_t* engine, uint64_t earliest_deadline_us);
s16_status_t s16_engine_set_request_grammar(
    s16_engine_t* engine,
    uint64_t request_id,
    const char* json_schema_utf8,
    uint32_t schema_len);
s16_status_t s16_engine_parity_probe(s16_engine_t* engine, s16_parity_probe_t* inout_probe);

/* Function-pointer typedefs & dlsym dispatch table for zero-link-coupling dlopen() */
typedef uint32_t     (*s16_abi_version_fn)(void);
typedef const char*  (*s16_status_str_fn)(s16_status_t);
typedef s16_status_t (*s16_engine_create_fn)(const s16_init_cfg_t*, s16_engine_t**);
typedef void         (*s16_engine_destroy_fn)(s16_engine_t*);
typedef s16_status_t (*s16_engine_info_fn)(const s16_engine_t*, s16_engine_info_t*);
typedef s16_status_t (*s16_engine_submit_fn)(s16_engine_t*, const int32_t*, uint32_t, const s16_submit_opts_t*);
typedef s16_status_t (*s16_engine_submit_multimodal_fn)(
    s16_engine_t*, const int32_t*, uint32_t, const s16_image_ref_t*, uint32_t, const s16_submit_opts_t*);
typedef s16_status_t (*s16_engine_step_fn)(s16_engine_t*, s16_step_token_t*, uint32_t, uint32_t*);
typedef s16_status_t (*s16_engine_idle_tick_fn)(s16_engine_t*, uint32_t);
typedef s16_status_t (*s16_engine_cancel_fn)(s16_engine_t*, uint64_t);
typedef s16_status_t (*s16_engine_metrics_fn)(const s16_engine_t*, s16_metrics_t*);
typedef s16_status_t (*s16_engine_health_fn)(const s16_engine_t*, uint64_t*);
typedef s16_status_t (*s16_engine_set_pace_deadline_us_fn)(s16_engine_t*, uint64_t);
typedef s16_status_t (*s16_engine_set_request_grammar_fn)(s16_engine_t*, uint64_t, const char*, uint32_t);
typedef s16_status_t (*s16_engine_parity_probe_fn)(s16_engine_t*, s16_parity_probe_t*);

typedef void* (*s16_symbol_lookup_fn)(void* handle, const char* symbol_name);

typedef struct s16_api_table_t {
    s16_abi_version_fn                 abi_version;
    s16_status_str_fn                  status_str;
    s16_engine_create_fn               engine_create;
    s16_engine_destroy_fn              engine_destroy;
    s16_engine_info_fn                 engine_info;
    s16_engine_submit_fn               engine_submit;
    s16_engine_submit_multimodal_fn    engine_submit_multimodal;
    s16_engine_step_fn                 engine_step;
    s16_engine_idle_tick_fn            engine_idle_tick;
    s16_engine_cancel_fn               engine_cancel;
    s16_engine_metrics_fn              engine_metrics;
    /* Optional extension pointers (may be NULL if capability bit is unset) */
    s16_engine_set_pace_deadline_us_fn set_pace_deadline_us;
    s16_engine_set_request_grammar_fn  set_request_grammar;
    s16_engine_parity_probe_fn         parity_probe;
    s16_engine_health_fn               engine_health;
} s16_api_table_t;

#if defined(__cplusplus)
#define S16_FAST_MAYBE_UNUSED [[maybe_unused]]
#elif defined(__GNUC__) || defined(__clang__)
#define S16_FAST_MAYBE_UNUSED __attribute__((unused))
#else
#define S16_FAST_MAYBE_UNUSED
#endif

S16_FAST_MAYBE_UNUSED static inline s16_status_t s16_bind_api_table(
    void* dl_handle,
    s16_symbol_lookup_fn lookup,
    s16_api_table_t* out_api)
{
    if (!lookup || !out_api) return S16_ERR_INVALID_ARG;
    out_api->abi_version   = (s16_abi_version_fn)lookup(dl_handle, "s16_abi_version");
    out_api->status_str    = (s16_status_str_fn)lookup(dl_handle, "s16_status_str");
    out_api->engine_create = (s16_engine_create_fn)lookup(dl_handle, "s16_engine_create");
    out_api->engine_destroy= (s16_engine_destroy_fn)lookup(dl_handle, "s16_engine_destroy");
    out_api->engine_info   = (s16_engine_info_fn)lookup(dl_handle, "s16_engine_info");
    out_api->engine_submit = (s16_engine_submit_fn)lookup(dl_handle, "s16_engine_submit");
    out_api->engine_submit_multimodal =
        (s16_engine_submit_multimodal_fn)lookup(dl_handle, "s16_engine_submit_multimodal");
    out_api->engine_step   = (s16_engine_step_fn)lookup(dl_handle, "s16_engine_step");
    out_api->engine_idle_tick = (s16_engine_idle_tick_fn)lookup(dl_handle, "s16_engine_idle_tick");
    out_api->engine_cancel = (s16_engine_cancel_fn)lookup(dl_handle, "s16_engine_cancel");
    out_api->engine_metrics= (s16_engine_metrics_fn)lookup(dl_handle, "s16_engine_metrics");

    if (!out_api->abi_version || !out_api->status_str || !out_api->engine_create ||
        !out_api->engine_destroy || !out_api->engine_info || !out_api->engine_submit ||
        !out_api->engine_step || !out_api->engine_cancel || !out_api->engine_metrics) {
        return S16_ERR_NOT_FOUND;
    }
    if (out_api->abi_version() != S16_ABI_VERSION) {
        return S16_ERR_ABI_MISMATCH;
    }

    /* Optional dlsym extensions */
    out_api->set_pace_deadline_us =
        (s16_engine_set_pace_deadline_us_fn)lookup(dl_handle, "s16_engine_set_pace_deadline_us");
    out_api->set_request_grammar =
        (s16_engine_set_request_grammar_fn)lookup(dl_handle, "s16_engine_set_request_grammar");
    out_api->parity_probe =
        (s16_engine_parity_probe_fn)lookup(dl_handle, "s16_engine_parity_probe");
    out_api->engine_health =
        (s16_engine_health_fn)lookup(dl_handle, "s16_engine_health");
    return S16_OK;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* S16_FAST_H_ */
