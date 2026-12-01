#pragma once

#include "config.h"
#include "model_loader.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// Device-side Phi-tiny-MoE implementation. One GpuModel owns a full copy of the
// weights on one GPU, a KV cache with a fixed number of request slots and the
// workspaces needed to run one mixed prefill/decode iteration.
//
// Weights are kept in BF16. Every float32 weight of this checkpoint is exactly
// representable in BF16 (the low 16 bits are zero), so this is lossless.
// GEMMs run on tensor cores with FP32 accumulation; activations are split into
// two BF16 terms (x = hi + lo) and each 64-wide K stage is accumulated in a
// fresh register tile that is folded into FP32 with round-to-nearest adds.
// Large weights are stored in 64x64 tiles so that a GEMM pipeline stage streams
// one contiguous 8 KB block. For the memory-bound (few-token) GEMMs every
// matrix also has a lossless compressed copy (12 bits per weight: 4-bit
// exponent code relative to a per-row base + sign/mantissa byte, rare escapes
// in an exception table) that is decoded to the exact BF16 values in registers.
namespace gpu {

using bf16 = __nv_bfloat16;

constexpr int HID = 4096;
constexpr int QDIM = 2048;
constexpr int KVDIM = 512;
constexpr int QKVDIM = QDIM + 2 * KVDIM;
constexpr int NEXP = 16;
constexpr int INTER = 448;
constexpr int VOCAB = 32064;
constexpr int NLAYER = 32;
constexpr int NHEAD = 16;
constexpr int NKV = 4;
constexpr int HDIM = 128;
constexpr int MAX_POS = 40;   // prompt (<= 32) + 7 fed-back decode tokens

constexpr int T_MAX = 1024;   // tokens per iteration
constexpr int R_MAX = 128;    // sequences per iteration
constexpr int ATT_QC = 4;     // query tokens per attention work item
constexpr int ITEM_MAX = T_MAX / ATT_QC + 2 * R_MAX;

struct SeqDesc {
    int slot;       // KV cache slot
    int tok_begin;  // first token row of this sequence in the iteration
    int n_tok;      // number of tokens processed in this iteration
    int pos_begin;  // position of the first processed token
};

// Iteration description. Lives in pinned host memory and is copied to the
// device before each forward pass.
struct Plan {
    int T, R, n_items, pad1;
    int tok_id[T_MAX];
    int tok_pos[T_MAX];
    int tok_slot[T_MAX];
    int last_tok[R_MAX];
    SeqDesc seq[R_MAX];
    float* out_ptr[R_MAX];  // mapped host destination for this sequence's logits
    int4 item[ITEM_MAX];    // attention work items: (seq, first query, query count, first query whose K/V it writes)
    int4 item_sd[ITEM_MAX]; // the item's sequence: (KV slot, first token row, first position, -)
};

struct LayerPtrs {
    float* ln1_w; float* ln1_b; float* ln2_w; float* ln2_b;
    bf16* wqkv; float* bqkv;   // [QKVDIM][HID] (tiled)
    bf16* wo; float* bo;       // [HID][QDIM] (tiled)
    float* gate;               // [NEXP][HID] (fp32, routing is precision sensitive)
    bf16* w13;                 // [NEXP][2*INTER][HID] (tiled), gate/up rows interleaved in groups of 8
    bf16* w2;                  // [NEXP][HID][INTER] (tiled)
    // the same matrices in the compressed chunk format (see layer.cu) with per-chunk exception descriptors
    unsigned char* qkv_c; unsigned* qkv_d;
    unsigned char* o_c; unsigned* o_d;
    unsigned char* w13_c; unsigned* w13_d;
    unsigned char* w2_c; unsigned* w2_d;
};

class GpuModel {
public:
    GpuModel(int device, int kv_slots);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    // Loads the weights of all models (one per local GPU) from the loader.
    static void load_all(const ModelLoader& loader, const std::vector<GpuModel*>& models);

    int device() const { return device_; }
    int kv_slots() const { return kv_slots_; }
    Plan* plan() { return h_plan_; }
    // Captures the CUDA graphs of decode-only iterations with R = 1..rmax
    // sequences (kernel launch configuration only; nothing is executed).
    void precapture(int rmax);
    // Enqueues a copy of KV positions [0, npos) of every layer from slot src to slot dst.
    void copy_kv(int src, int dst, int npos);
    // Launches one forward iteration described by plan() (asynchronous) and
    // returns the logits buffer index whose host copy must be awaited with
    // wait_copy() before the logits of this iteration are read on the host.
    int launch();
    // Waits for the last launched iteration; returns next token per sequence.
    const int* wait();
    void wait_copy(int buf);

private:
    void allocate();
    void enqueue_forward(int buf, int T, int R, int n_items);
    // mode 0: write split-K partials to part_; mode 1: W13 -> silu(gate)*up into act planes;
    // mode 2: out = (C + bias) + resid
    struct CwRef { const unsigned char* data; const unsigned* desc; long long chunks_per_e; bool ok; };
    void gemm(int which, int mode, const bf16* X, int lda, const int* a_rows, int M, const bf16* W, long long w_stride_e,
              CwRef cw, int N, int K, const int4* tiles, const int* num_tiles, int rows_total,
              int& splits, const float* bias = nullptr, const float* resid = nullptr, float* out = nullptr,
              const int* resid_rows = nullptr);

    int device_;
    int kv_slots_;
    int num_sms_ = 82;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t done_ = nullptr;
    cudaEvent_t ev_copied_[2] = {nullptr, nullptr};
    unsigned long long iter_ = 0;
    bool use_graphs_ = true;
    cudaGraphExec_t graphs_[2][R_MAX + 1] = {};  // decode-only iterations, by logits buffer and R
    float** d_outptr_ = nullptr;  // [2][R_MAX] host destinations of the logits rows
    float** h_outptr_ = nullptr;

    // weights
    void* arena_ = nullptr;
    std::size_t arena_bytes_ = 0;
    float* embed_ = nullptr;
    float* norm_w_ = nullptr;
    float* norm_b_ = nullptr;
    bf16* lm_w_ = nullptr;   // [VOCAB][HID] (tiled)
    unsigned char* lm_c_ = nullptr; unsigned* lm_d_ = nullptr;  // compressed copy
    void* cw_arena_ = nullptr;
    // whether a matrix (layer, GEMM kind 0..3; [NLAYER][0] = LM head) has few enough escapes to stream compressed
    bool cw_ok_[NLAYER + 1][4] = {};
    unsigned* cw_exc_ = nullptr;  // exception table of all compressed matrices
    float* lm_b_ = nullptr;
    LayerPtrs layers_[NLAYER];
    float2* rope_ = nullptr; // [MAX_POS][HDIM/2] (cos, sin)

    // kv cache: [slot][layer][pos][KVDIM]
    float* kcache_ = nullptr;
    float* vcache_ = nullptr;

    // workspaces
    Plan* h_plan_ = nullptr;
    Plan* d_plan_ = nullptr;
    int* h_next_ = nullptr;   // mapped
    float* x_ = nullptr;      // residual stream entering a layer
    float* h_ = nullptr;      // residual stream after attention
    // GEMM inputs as TERMS (= 2) BF16 planes, hi and lo (plane stride = rows * width)
    bf16* xn_ = nullptr;      // input layer norm output       [2][T_MAX][HID]
    bf16* hn_ = nullptr;      // post-attention norm output    [2][T_MAX][HID]
    bf16* ao_ = nullptr;      // attention output              [2][T_MAX][QDIM]
    bf16* act_ = nullptr;     // expert activations            [2][2*T_MAX][INTER]
    int* tickets_ = nullptr;  // split-K fixup counters
    int* group_ctr_ = nullptr;
    float* part_ = nullptr; std::size_t part_cap_ = 0;
    float* logits_ = nullptr;     // [2][R_MAX][VOCAB]
    int2* exp_ids_ = nullptr;
    float* rlogits_ = nullptr;
    float* qkv_ = nullptr;    // QKV projection with bias [T_MAX][QKVDIM]
public:
    int* count_log_ = nullptr; // debug: per-layer expert token counts of the last iteration (mapped)
private:
    int2* tok_rows_ = nullptr;
    int* assign_tok_ = nullptr;
    int4* tiles_ = nullptr;
    int* num_tiles_ = nullptr;
};

}  // namespace gpu
