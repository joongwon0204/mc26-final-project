#pragma once

#include "config.h"
#include "model_loader.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// Device-side Phi-tiny-MoE implementation. One GpuModel owns a full copy of the
// weights on one GPU, a KV cache with a fixed number of request slots and the
// workspaces needed to run one mixed prefill/decode iteration.
namespace gpu {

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

enum class WFmt : int { F32 = 0, F16 = 1, BF16 = 2 };

struct SeqDesc {
    int slot;       // KV cache slot
    int tok_begin;  // first token row of this sequence in the iteration
    int n_tok;      // number of tokens processed in this iteration
    int pos_begin;  // position of the first processed token
};

// Iteration description. Lives in pinned host memory and is copied to the
// device before each forward pass.
struct Plan {
    int T, R, pad0, pad1;
    int tok_id[T_MAX];
    int tok_pos[T_MAX];
    int tok_slot[T_MAX];
    int last_tok[R_MAX];
    SeqDesc seq[R_MAX];
    float* out_ptr[R_MAX];  // mapped host destination for this sequence's logits
};

struct LayerPtrs {
    float* ln1_w; float* ln1_b; float* ln2_w; float* ln2_b;
    void* wqkv; float* bqkv;   // [HID][QKVDIM]
    void* wo; float* bo;       // [QDIM][HID]
    float* gate;               // [NEXP][HID]
    void* w13;                 // [NEXP][HID][2*INTER] (gate/up interleaved)
    void* w2;                  // [NEXP][INTER][HID]
};

class GpuModel {
public:
    GpuModel(int device, WFmt fmt, int kv_slots);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    // Loads the weights of all models (one per local GPU) from the loader.
    static void load_all(const ModelLoader& loader, const std::vector<GpuModel*>& models);

    int device() const { return device_; }
    int kv_slots() const { return kv_slots_; }
    Plan* plan() { return h_plan_; }
    // Launches one forward iteration described by plan() (asynchronous).
    void launch();
    // Waits for the last launched iteration; returns next token per sequence.
    const int* wait();

private:
    void allocate();
    void gemm(const float* A, int lda, const int* a_rows, int M,
              const void* W, long long w_stride_e, int N, int K,
              const int4* tiles, const int* num_tiles, int max_tiles, int bm,
              int rows_total, int& splits);

    int device_;
    WFmt fmt_;
    int kv_slots_;
    int num_sms_ = 82;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t done_ = nullptr;

    // weights
    void* arena_ = nullptr;
    std::size_t arena_bytes_ = 0;
    float* embed_ = nullptr;
    float* norm_w_ = nullptr;
    float* norm_b_ = nullptr;
    void* lm_w_ = nullptr;   // [HID][VOCAB]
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
    float* x_ = nullptr; float* xn_ = nullptr; float* h_ = nullptr; float* hn_ = nullptr;
    float* q_ = nullptr; float* ao_ = nullptr; float* act_ = nullptr;
    float* part_ = nullptr; std::size_t part_cap_ = 0;
    float* logits_ = nullptr;
    int2* exp_ids_ = nullptr;
    int2* tok_rows_ = nullptr;
    int* assign_tok_ = nullptr;
    int4* tiles_ = nullptr;
    int* num_tiles_ = nullptr;
    int last_T_ = 0, last_R_ = 0;
};

}  // namespace gpu
