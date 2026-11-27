#include "layer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#define CK(x)                                                                        \
    do {                                                                             \
        cudaError_t err_ = (x);                                                      \
        if (err_ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(err_)); \
    } while (0)

namespace gpu {
namespace {

// ---------------------------------------------------------------------------
// Small device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum across a block of NT threads (NT multiple of 32). Result broadcast to all.
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) r += red[i];
    return r;
}

template <typename T> struct WLoad;
template <> struct WLoad<float> {
    static __device__ __forceinline__ void load4(const float* p, float* o) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    }
};
template <> struct WLoad<__nv_bfloat16> {
    static __device__ __forceinline__ void load4(const __nv_bfloat16* p, float* o) {
        // bf16 -> fp32 is exact: place the 16 stored bits in the high half.
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        o[0] = __uint_as_float(v.x << 16); o[1] = __uint_as_float(v.x & 0xffff0000u);
        o[2] = __uint_as_float(v.y << 16); o[3] = __uint_as_float(v.y & 0xffff0000u);
    }
};
template <> struct WLoad<__half> {
    static __device__ __forceinline__ void load4(const __half* p, float* o) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
    }
};

// ---------------------------------------------------------------------------
// Tiled SIMT GEMM: P[z][row][n] = sum_{k in chunk z} A[arow(row)][k] * W[e][k][n]
// W is stored K-major ([K][N]) so that a tile row is contiguous in N.
// ---------------------------------------------------------------------------
struct GemmArgs {
    const float* A; int lda; const int* a_rows; int M;
    const void* W; long long w_stride_e; int N; int K; int k_chunk;
    float* P; long long p_stride;
    const int4* tiles; const int* num_tiles;
};

template <typename WT, int BM, int BN, int BK, int TM, int TN, int STAGES>
struct GemmCfg {
    static constexpr int NT = (BM / TM) * (BN / TN);
    static constexpr int AK = BK + 4;
    static constexpr int WN = BN + 16 / (int)sizeof(WT);
    static constexpr int A_STAGE = BM * AK;  // floats
    static constexpr int W_STAGE = BK * WN;  // WT elements
    static constexpr std::size_t SMEM = STAGES * (A_STAGE * sizeof(float) + W_STAGE * sizeof(WT));
};

template <typename WT, int BM, int BN, int BK, int TM, int TN, int STAGES>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
gemm_kernel(GemmArgs g) {
    using C = GemmCfg<WT, BM, BN, BK, TM, TN, STAGES>;
    constexpr int NT = C::NT;
    constexpr int TXN = BN / TN;
    constexpr int TYN = BM / TM;
    constexpr int AK = C::AK;
    constexpr int WN = C::WN;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* As = reinterpret_cast<float*>(smem_raw);
    WT* Ws = reinterpret_cast<WT*>(smem_raw + STAGES * C::A_STAGE * sizeof(float));

    int e = 0, row0, rows;
    if (g.tiles) {
        if (static_cast<int>(blockIdx.y) >= *g.num_tiles) return;
        const int4 t = g.tiles[blockIdx.y];
        e = t.x; row0 = t.y; rows = t.z;
    } else {
        row0 = blockIdx.y * BM;
        rows = min(BM, g.M - row0);
        if (rows <= 0) return;
    }
    const int n0 = blockIdx.x * BN;
    const int kbase = blockIdx.z * g.k_chunk;
    const int ktiles = g.k_chunk / BK;
    const WT* W = reinterpret_cast<const WT*>(g.W) + static_cast<std::size_t>(e) * g.w_stride_e + n0 +
                  static_cast<std::size_t>(kbase) * g.N;
    const int tid = threadIdx.x;

    constexpr int A_CPR = BK / 4;
    constexpr int A_CHUNKS = BM * A_CPR;
    constexpr int A_ITERS = (A_CHUNKS + NT - 1) / NT;
    constexpr int W_EPC = 16 / (int)sizeof(WT);
    constexpr int W_CPR = BN / W_EPC;
    constexpr int W_CHUNKS = BK * W_CPR;
    constexpr int W_ITERS = (W_CHUNKS + NT - 1) / NT;

    const float* a_src[A_ITERS];
    int a_soff[A_ITERS];
    bool a_ok[A_ITERS];
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
        const int c = tid + i * NT;
        a_ok[i] = false;
        a_src[i] = g.A;
        a_soff[i] = 0;
        if (c < A_CHUNKS) {
            const int r = c / A_CPR, kc = (c % A_CPR) * 4;
            a_soff[i] = r * AK + kc;
            if (r < rows) {
                const int arow = g.a_rows ? g.a_rows[row0 + r] : row0 + r;
                a_src[i] = g.A + static_cast<std::size_t>(arow) * g.lda + kbase + kc;
                a_ok[i] = true;
            } else {
#pragma unroll
                for (int s = 0; s < STAGES; ++s)
                    *reinterpret_cast<float4*>(As + s * C::A_STAGE + a_soff[i]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }

    auto load_stage = [&](int stage, int kt) {
        const int koff = kt * BK;
        float* as = As + stage * C::A_STAGE;
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i)
            if (a_ok[i]) cp_async16(as + a_soff[i], a_src[i] + koff);
        WT* ws = Ws + stage * C::W_STAGE;
        const WT* wsrc = W + static_cast<std::size_t>(koff) * g.N;
#pragma unroll
        for (int i = 0; i < W_ITERS; ++i) {
            const int c = tid + i * NT;
            if ((W_CHUNKS % NT) == 0 || c < W_CHUNKS) {
                const int r = c / W_CPR, cc = (c % W_CPR) * W_EPC;
                cp_async16(ws + r * WN + cc, wsrc + static_cast<std::size_t>(r) * g.N + cc);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < ktiles) load_stage(s, s);
        cp_async_commit();
    }

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    const int tx = tid % TXN, ty = tid / TXN;
    for (int kt = 0; kt < ktiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + STAGES - 1;
            if (nk < ktiles) load_stage(nk % STAGES, nk);
            cp_async_commit();
        }
        const float* as = As + (kt % STAGES) * C::A_STAGE;
        const WT* ws = Ws + (kt % STAGES) * C::W_STAGE;
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = as[(ty + i * TYN) * AK + kk];
#pragma unroll
            for (int j = 0; j < TN; j += 4) WLoad<WT>::load4(ws + kk * WN + tx * TN + j, &b[j]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
    }
    cp_async_wait<0>();

    float* P = g.P + static_cast<std::size_t>(blockIdx.z) * g.p_stride;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty + i * TYN;
        if (r < rows) {
            float* dst = P + static_cast<std::size_t>(row0 + r) * g.N + n0 + tx * TN;
#pragma unroll
            for (int j = 0; j < TN; j += 4)
                *reinterpret_cast<float4*>(dst + j) = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
        }
    }
}

// ---------------------------------------------------------------------------
// Row kernels (one block of 256 threads per 4096-wide row)
// ---------------------------------------------------------------------------
constexpr int RT = 256;  // threads per row kernel
constexpr int RV = HID / (RT * 4);  // float4 per thread = 4

__device__ __forceinline__ void layer_norm_row(const float4 (&v)[RV], const float* __restrict__ w,
                                               const float* __restrict__ b, float* __restrict__ out,
                                               float* red) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < RV; ++i) s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
    const float mean = block_sum<RT>(s, red) / static_cast<float>(HID);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const float a = v[i].x - mean, bb = v[i].y - mean, c = v[i].z - mean, d = v[i].w - mean;
        q += (a * a + bb * bb) + (c * c + d * d);
    }
    const float var = block_sum<RT>(q, red) / static_cast<float>(HID);
    const float inv = 1.0f / sqrtf(var + mc26::NORM_EPS);
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const int c = (threadIdx.x + i * RT) * 4;
        const float4 ww = *reinterpret_cast<const float4*>(w + c);
        const float4 bb = *reinterpret_cast<const float4*>(b + c);
        float4 o;
        o.x = (v[i].x - mean) * inv * ww.x + bb.x;
        o.y = (v[i].y - mean) * inv * ww.y + bb.y;
        o.z = (v[i].z - mean) * inv * ww.z + bb.z;
        o.w = (v[i].w - mean) * inv * ww.w + bb.w;
        *reinterpret_cast<float4*>(out + c) = o;
    }
}

__global__ void __launch_bounds__(RT) embed_ln_kernel(const Plan* __restrict__ plan, const float* __restrict__ E,
                                                      const float* __restrict__ w, const float* __restrict__ b,
                                                      float* __restrict__ X, float* __restrict__ XN) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x;
    const float* src = E + static_cast<std::size_t>(plan->tok_id[t]) * HID;
    float4 v[RV];
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const int c = (threadIdx.x + i * RT) * 4;
        v[i] = *reinterpret_cast<const float4*>(src + c);
        *reinterpret_cast<float4*>(X + static_cast<std::size_t>(t) * HID + c) = v[i];
    }
    layer_norm_row(v, w, b, XN + static_cast<std::size_t>(t) * HID, red);
}

// out = sum_s P[s][t] + bias + residual ; then layer norm
__global__ void __launch_bounds__(RT) o_epilogue_ln_kernel(const float* __restrict__ P, int S, long long ps,
                                                           const float* __restrict__ bias,
                                                           const float* __restrict__ X,
                                                           const float* __restrict__ lw, const float* __restrict__ lb,
                                                           float* __restrict__ H, float* __restrict__ HN) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x;
    float4 v[RV];
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const int c = (threadIdx.x + i * RT) * 4;
        float4 a = *reinterpret_cast<const float4*>(P + static_cast<std::size_t>(t) * HID + c);
        for (int s = 1; s < S; ++s) {
            const float4 p = *reinterpret_cast<const float4*>(P + s * ps + static_cast<std::size_t>(t) * HID + c);
            a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
        }
        const float4 bb = *reinterpret_cast<const float4*>(bias + c);
        const float4 r = *reinterpret_cast<const float4*>(X + static_cast<std::size_t>(t) * HID + c);
        a.x = (a.x + bb.x) + r.x; a.y = (a.y + bb.y) + r.y; a.z = (a.z + bb.z) + r.z; a.w = (a.w + bb.w) + r.w;
        v[i] = a;
        *reinterpret_cast<float4*>(H + static_cast<std::size_t>(t) * HID + c) = a;
    }
    layer_norm_row(v, lw, lb, HN + static_cast<std::size_t>(t) * HID, red);
}

// x = (0.5*e0 + 0.5*e1) + h ; then layer norm (next layer input norm or final norm)
__global__ void __launch_bounds__(RT) moe_epilogue_ln_kernel(const float* __restrict__ P, int S, long long ps,
                                                             const int2* __restrict__ tok_rows,
                                                             const float* __restrict__ H,
                                                             const float* __restrict__ lw, const float* __restrict__ lb,
                                                             float* __restrict__ X, float* __restrict__ XN) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x;
    const int2 rr = tok_rows[t];
    float4 v[RV];
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const int c = (threadIdx.x + i * RT) * 4;
        float4 a = *reinterpret_cast<const float4*>(P + static_cast<std::size_t>(rr.x) * HID + c);
        float4 b = *reinterpret_cast<const float4*>(P + static_cast<std::size_t>(rr.y) * HID + c);
        for (int s = 1; s < S; ++s) {
            const float4 p = *reinterpret_cast<const float4*>(P + s * ps + static_cast<std::size_t>(rr.x) * HID + c);
            const float4 q = *reinterpret_cast<const float4*>(P + s * ps + static_cast<std::size_t>(rr.y) * HID + c);
            a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
            b.x += q.x; b.y += q.y; b.z += q.z; b.w += q.w;
        }
        const float4 h = *reinterpret_cast<const float4*>(H + static_cast<std::size_t>(t) * HID + c);
        float4 o;
        o.x = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.x), __fmul_rn(0.5f, b.x)), h.x);
        o.y = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.y), __fmul_rn(0.5f, b.y)), h.y);
        o.z = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.z), __fmul_rn(0.5f, b.z)), h.z);
        o.w = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.w), __fmul_rn(0.5f, b.w)), h.w);
        v[i] = o;
        *reinterpret_cast<float4*>(X + static_cast<std::size_t>(t) * HID + c) = o;
    }
    layer_norm_row(v, lw, lb, XN + static_cast<std::size_t>(t) * HID, red);
}

// ---------------------------------------------------------------------------
// QKV bias + RoPE + KV cache write
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) qkv_epilogue_kernel(const float* __restrict__ P, int S, long long ps,
                                                           const float* __restrict__ bias,
                                                           const Plan* __restrict__ plan,
                                                           const float2* __restrict__ rope,
                                                           float* __restrict__ Q, float* __restrict__ kc,
                                                           float* __restrict__ vc, int layer) {
    const int t = blockIdx.x;
    const int pos = plan->tok_pos[t];
    const int slot = plan->tok_slot[t];
    const float* p = P + static_cast<std::size_t>(t) * QKVDIM;
    const std::size_t cache_off = ((static_cast<std::size_t>(slot) * NLAYER + layer) * MAX_POS + pos) * KVDIM;
    auto colsum = [&](int col) {
        float v = p[col];
        for (int s = 1; s < S; ++s) v += p[s * ps + col];
        return v + bias[col];
    };
    for (int idx = threadIdx.x; idx < 20 * 64 + KVDIM; idx += blockDim.x) {
        if (idx < 20 * 64) {
            const int head = idx >> 6, j = idx & 63;
            const int col = head * HDIM + j;
            const float x0 = colsum(col), x1 = colsum(col + 64);
            const float2 cs = rope[pos * 64 + j];
            const float y0 = x0 * cs.x - x1 * cs.y;
            const float y1 = x1 * cs.x + x0 * cs.y;
            if (head < NHEAD) {
                Q[static_cast<std::size_t>(t) * QDIM + col] = y0;
                Q[static_cast<std::size_t>(t) * QDIM + col + 64] = y1;
            } else {
                const int kcol = (head - NHEAD) * HDIM + j;
                kc[cache_off + kcol] = y0;
                kc[cache_off + kcol + 64] = y1;
            }
        } else {
            const int i = idx - 20 * 64;
            vc[cache_off + i] = colsum(QDIM + KVDIM + i);
        }
    }
}

// ---------------------------------------------------------------------------
// Causal attention over the KV cache. Block = (sequence, kv head), warp = q head.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) attention_kernel(const Plan* __restrict__ plan, const float* __restrict__ Q,
                                                        const float* __restrict__ kc, const float* __restrict__ vc,
                                                        int layer, float* __restrict__ AO) {
    __shared__ __align__(16) float Ks[MAX_POS][HDIM];
    __shared__ __align__(16) float Vs[MAX_POS][HDIM];
    __shared__ float sc[4][MAX_POS];
    const SeqDesc sd = plan->seq[blockIdx.x];
    const int g = blockIdx.y;
    const int npos = sd.pos_begin + sd.n_tok;
    const std::size_t base = (static_cast<std::size_t>(sd.slot) * NLAYER + layer) * MAX_POS * KVDIM + g * HDIM;
    for (int idx = threadIdx.x; idx < npos * 32; idx += blockDim.x) {
        const int pp = idx >> 5, c = (idx & 31) * 4;
        *reinterpret_cast<float4*>(&Ks[pp][c]) = *reinterpret_cast<const float4*>(kc + base + pp * KVDIM + c);
        *reinterpret_cast<float4*>(&Vs[pp][c]) = *reinterpret_cast<const float4*>(vc + base + pp * KVDIM + c);
    }
    __syncthreads();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = g * 4 + w;
    const float scale = sqrtf(static_cast<float>(HDIM));
    for (int qi = 0; qi < sd.n_tok; ++qi) {
        const int t = sd.tok_begin + qi;
        const int nk = sd.pos_begin + qi + 1;
        const float4 q = *reinterpret_cast<const float4*>(Q + static_cast<std::size_t>(t) * QDIM + h * HDIM + lane * 4);
        for (int j = 0; j < nk; ++j) {
            const float4 k = *reinterpret_cast<const float4*>(&Ks[j][lane * 4]);
            float d = q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
            d = warp_sum(d);
            if (lane == 0) sc[w][j] = d / scale;
        }
        __syncwarp();
        float m = -INFINITY;
        for (int j = lane; j < nk; j += 32) m = fmaxf(m, sc[w][j]);
        m = warp_max(m);
        float den = 0.f;
        for (int j = lane; j < nk; j += 32) {
            const float pj = expf(sc[w][j] - m);
            sc[w][j] = pj;
            den += pj;
        }
        den = warp_sum(den);
        __syncwarp();
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < nk; ++j) {
            const float pj = sc[w][j] / den;
            const float4 v = *reinterpret_cast<const float4*>(&Vs[j][lane * 4]);
            o.x += pj * v.x; o.y += pj * v.y; o.z += pj * v.z; o.w += pj * v.w;
        }
        *reinterpret_cast<float4*>(AO + static_cast<std::size_t>(t) * QDIM + h * HDIM + lane * 4) = o;
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// MoE routing (exact replica of the reference routing rule)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) router_kernel(const float* __restrict__ HN, const float* __restrict__ gate,
                                                     int2* __restrict__ exp_ids) {
    __shared__ float logit[NEXP];
    const int t = blockIdx.x;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* x = HN + static_cast<std::size_t>(t) * HID;
    const float* gw = gate + static_cast<std::size_t>(w) * HID;
    float s = 0.f;
#pragma unroll 8
    for (int i = 0; i < HID / 128; ++i) {
        const int c = i * 128 + lane * 4;
        const float4 a = *reinterpret_cast<const float4*>(x + c);
        const float4 b = *reinterpret_cast<const float4*>(gw + c);
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) logit[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sc[NEXP];
        for (int e = 0; e < NEXP; ++e) {
            const float score = logit[e];
            const float rounded = floorf(fabsf(score) / mc26::ROUTER_SCORE_QUANTUM + 0.5f) * mc26::ROUTER_SCORE_QUANTUM;
            sc[e] = score < 0.0f ? -rounded : rounded;
        }
        int first = -1;
        float bv = -INFINITY;
        for (int e = 0; e < NEXP; ++e) {
            if (first < 0 || sc[e] > bv + mc26::ROUTER_TIE_EPS) { first = e; bv = sc[e]; }
        }
        int second = -1;
        bv = -INFINITY;
        for (int e = 0; e < NEXP; ++e) {
            if (e == first) continue;
            if (second < 0 || sc[e] > bv + mc26::ROUTER_TIE_EPS) { second = e; bv = sc[e]; }
        }
        exp_ids[t] = make_int2(first, second);
    }
}

// Groups token->expert assignments by expert (stable in token order) and
// builds the row-tile list for the grouped expert GEMMs.
__global__ void __launch_bounds__(512) group_kernel(int T, const int2* __restrict__ exp_ids, int bm,
                                                   int* __restrict__ assign_tok, int* __restrict__ tok_rows,
                                                   int4* __restrict__ tiles, int* __restrict__ num_tiles) {
    __shared__ int cnt[NEXP];
    __shared__ int off[NEXP + 1];
    const int e = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int c = 0;
    for (int base = 0; base < T; base += 32) {
        const int t = base + lane;
        bool pred = false;
        if (t < T) { const int2 id = exp_ids[t]; pred = (id.x == e) || (id.y == e); }
        c += __popc(__ballot_sync(0xffffffffu, pred));
    }
    if (lane == 0) cnt[e] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, n = 0;
        for (int i = 0; i < NEXP; ++i) {
            off[i] = o;
            for (int r = 0; r < cnt[i]; r += bm) tiles[n++] = make_int4(i, o + r, min(bm, cnt[i] - r), 0);
            o += cnt[i];
        }
        off[NEXP] = o;
        *num_tiles = n;
    }
    __syncthreads();
    int running = off[e];
    for (int base = 0; base < T; base += 32) {
        const int t = base + lane;
        bool pred = false;
        int which = 0;
        if (t < T) {
            const int2 id = exp_ids[t];
            pred = (id.x == e) || (id.y == e);
            which = (id.x == e) ? 0 : 1;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, pred);
        if (pred) {
            const int row = running + __popc(mask & ((1u << lane) - 1u));
            assign_tok[row] = t;
            tok_rows[2 * t + which] = row;
        }
        running += __popc(mask);
    }
}

// act[row][i] = silu(gate) * up, from the interleaved (gate, up) partial sums.
__global__ void __launch_bounds__(224) w13_epilogue_kernel(const float* __restrict__ P, int S, long long ps,
                                                           float* __restrict__ act) {
    const int row = blockIdx.x;
    const int i = threadIdx.x * 2;  // two units per thread
    const float* p = P + static_cast<std::size_t>(row) * (2 * INTER) + 2 * i;
    float4 a = *reinterpret_cast<const float4*>(p);
    for (int s = 1; s < S; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(p + s * ps);
        a.x += q.x; a.y += q.y; a.z += q.z; a.w += q.w;
    }
    const float g0 = a.x, u0 = a.y, g1 = a.z, u1 = a.w;
    const float s0 = g0 / (1.0f + expf(-g0));
    const float s1 = g1 / (1.0f + expf(-g1));
    *reinterpret_cast<float2*>(act + static_cast<std::size_t>(row) * INTER + i) = make_float2(s0 * u0, s1 * u1);
}

// logits = sum_s P + bias -> device copy + mapped host destination
__global__ void __launch_bounds__(256) lm_epilogue_kernel(const float* __restrict__ P, int S, long long ps,
                                                          const float* __restrict__ bias,
                                                          const Plan* __restrict__ plan,
                                                          float* __restrict__ logits) {
    const int r = blockIdx.y;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= VOCAB) return;
    const float* p = P + static_cast<std::size_t>(r) * VOCAB + n;
    float v = p[0];
    for (int s = 1; s < S; ++s) v += p[s * ps];
    v += bias[n];
    logits[static_cast<std::size_t>(r) * VOCAB + n] = v;
    plan->out_ptr[r][n] = v;
}

__global__ void __launch_bounds__(1024) argmax_kernel(const float* __restrict__ logits, int* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int r = blockIdx.x;
    const float* x = logits + static_cast<std::size_t>(r) * VOCAB;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int n = threadIdx.x; n < VOCAB; n += blockDim.x) {
        const float v = x[n];
        if (v > best) { best = v; idx = n; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { bv[w] = best; bi[w] = idx; }
    __syncthreads();
    if (w == 0) {
        best = bv[lane]; idx = bi[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) out[r] = idx;
    }
}

// ---------------------------------------------------------------------------
// Load-time conversion: dst[k*ldd + col_off + r*col_stride] = src[r*K + k]
// ---------------------------------------------------------------------------
template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__global__ void transpose_convert_kernel(const float* __restrict__ src, int rows, int K, T* __restrict__ dst,
                                         long long ldd, int col_off, int col_stride) {
    __shared__ float tile[32][33];
    const int k0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int r = r0 + i, k = k0 + threadIdx.x;
        tile[i][threadIdx.x] = (r < rows && k < K) ? src[static_cast<std::size_t>(r) * K + k] : 0.f;
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int k = k0 + i, r = r0 + threadIdx.x;
        if (r < rows && k < K)
            dst[static_cast<std::size_t>(k) * ldd + col_off + static_cast<std::size_t>(r) * col_stride] =
                from_float<T>(tile[threadIdx.x][i]);
    }
}

// ---------------------------------------------------------------------------
// GEMM dispatch
// ---------------------------------------------------------------------------
template <typename WT, int BM, int BN, int BK, int TM, int TN, int ST>
void set_gemm_attr() {
    using C = GemmCfg<WT, BM, BN, BK, TM, TN, ST>;
    CK(cudaFuncSetAttribute(gemm_kernel<WT, BM, BN, BK, TM, TN, ST>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(C::SMEM)));
}

template <typename WT>
void set_all_gemm_attrs() {
    set_gemm_attr<WT, 16, 64, 32, 1, 4, 4>();
    set_gemm_attr<WT, 32, 64, 32, 2, 4, 4>();
    set_gemm_attr<WT, 64, 64, 32, 4, 4, 3>();
    set_gemm_attr<WT, 128, 128, 16, 8, 8, 3>();
}

template <typename WT, int BM, int BN, int BK, int TM, int TN, int ST>
void launch_gemm(const GemmArgs& a, int grid_y, int splits, cudaStream_t st) {
    using C = GemmCfg<WT, BM, BN, BK, TM, TN, ST>;
    dim3 grid(a.N / BN, grid_y, splits);
    gemm_kernel<WT, BM, BN, BK, TM, TN, ST><<<grid, C::NT, C::SMEM, st>>>(a);
}

template <typename WT>
void dispatch_gemm(int bm, const GemmArgs& a, int grid_y_tiles, int splits, cudaStream_t st) {
    switch (bm) {
    case 16: launch_gemm<WT, 16, 64, 32, 1, 4, 4>(a, grid_y_tiles, splits, st); break;
    case 32: launch_gemm<WT, 32, 64, 32, 2, 4, 4>(a, grid_y_tiles, splits, st); break;
    case 64: launch_gemm<WT, 64, 64, 32, 4, 4, 3>(a, grid_y_tiles, splits, st); break;
    default: launch_gemm<WT, 128, 128, 16, 8, 8, 3>(a, grid_y_tiles, splits, st); break;
    }
}

int pick_bm(int rows_per_group, int N) {
    if (rows_per_group <= 16) return 16;
    if (rows_per_group <= 32) return 32;
    if (rows_per_group <= 64 || (N % 128) != 0) return 64;
    return 128;
}

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

}  // namespace

// ---------------------------------------------------------------------------
// GpuModel
// ---------------------------------------------------------------------------
GpuModel::GpuModel(int device, WFmt fmt, int kv_slots) : device_(device), fmt_(fmt), kv_slots_(kv_slots) {
    CK(cudaSetDevice(device_));
    CK(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
    if (fmt_ == WFmt::F32) set_all_gemm_attrs<float>();
    else if (fmt_ == WFmt::F16) set_all_gemm_attrs<__half>();
    else set_all_gemm_attrs<__nv_bfloat16>();
    allocate();
}

GpuModel::~GpuModel() {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    cudaFree(arena_);
    cudaFree(kcache_);
    cudaFree(vcache_);
    cudaFree(rope_);
    cudaFree(d_plan_);
    cudaFreeHost(h_plan_);
    cudaFreeHost(h_next_);
    cudaFree(x_); cudaFree(xn_); cudaFree(h_); cudaFree(hn_);
    cudaFree(q_); cudaFree(ao_); cudaFree(act_); cudaFree(part_); cudaFree(logits_);
    cudaFree(exp_ids_); cudaFree(tok_rows_); cudaFree(assign_tok_); cudaFree(tiles_); cudaFree(num_tiles_);
    cudaEventDestroy(done_);
    cudaStreamDestroy(stream_);
}

void GpuModel::allocate() {
    const std::size_t ws = fmt_ == WFmt::F32 ? 4 : 2;
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) { const std::size_t o = off; off = align_up(off + bytes, 256); return o; };
    const std::size_t o_embed = take(static_cast<std::size_t>(VOCAB) * HID * 4);
    const std::size_t o_norm_w = take(HID * 4), o_norm_b = take(HID * 4);
    const std::size_t o_lm_w = take(static_cast<std::size_t>(VOCAB) * HID * ws);
    const std::size_t o_lm_b = take(VOCAB * 4);
    struct LO { std::size_t ln[4], wqkv, bqkv, wo, bo, gate, w13, w2; } lo[NLAYER];
    for (int l = 0; l < NLAYER; ++l) {
        for (int i = 0; i < 4; ++i) lo[l].ln[i] = take(HID * 4);
        lo[l].wqkv = take(static_cast<std::size_t>(HID) * QKVDIM * ws);
        lo[l].bqkv = take(QKVDIM * 4);
        lo[l].wo = take(static_cast<std::size_t>(QDIM) * HID * ws);
        lo[l].bo = take(HID * 4);
        lo[l].gate = take(static_cast<std::size_t>(NEXP) * HID * 4);
        lo[l].w13 = take(static_cast<std::size_t>(NEXP) * HID * 2 * INTER * ws);
        lo[l].w2 = take(static_cast<std::size_t>(NEXP) * INTER * HID * ws);
    }
    arena_bytes_ = off;
    CK(cudaMalloc(&arena_, arena_bytes_));
    char* b = static_cast<char*>(arena_);
    embed_ = reinterpret_cast<float*>(b + o_embed);
    norm_w_ = reinterpret_cast<float*>(b + o_norm_w);
    norm_b_ = reinterpret_cast<float*>(b + o_norm_b);
    lm_w_ = b + o_lm_w;
    lm_b_ = reinterpret_cast<float*>(b + o_lm_b);
    for (int l = 0; l < NLAYER; ++l) {
        LayerPtrs& L = layers_[l];
        L.ln1_w = reinterpret_cast<float*>(b + lo[l].ln[0]);
        L.ln1_b = reinterpret_cast<float*>(b + lo[l].ln[1]);
        L.ln2_w = reinterpret_cast<float*>(b + lo[l].ln[2]);
        L.ln2_b = reinterpret_cast<float*>(b + lo[l].ln[3]);
        L.wqkv = b + lo[l].wqkv;
        L.bqkv = reinterpret_cast<float*>(b + lo[l].bqkv);
        L.wo = b + lo[l].wo;
        L.bo = reinterpret_cast<float*>(b + lo[l].bo);
        L.gate = reinterpret_cast<float*>(b + lo[l].gate);
        L.w13 = b + lo[l].w13;
        L.w2 = b + lo[l].w2;
    }

    const std::size_t kv_elems = static_cast<std::size_t>(kv_slots_) * NLAYER * MAX_POS * KVDIM;
    CK(cudaMalloc(&kcache_, kv_elems * 4));
    CK(cudaMalloc(&vcache_, kv_elems * 4));

    // RoPE table computed exactly like the reference implementation.
    std::vector<float2> rope(MAX_POS * (HDIM / 2));
    for (int s = 0; s < MAX_POS; ++s)
        for (int j = 0; j < HDIM / 2; ++j) {
            const float inv = std::pow(mc26::ROPE_THETA, -2.0f * static_cast<float>(j) / static_cast<float>(HDIM));
            rope[s * 64 + j] = make_float2(std::cos(static_cast<float>(s) * inv), std::sin(static_cast<float>(s) * inv));
        }
    CK(cudaMalloc(&rope_, rope.size() * sizeof(float2)));
    CK(cudaMemcpy(rope_, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice));

    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_plan_), sizeof(Plan), cudaHostAllocPortable));
    std::memset(h_plan_, 0, sizeof(Plan));
    CK(cudaMalloc(&d_plan_, sizeof(Plan)));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_next_), R_MAX * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));

    CK(cudaMalloc(&x_, static_cast<std::size_t>(T_MAX) * HID * 4));
    CK(cudaMalloc(&xn_, static_cast<std::size_t>(T_MAX) * HID * 4));
    CK(cudaMalloc(&h_, static_cast<std::size_t>(T_MAX) * HID * 4));
    CK(cudaMalloc(&hn_, static_cast<std::size_t>(T_MAX) * HID * 4));
    CK(cudaMalloc(&q_, static_cast<std::size_t>(T_MAX) * QDIM * 4));
    CK(cudaMalloc(&ao_, static_cast<std::size_t>(T_MAX) * QDIM * 4));
    CK(cudaMalloc(&act_, static_cast<std::size_t>(2 * T_MAX) * INTER * 4));
    part_cap_ = static_cast<std::size_t>(2 * T_MAX) * HID * 2;
    CK(cudaMalloc(&part_, part_cap_ * 4));
    CK(cudaMalloc(&logits_, static_cast<std::size_t>(R_MAX) * VOCAB * 4));
    CK(cudaMalloc(&exp_ids_, T_MAX * sizeof(int2)));
    CK(cudaMalloc(&tok_rows_, T_MAX * sizeof(int2)));
    CK(cudaMalloc(&assign_tok_, 2 * T_MAX * sizeof(int)));
    CK(cudaMalloc(&tiles_, (2 * T_MAX + NEXP) * sizeof(int4)));
    CK(cudaMalloc(&num_tiles_, sizeof(int)));
}

void GpuModel::gemm(const float* A, int lda, const int* a_rows, int M, const void* W, long long w_stride_e,
                    int N, int K, const int4* tiles, const int* num_tiles, int max_tiles, int bm,
                    int rows_total, int& splits) {
    const int bn = bm == 128 ? 128 : 64;
    const int bk = bm == 128 ? 16 : 32;
    const int grid_y = tiles ? max_tiles : (M + bm - 1) / bm;
    // expected number of active row tiles
    const int active_y = tiles ? std::min(max_tiles, NEXP) : grid_y;
    const int base = (N / bn) * active_y;
    int s = 1;
    while (base * s < 2 * num_sms_ && (K % (2 * s * bk)) == 0 && K / (2 * s) >= 128 &&
           static_cast<std::size_t>(2 * s) * rows_total * N <= part_cap_)
        s *= 2;
    splits = s;
    GemmArgs a;
    a.A = A; a.lda = lda; a.a_rows = a_rows; a.M = M;
    a.W = W; a.w_stride_e = w_stride_e; a.N = N; a.K = K; a.k_chunk = K / s;
    a.P = part_; a.p_stride = static_cast<long long>(rows_total) * N;
    a.tiles = tiles; a.num_tiles = num_tiles;
    if (fmt_ == WFmt::F32) dispatch_gemm<float>(bm, a, grid_y, s, stream_);
    else if (fmt_ == WFmt::F16) dispatch_gemm<__half>(bm, a, grid_y, s, stream_);
    else dispatch_gemm<__nv_bfloat16>(bm, a, grid_y, s, stream_);
}

void GpuModel::launch() {
    const int T = h_plan_->T, R = h_plan_->R;
    if (T <= 0 || T > T_MAX || R <= 0 || R > R_MAX) throw std::runtime_error("invalid iteration plan");
    last_T_ = T;
    last_R_ = R;
    CK(cudaMemcpyAsync(d_plan_, h_plan_, sizeof(Plan), cudaMemcpyHostToDevice, stream_));
    embed_ln_kernel<<<T, RT, 0, stream_>>>(d_plan_, embed_, layers_[0].ln1_w, layers_[0].ln1_b, x_, xn_);
    const int bm_dense = pick_bm(T, 64);
    const int bm_dense_qkv = pick_bm(T, QKVDIM);
    const int bm_moe = pick_bm((2 * T + NEXP - 1) / NEXP, 2 * INTER);
    const int bm_moe2 = bm_moe == 128 ? 128 : bm_moe;
    const int max_tiles = (2 * T + bm_moe - 1) / bm_moe + NEXP;
    for (int l = 0; l < NLAYER; ++l) {
        const LayerPtrs& L = layers_[l];
        int s = 1;
        gemm(xn_, HID, nullptr, T, L.wqkv, 0, QKVDIM, HID, nullptr, nullptr, 0, bm_dense_qkv, T, s);
        qkv_epilogue_kernel<<<T, 256, 0, stream_>>>(part_, s, static_cast<long long>(T) * QKVDIM, L.bqkv, d_plan_,
                                                     rope_, q_, kcache_, vcache_, l);
        attention_kernel<<<dim3(R, NKV), 128, 0, stream_>>>(d_plan_, q_, kcache_, vcache_, l, ao_);
        gemm(ao_, QDIM, nullptr, T, L.wo, 0, HID, QDIM, nullptr, nullptr, 0, pick_bm(T, HID), T, s);
        o_epilogue_ln_kernel<<<T, RT, 0, stream_>>>(part_, s, static_cast<long long>(T) * HID, L.bo, x_, L.ln2_w,
                                                     L.ln2_b, h_, hn_);
        router_kernel<<<T, 512, 0, stream_>>>(hn_, L.gate, exp_ids_);
        group_kernel<<<1, 512, 0, stream_>>>(T, exp_ids_, bm_moe, assign_tok_, reinterpret_cast<int*>(tok_rows_),
                                             tiles_, num_tiles_);
        gemm(hn_, HID, assign_tok_, 2 * T, L.w13, static_cast<long long>(HID) * 2 * INTER, 2 * INTER, HID, tiles_,
             num_tiles_, max_tiles, bm_moe, 2 * T, s);
        w13_epilogue_kernel<<<2 * T, 224, 0, stream_>>>(part_, s, static_cast<long long>(2 * T) * 2 * INTER, act_);
        gemm(act_, INTER, nullptr, 2 * T, L.w2, static_cast<long long>(INTER) * HID, HID, INTER, tiles_, num_tiles_,
             max_tiles, bm_moe2, 2 * T, s);
        const float* nw = l + 1 < NLAYER ? layers_[l + 1].ln1_w : norm_w_;
        const float* nb = l + 1 < NLAYER ? layers_[l + 1].ln1_b : norm_b_;
        moe_epilogue_ln_kernel<<<T, RT, 0, stream_>>>(part_, s, static_cast<long long>(2 * T) * HID, tok_rows_, h_,
                                                       nw, nb, x_, xn_);
    }
    (void)bm_dense;
    int s = 1;
    gemm(xn_, HID, reinterpret_cast<const int*>(reinterpret_cast<const char*>(d_plan_) + offsetof(Plan, last_tok)), R, lm_w_, 0, VOCAB, HID, nullptr, nullptr, 0, pick_bm(R, VOCAB), R, s);
    lm_epilogue_kernel<<<dim3((VOCAB + 255) / 256, R), 256, 0, stream_>>>(part_, s, static_cast<long long>(R) * VOCAB,
                                                                          lm_b_, d_plan_, logits_);
    argmax_kernel<<<R, 1024, 0, stream_>>>(logits_, h_next_);
    CK(cudaGetLastError());
    CK(cudaEventRecord(done_, stream_));
}

const int* GpuModel::wait() {
    CK(cudaEventSynchronize(done_));
    return h_next_;
}

// ---------------------------------------------------------------------------
// Weight loading (shared by all local GPUs)
// ---------------------------------------------------------------------------
namespace {
struct Job {
    std::string name;
    std::size_t row0, rows, K;   // source rows [row0, row0+rows) of a [*, K] tensor
    bool transpose;
    // destination: per-model pointer resolver
    std::function<char*(GpuModel*)> dst;  // raw: destination address; transpose: base of [K][ldd]
    long long ldd;
    int col_off, col_stride;
};
}  // namespace

void GpuModel::load_all(const ModelLoader& loader, const std::vector<GpuModel*>& models) {
    std::vector<Job> jobs;
    const std::size_t CH_ROWS_BIG = 2048;  // rows per chunk for vocab-sized tensors
    auto raw = [&](const std::string& name, std::function<char*(GpuModel*)> dst) {
        Job j;
        j.name = name; j.row0 = 0; j.rows = loader.elements(name); j.K = 1; j.transpose = false;
        j.dst = std::move(dst); j.ldd = 0; j.col_off = 0; j.col_stride = 1;
        jobs.push_back(std::move(j));
    };
    auto tr = [&](const std::string& name, std::size_t rows, std::size_t K, std::function<char*(GpuModel*)> dst,
                  long long ldd, int col_off, int col_stride, std::size_t row0 = 0) {
        Job j;
        j.name = name; j.row0 = row0; j.rows = rows; j.K = K; j.transpose = true;
        j.dst = std::move(dst); j.ldd = ldd; j.col_off = col_off; j.col_stride = col_stride;
        jobs.push_back(std::move(j));
    };
    // Embedding (raw, chunked by rows)
    for (std::size_t r = 0; r < static_cast<std::size_t>(VOCAB); r += CH_ROWS_BIG) {
        const std::size_t n = std::min<std::size_t>(CH_ROWS_BIG, VOCAB - r);
        Job j;
        j.name = "model.embed_tokens.weight"; j.row0 = r; j.rows = n; j.K = HID; j.transpose = false;
        j.dst = [r](GpuModel* m) { return reinterpret_cast<char*>(m->embed_ + r * HID); };
        j.ldd = 0; j.col_off = 0; j.col_stride = 1;
        jobs.push_back(std::move(j));
    }
    for (std::size_t r = 0; r < static_cast<std::size_t>(VOCAB); r += CH_ROWS_BIG) {
        const std::size_t n = std::min<std::size_t>(CH_ROWS_BIG, VOCAB - r);
        tr("lm_head.weight", n, HID, [](GpuModel* m) { return static_cast<char*>(m->lm_w_); }, VOCAB,
           static_cast<int>(r), 1, r);
    }
    raw("lm_head.bias", [](GpuModel* m) { return reinterpret_cast<char*>(m->lm_b_); });
    raw("model.norm.weight", [](GpuModel* m) { return reinterpret_cast<char*>(m->norm_w_); });
    raw("model.norm.bias", [](GpuModel* m) { return reinterpret_cast<char*>(m->norm_b_); });
    for (int l = 0; l < NLAYER; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        raw(p + "input_layernorm.weight", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln1_w); });
        raw(p + "input_layernorm.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln1_b); });
        raw(p + "post_attention_layernorm.weight", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln2_w); });
        raw(p + "post_attention_layernorm.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln2_b); });
        raw(p + "self_attn.q_proj.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv); });
        raw(p + "self_attn.k_proj.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv + QDIM); });
        raw(p + "self_attn.v_proj.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv + QDIM + KVDIM); });
        raw(p + "self_attn.o_proj.bias", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bo); });
        raw(p + "block_sparse_moe.gate.weight", [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].gate); });
        auto wqkv = [l](GpuModel* m) { return static_cast<char*>(m->layers_[l].wqkv); };
        tr(p + "self_attn.q_proj.weight", QDIM, HID, wqkv, QKVDIM, 0, 1);
        tr(p + "self_attn.k_proj.weight", KVDIM, HID, wqkv, QKVDIM, QDIM, 1);
        tr(p + "self_attn.v_proj.weight", KVDIM, HID, wqkv, QKVDIM, QDIM + KVDIM, 1);
        tr(p + "self_attn.o_proj.weight", HID, QDIM, [l](GpuModel* m) { return static_cast<char*>(m->layers_[l].wo); },
           HID, 0, 1);
        for (int e = 0; e < NEXP; ++e) {
            const std::string ep = p + "block_sparse_moe.experts." + std::to_string(e) + ".";
            auto w13 = [l, e](GpuModel* m) {
                const std::size_t es = m->fmt_ == WFmt::F32 ? 4 : 2;
                return static_cast<char*>(m->layers_[l].w13) + static_cast<std::size_t>(e) * HID * 2 * INTER * es;
            };
            auto w2 = [l, e](GpuModel* m) {
                const std::size_t es = m->fmt_ == WFmt::F32 ? 4 : 2;
                return static_cast<char*>(m->layers_[l].w2) + static_cast<std::size_t>(e) * INTER * HID * es;
            };
            tr(ep + "w1.weight", INTER, HID, w13, 2 * INTER, 0, 2);
            tr(ep + "w3.weight", INTER, HID, w13, 2 * INTER, 1, 2);
            tr(ep + "w2.weight", HID, INTER, w2, HID, 0, 1);
        }
    }

    const int nthreads = 12;
    const std::size_t max_floats = CH_ROWS_BIG * HID;  // 8M floats = 32 MB
    std::atomic<std::size_t> next{0};
    std::mutex err_mu;
    std::string err;
    auto worker = [&]() {
        try {
            float* host = nullptr;
            CK(cudaHostAlloc(reinterpret_cast<void**>(&host), max_floats * 4, cudaHostAllocPortable));
            std::vector<float*> stage(models.size(), nullptr);
            std::vector<cudaStream_t> streams(models.size());
            for (std::size_t d = 0; d < models.size(); ++d) {
                CK(cudaSetDevice(models[d]->device_));
                CK(cudaMalloc(&stage[d], max_floats * 4));
                CK(cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking));
            }
            for (;;) {
                const std::size_t ji = next.fetch_add(1);
                if (ji >= jobs.size()) break;
                const Job& j = jobs[ji];
                const std::size_t count = j.rows * j.K;
                if (count > max_floats) throw std::runtime_error("load chunk too large: " + j.name);
                loader.read_range(j.name, j.row0 * j.K, count, host);
                for (std::size_t d = 0; d < models.size(); ++d) {
                    GpuModel* m = models[d];
                    CK(cudaSetDevice(m->device_));
                    if (!j.transpose) {
                        CK(cudaMemcpyAsync(j.dst(m), host, count * 4, cudaMemcpyHostToDevice, streams[d]));
                    } else {
                        CK(cudaMemcpyAsync(stage[d], host, count * 4, cudaMemcpyHostToDevice, streams[d]));
                        dim3 grid((static_cast<unsigned>(j.K) + 31) / 32, (static_cast<unsigned>(j.rows) + 31) / 32);
                        dim3 block(32, 8);
                        if (m->fmt_ == WFmt::F32)
                            transpose_convert_kernel<float><<<grid, block, 0, streams[d]>>>(
                                stage[d], static_cast<int>(j.rows), static_cast<int>(j.K),
                                reinterpret_cast<float*>(j.dst(m)), j.ldd, j.col_off, j.col_stride);
                        else if (m->fmt_ == WFmt::F16)
                            transpose_convert_kernel<__half><<<grid, block, 0, streams[d]>>>(
                                stage[d], static_cast<int>(j.rows), static_cast<int>(j.K),
                                reinterpret_cast<__half*>(j.dst(m)), j.ldd, j.col_off, j.col_stride);
                        else
                            transpose_convert_kernel<__nv_bfloat16><<<grid, block, 0, streams[d]>>>(
                                stage[d], static_cast<int>(j.rows), static_cast<int>(j.K),
                                reinterpret_cast<__nv_bfloat16*>(j.dst(m)), j.ldd, j.col_off, j.col_stride);
                        CK(cudaGetLastError());
                    }
                }
                for (std::size_t d = 0; d < models.size(); ++d) CK(cudaStreamSynchronize(streams[d]));
            }
            for (std::size_t d = 0; d < models.size(); ++d) {
                CK(cudaSetDevice(models[d]->device_));
                CK(cudaFree(stage[d]));
                CK(cudaStreamDestroy(streams[d]));
            }
            CK(cudaFreeHost(host));
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = ex.what();
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nthreads; ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (!err.empty()) throw std::runtime_error("model load failed: " + err);
    for (GpuModel* m : models) {
        CK(cudaSetDevice(m->device_));
        CK(cudaDeviceSynchronize());
    }
}

}  // namespace gpu
