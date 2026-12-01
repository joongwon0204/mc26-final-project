#include "layer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#define CK(x)                                                                        \
    do {                                                                             \
        cudaError_t err_ = (x);                                                      \
        if (err_ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(err_)); \
    } while (0)

namespace gpu {
namespace {

constexpr int TERMS = 2;                                       // bf16 planes stored per activation
constexpr std::size_t XN_PLANE = static_cast<std::size_t>(T_MAX) * HID;
constexpr std::size_t AO_PLANE = static_cast<std::size_t>(T_MAX) * QDIM;
constexpr std::size_t ACT_PLANE = static_cast<std::size_t>(2 * T_MAX) * INTER;
constexpr int TICKETS = 16384;
// Compressed weights: 16 rows x 64 k per chunk, laid out in MMA A-fragment
// order: [32 lanes][16 B] 4-bit exponent codes | [32 lanes][32 B] sign+mantissa
// bytes | [16] per-row base exponents. code c means exponent base - c; code 15
// marks an escape whose exact BF16 bits live in a global exception table.
constexpr int CW_CHUNK = 1552;
constexpr std::size_t CW_EXC_CAP = std::size_t(8) << 20;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void ldsm_x2(unsigned (&r)[2], const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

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

// x = hi + mid + lo, each a BF16 value; all subtractions are exact in FP32
// (only the first TERMS planes are stored).
__device__ __forceinline__ void split3(float x, bf16& h, bf16& m, bf16& l) {
    h = __float2bfloat16_rn(x);
    const float r1 = x - __bfloat162float(h);
    m = __float2bfloat16_rn(r1);
    const float r2 = r1 - __bfloat162float(m);
    l = __float2bfloat16_rn(r2);
}
// Stores 4 consecutive values into the TERMS planes (plane stride ps elements).
__device__ __forceinline__ void split_store4(const float4 v, bf16* __restrict__ dst, std::size_t ps) {
    bf16 h[4], m[4], l[4];
    split3(v.x, h[0], m[0], l[0]);
    split3(v.y, h[1], m[1], l[1]);
    split3(v.z, h[2], m[2], l[2]);
    split3(v.w, h[3], m[3], l[3]);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(h);
    if (TERMS >= 2) *reinterpret_cast<uint2*>(dst + ps) = *reinterpret_cast<const uint2*>(m);
    if (TERMS >= 3) *reinterpret_cast<uint2*>(dst + 2 * ps) = *reinterpret_cast<const uint2*>(l);
}
__device__ __forceinline__ void split_store1(const float v, bf16* __restrict__ dst, std::size_t ps) {
    bf16 h, m, l;
    split3(v, h, m, l);
    dst[0] = h;
    if (TERMS >= 2) dst[ps] = m;
    if (TERMS >= 3) dst[2 * ps] = l;
}

// Decodes one compressed chunk into this lane's A fragments (af[k16 step][reg]).
// Returns true if any of the lane's weights is an escape (needs cw_patch).
__device__ __forceinline__ bool cw_decode_regs(const uint4 cw, const uint4 s0, const uint4 s1, unsigned b0, unsigned b1,
                                               unsigned (&af)[4][4]) {
    const unsigned B0 = (b0 << 7) | (b0 << 23), B1 = (b1 << 7) | (b1 << 23);
    const unsigned cws[4] = {cw.x, cw.y, cw.z, cw.w};
    const unsigned sms[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            // weights i = 8 ks + 2 r (+1): bytes (i % 4, i % 4 + 1) of sign/mantissa word i / 4
            const unsigned x = __byte_perm(sms[ks * 2 + (r >> 1)], 0u, (r & 1) ? 0x4342u : 0x4140u);
            const unsigned cc = (cws[ks] >> (4 * r)) & 0x000F000Fu;
            const unsigned ex = ((r & 1) ? B1 : B0) - (cc << 7);
            af[ks][r] = (x & 0x007F007Fu) | ex | ((x << 8) & 0x80008000u);
        }
    unsigned t = 0;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) t |= cws[ks] & (cws[ks] >> 1) & (cws[ks] >> 2) & (cws[ks] >> 3);
    return (t & 0x11111111u) != 0;
}
__device__ __forceinline__ bool cw_decode(const unsigned char* ch, int lane, unsigned (&af)[4][4]) {
    const int gq = lane >> 2;
    return cw_decode_regs(*reinterpret_cast<const uint4*>(ch + lane * 16), *reinterpret_cast<const uint4*>(ch + 512 + lane * 32),
                          *reinterpret_cast<const uint4*>(ch + 512 + lane * 32 + 16), ch[1536 + gq], ch[1536 + gq + 8], af);
}
// Replaces escaped weights with their exact BF16 bits. Called by the whole
// warp: the chunk's exception list is loaded 32 entries at a time (one per
// lane) and broadcast with shuffles. Escapes are rare (matrices where they are
// not use the BF16 path, see GpuModel::cw_ok_), so the select chain is cheap.
__device__ __forceinline__ void cw_patch(unsigned (&af)[4][4], unsigned desc, const unsigned* __restrict__ exc, int lane) {
    const unsigned off = desc >> 8, cnt = desc & 255u;
    for (unsigned b = 0; b < cnt; b += 32) {
        const unsigned mine = b + lane < cnt ? __ldg(exc + off + b + lane) : 0xFFFFFFFFu;
        const unsigned n = min(32u, cnt - b);
        for (unsigned j = 0; j < n; ++j) {
            const unsigned ent = __shfl_sync(0xffffffffu, mine, j);
            if ((ent >> 21) != static_cast<unsigned>(lane)) continue;
            const int q = (ent >> 17) & 15;           // fragment register (weight index / 2)
            const int sh = ((ent >> 16) & 1) * 16;    // half
            const unsigned v = (ent & 0xFFFFu) << sh, keep = ~(0xFFFFu << sh);
#pragma unroll
            for (int k = 0; k < 16; ++k)
                if (k == q) af[k >> 2][k & 3] = (af[k >> 2][k & 3] & keep) | v;
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-core GEMM (BF16 x BF16 -> FP32), "swapped" so that weight rows map to
// the MMA M dimension and tokens to the N dimension (8 tokens per MMA):
//   C[row][n] = sum_k X[arow(row)][k] * W[e][n][k],  X = sum of TERMS bf16 planes
// W is stored in 64x64 tiles: element (n, k) of an [N][K] matrix lives at
//   ((n/64) * (K/64) + k/64) * 4096 + (n%64) * 64 + k%64.
// mode 0 writes split-K partials P[z][row][n]; mode 1 (W13) applies
// silu(gate) * up and writes the activation planes (split-K partials are
// reduced in a fixed order by the last CTA of each tile).
// ---------------------------------------------------------------------------
struct TcArgs {
    const bf16* X; std::size_t x_plane; int lda; const int* a_rows; int M;
    const bf16* W; long long w_stride_e; int N; int K; int k_chunk;
    float* P; long long p_stride;
    const int4* tiles; const int* num_tiles;
    bf16* act; int* tickets;
    const unsigned char* cw; long long cw_stride_e;  // compressed weights (CW configs), bytes per expert
    const unsigned* cw_desc; long long desc_stride_e; // per chunk: exception offset << 8 | count
    const unsigned* cw_exc;
    const float* bias; const float* resid; float* out;  // mode 2: out = (C + bias) [+ resid]
    const int* resid_rows;                              // optional gather of residual rows
};

template <int WN_, int WT_, int MT_, int NT8_, int BK_, int ST_, bool CW_>
struct Tc {
    static constexpr int WN = WN_, WT = WT_, MT = MT_, NT8 = NT8_, BK = BK_, ST = ST_;
    static constexpr bool CW = CW_, REG = false;
    static_assert(!CW || (BK == 64 && MT == 1), "compressed weights need BK = 64 and one 16-row block per warp");
    static constexpr int NTH = WN * WT * 32;
    static constexpr int BN = WN * MT * 16;
    static constexpr int BT = WT * NT8 * 8;
    static constexpr int LDS = BK + 8;
    static constexpr int W_STAGE = BN * LDS;
    static constexpr int X_STAGE = BT * LDS;
    static constexpr int W_STAGE_BYTES = CW ? (BN / 16) * CW_CHUNK : W_STAGE * 2;
    static constexpr int PIPE_BYTES = ST * (W_STAGE_BYTES + TERMS * X_STAGE * 2);
    static constexpr int EPI_LD = BN + 4;
    static constexpr int EPI_BYTES = BT * EPI_LD * 4;
    static constexpr int SMEM = PIPE_BYTES > EPI_BYTES ? PIPE_BYTES : EPI_BYTES;
};

// Register-streamed compressed GEMM tile (few tokens): WN warps, each owning
// one 16-row block, NT8 8-token MMA tiles, and D compressed chunks in flight
// per warp in registers. The CTA's X slice (its whole K range) is staged in
// shared memory once, so the main loop has no block-wide synchronization.
template <int WN_, int NT8_, int D_>
struct Tr {
    static constexpr int WN = WN_, MT = 1, NT8 = NT8_, D = D_, BK = 64;
    static constexpr bool CW = true, REG = true;
    static constexpr int NTH = WN * 32;
    static constexpr int BN = WN * 16;
    static constexpr int BT = NT8 * 8;
    static constexpr int EPI_LD = BN + 4;
    static constexpr int EPI_BYTES = BT * EPI_LD * 4;
    static constexpr int SMEM_MAX = 96 * 1024;
    static int smem_bytes(int k_chunk) {
        const int x = BT * (k_chunk + 8) * TERMS * 2;
        return x > EPI_BYTES ? x : EPI_BYTES;
    }
};

// Shared GEMM epilogue: stages the accumulators through shared memory and
// writes partials (mode 0 / split-K), silu(gate) * up planes (mode 1) or
// (C + bias) [+ resid] (mode 2); split-K partials are reduced in a fixed order
// by the last CTA of each tile.
template <class C, int MODE>
__device__ __forceinline__ void tc_epilogue(const TcArgs& g, const float (&acc)[C::MT][C::NT8][4], unsigned char* smem_raw,
                                            int rows, int row0, int n0, int tid, int wn, int wt, int lane) {
    // stage the [token][n] tile through shared memory
    float* Cs = reinterpret_cast<float*>(smem_raw);
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int j = 0; j < C::NT8; ++j) {
            const int nr = wn * C::MT * 16 + mt * 16 + gq;
            const int tk = wt * C::NT8 * 8 + j * 8 + 2 * tq;
            Cs[tk * C::EPI_LD + nr] = acc[mt][j][0];
            Cs[(tk + 1) * C::EPI_LD + nr] = acc[mt][j][1];
            Cs[tk * C::EPI_LD + nr + 8] = acc[mt][j][2];
            Cs[(tk + 1) * C::EPI_LD + nr + 8] = acc[mt][j][3];
        }
    __syncthreads();
    constexpr int C4 = C::BN / 4;
    if (MODE == 0 || gridDim.z > 1) {
        float* P = g.P + static_cast<std::size_t>(blockIdx.z) * g.p_stride + n0;
        for (int idx = tid; idx < rows * C4; idx += C::NTH) {
            const int tk = idx / C4, c4 = (idx % C4) * 4;
            *reinterpret_cast<float4*>(P + static_cast<std::size_t>(row0 + tk) * g.N + c4) =
                *reinterpret_cast<const float4*>(Cs + tk * C::EPI_LD + c4);
        }
    }
    if (MODE != 0) {
        if (gridDim.z > 1) {
            // split-K fixup: the last CTA of this tile sums the partials in a fixed order
            __shared__ int s_last;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                int* tk = g.tickets + blockIdx.y * gridDim.x + blockIdx.x;
                const int prev = atomicAdd(tk, 1);
                s_last = (prev == static_cast<int>(gridDim.z) - 1);
                if (s_last) *tk = 0;
            }
            __syncthreads();
            if (!s_last) return;
            __threadfence();
            for (int idx = tid; idx < rows * C4; idx += C::NTH) {
                const int tk = idx / C4, c4 = (idx % C4) * 4;
                const float* src = g.P + static_cast<std::size_t>(row0 + tk) * g.N + n0 + c4;
                float4 a = __ldcg(reinterpret_cast<const float4*>(src));
                for (int z = 1; z < static_cast<int>(gridDim.z); ++z) {
                    const float4 b = __ldcg(reinterpret_cast<const float4*>(src + z * g.p_stride));
                    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
                }
                *reinterpret_cast<float4*>(Cs + tk * C::EPI_LD + c4) = a;
            }
            __syncthreads();
        }
        if (MODE == 1) {
            // rows 16j..16j+7 are gate units 8j..8j+7, rows 16j+8..16j+15 the matching up units
            constexpr int UNITS = C::BN / 2;
            for (int idx = tid; idx < rows * UNITS; idx += C::NTH) {
                const int tk = idx / UNITS, ul = idx % UNITS;
                const int gc = (ul >> 3) * 16 + (ul & 7);
                const float gv = Cs[tk * C::EPI_LD + gc];
                const float uv = Cs[tk * C::EPI_LD + gc + 8];
                const float a = gv / (1.0f + expf(-gv)) * uv;
                split_store1(a, g.act + static_cast<std::size_t>(row0 + tk) * INTER + n0 / 2 + ul, ACT_PLANE);
            }
        } else {
            for (int idx = tid; idx < rows * C4; idx += C::NTH) {
                const int tk = idx / C4, c4 = (idx % C4) * 4;
                const std::size_t o = static_cast<std::size_t>(row0 + tk) * g.N + n0 + c4;
                const float4 a = *reinterpret_cast<const float4*>(Cs + tk * C::EPI_LD + c4);
                const float4 b = *reinterpret_cast<const float4*>(g.bias + n0 + c4);
                float4 h;
                h.x = a.x + b.x; h.y = a.y + b.y; h.z = a.z + b.z; h.w = a.w + b.w;
                if (g.resid) {
                    const int rrow = g.resid_rows ? g.resid_rows[row0 + tk] : row0 + tk;
                    const float4 r = *reinterpret_cast<const float4*>(g.resid + static_cast<std::size_t>(rrow) * g.N + n0 + c4);
                    h.x += r.x; h.y += r.y; h.z += r.z; h.w += r.w;
                }
                *reinterpret_cast<float4*>(g.out + o) = h;
            }
        }
    }
}

template <class C, int MODE, int NTERMS>
__global__ void __launch_bounds__(C::NTH) tc_gemm_kernel(TcArgs g) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16* Ws = reinterpret_cast<bf16*>(smem_raw);
    bf16* Xs = reinterpret_cast<bf16*>(smem_raw + C::ST * C::W_STAGE_BYTES);  // [ST][TERMS][BT][LDS]

    int e = 0, row0, rows;
    if (g.tiles) {
        if (static_cast<int>(blockIdx.y) >= *g.num_tiles) return;
        const int4 t = g.tiles[blockIdx.y];
        e = t.x; row0 = t.y; rows = t.z;
    } else {
        row0 = blockIdx.y * C::BT;
        rows = min(C::BT, g.M - row0);
        if (rows <= 0) return;
    }
    const int n0 = blockIdx.x * C::BN;
    const int kbase = blockIdx.z * g.k_chunk;
    const int ktiles = g.k_chunk / C::BK;
    const int KT = g.K >> 6;
    const bf16* Wg = g.W + static_cast<std::size_t>(e) * g.w_stride_e;
    const unsigned char* CWg = C::CW ? g.cw + static_cast<std::size_t>(e) * g.cw_stride_e : nullptr;
    const int tid = threadIdx.x;

    constexpr int CPR = C::BK / 8;
    constexpr int W_CH = C::BN * CPR;
    constexpr int W_IT = (W_CH + C::NTH - 1) / C::NTH;
    constexpr int X_CH = C::BT * CPR;
    constexpr int X_IT = (X_CH + C::NTH - 1) / C::NTH;

    std::size_t w_src[W_IT];
    int w_off[W_IT];
#pragma unroll
    for (int i = 0; i < W_IT; ++i) {
        const int c = min(tid + i * C::NTH, W_CH - 1);
        const int r = c / CPR, kc = (c % CPR) * 8;
        const int n = n0 + r;
        w_src[i] = static_cast<std::size_t>(n >> 6) * KT * 4096 + (n & 63) * 64 + kc;
        w_off[i] = r * C::LDS + kc;
    }
    const bf16* x_src[X_IT];
    int x_off[X_IT];
    bool x_ok[X_IT];
#pragma unroll
    for (int i = 0; i < X_IT; ++i) {
        const int c = tid + i * C::NTH;
        x_ok[i] = false;
        x_src[i] = g.X;
        x_off[i] = 0;
        if (c < X_CH) {
            const int r = c / CPR, kc = (c % CPR) * 8;
            x_off[i] = r * C::LDS + kc;
            if (r < rows) {
                const int arow = g.a_rows ? g.a_rows[row0 + r] : row0 + r;
                x_src[i] = g.X + static_cast<std::size_t>(arow) * g.lda + kbase + kc;
                x_ok[i] = true;
            } else {
#pragma unroll
                for (int s = 0; s < C::ST; ++s)
#pragma unroll
                    for (int p = 0; p < NTERMS; ++p)
                        *reinterpret_cast<uint4*>(Xs + (s * TERMS + p) * C::X_STAGE + x_off[i]) = make_uint4(0, 0, 0, 0);
            }
        }
    }

    auto load_stage = [&](int stage, int kt) {
        const int kabs = kbase + kt * C::BK;
        const std::size_t kofs = static_cast<std::size_t>(kabs >> 6) * 4096 + (kabs & 63);
        if constexpr (C::CW) {
            unsigned char* wsb = smem_raw + stage * C::W_STAGE_BYTES;
            const unsigned char* src = CWg + (static_cast<std::size_t>(n0 >> 4) * KT + (kabs >> 6)) * CW_CHUNK;
            constexpr int Q = CW_CHUNK / 16, NQ = (C::BN / 16) * Q;
#pragma unroll
            for (int i = 0; i < (NQ + C::NTH - 1) / C::NTH; ++i) {
                const int idx = tid + i * C::NTH;
                if ((NQ % C::NTH) == 0 || idx < NQ) {
                    const int j = idx / Q, q = idx - j * Q;
                    cp_async16(wsb + j * CW_CHUNK + q * 16, src + static_cast<std::size_t>(j) * KT * CW_CHUNK + q * 16);
                }
            }
        } else {
            (void)kofs;
            bf16* ws = Ws + stage * C::W_STAGE;
#pragma unroll
            for (int i = 0; i < W_IT; ++i) {
                if ((W_CH % C::NTH) == 0 || tid + i * C::NTH < W_CH) cp_async16(ws + w_off[i], Wg + w_src[i] + kofs);
            }
        }
        const int koff = kt * C::BK;
#pragma unroll
        for (int i = 0; i < X_IT; ++i) {
            if (x_ok[i]) {
#pragma unroll
                for (int p = 0; p < NTERMS; ++p)
                    cp_async16(Xs + (stage * TERMS + p) * C::X_STAGE + x_off[i], x_src[i] + p * g.x_plane + koff);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < ktiles) load_stage(s, s);
        cp_async_commit();
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int wn = warp % C::WN, wt = warp / C::WN;
    // number of 8-token MMA tiles of this warp that contain valid rows; the rest
    // are skipped so that tall tiles cost no padding work
    const int n8v = max(0, min(C::NT8, (rows - wt * C::NT8 * 8 + 7) / 8));
    float acc[C::MT][C::NT8][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < C::NT8; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

    // One pipeline stage of MMAs. CHECK skips 8-token tiles without valid rows
    // (only needed for partially filled row tiles).
    auto compute_stage = [&](auto check_tag, const bf16* ws, const bf16* xs, float (&tmp)[C::MT][C::NT8][4], int kt) {
        constexpr bool CHECK = decltype(check_tag)::value;
        (void)CHECK;
        unsigned af[C::CW ? 4 : 1][4];
        (void)af;
        if constexpr (C::CW) {
            const unsigned char* ch = reinterpret_cast<const unsigned char*>(ws) + wn * CW_CHUNK;
            if (__any_sync(0xffffffffu, cw_decode(ch, lane, af))) {
                const std::size_t ci = static_cast<std::size_t>(e) * g.desc_stride_e +
                                       static_cast<std::size_t>((n0 >> 4) + wn) * KT + (kbase >> 6) + kt;
                cw_patch(af, __ldg(g.cw_desc + ci), g.cw_exc, lane);
            }
        }
#pragma unroll
        for (int ks = 0; ks < C::BK / 16; ++ks) {
            unsigned a[C::MT][4];
            if constexpr (C::CW) {
#pragma unroll
                for (int q = 0; q < 4; ++q) a[0][q] = af[ks][q];
            } else {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    const int row = wn * C::MT * 16 + mt * 16 + (lane & 15);
                    ldsm_x4(a[mt], ws + row * C::LDS + ks * 16 + (lane >> 4) * 8);
                }
            }
            if constexpr (C::NT8 >= 2) {
#pragma unroll
                for (int j = 0; j < C::NT8; j += 2) {
                    if (CHECK && j >= n8v) break;
                    const int tok = wt * C::NT8 * 8 + (j + (lane >> 4)) * 8 + (lane & 7);
                    const int col = ks * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                    for (int p = 0; p < NTERMS; ++p) {
                        unsigned b[4];
                        ldsm_x4(b, xs + p * C::X_STAGE + tok * C::LDS + col);
#pragma unroll
                        for (int mt = 0; mt < C::MT; ++mt) {
                            mma_bf16(tmp[mt][j], a[mt], b[0], b[1]);
                            if (!CHECK || j + 1 < n8v) mma_bf16(tmp[mt][j + 1], a[mt], b[2], b[3]);
                        }
                    }
                }
            } else {
                const int tok = wt * 8 + (lane & 7);
                const int col = ks * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int p = 0; p < NTERMS; ++p) {
                    unsigned b[2];
                    ldsm_x2(b, xs + p * C::X_STAGE + tok * C::LDS + col);
#pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt) mma_bf16(tmp[mt][0], a[mt], b[0], b[1]);
                }
            }
        }
    };
    const bool full = n8v == C::NT8;
    for (int kt = 0; kt < ktiles; ++kt) {
        cp_async_wait<C::ST - 2>();
        __syncthreads();
        {
            const int nk = kt + C::ST - 1;
            if (nk < ktiles) load_stage(nk % C::ST, nk);
            cp_async_commit();
        }
        if (n8v == 0) continue;
        const int st = kt % C::ST;
        const bf16* ws = C::CW ? reinterpret_cast<const bf16*>(smem_raw + st * C::W_STAGE_BYTES) : Ws + st * C::W_STAGE;
        const bf16* xs = Xs + st * TERMS * C::X_STAGE;
        // Tensor-core accumulation truncates; accumulate each stage in a fresh
        // register tile and fold it into acc with round-to-nearest FP32 adds.
        float tmp[C::MT][C::NT8][4];
#pragma unroll
        for (int i = 0; i < C::MT; ++i)
#pragma unroll
            for (int j = 0; j < C::NT8; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) tmp[i][j][q] = 0.f;
        if (full) compute_stage(std::false_type{}, ws, xs, tmp, kt);
        else compute_stage(std::true_type{}, ws, xs, tmp, kt);
#pragma unroll
        for (int i = 0; i < C::MT; ++i)
#pragma unroll
            for (int j = 0; j < C::NT8; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][j][q] = __fadd_rn(acc[i][j][q], tmp[i][j][q]);
    }
    cp_async_wait<0>();
    __syncthreads();
    tc_epilogue<C, MODE>(g, acc, smem_raw, rows, row0, n0, tid, wn, wt, lane);
}

template <class C, int MODE, int NTERMS>
__global__ void __launch_bounds__(C::NTH) cwr_gemm_kernel(TcArgs g) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int e = 0, row0, rows;
    if (g.tiles) {
        if (static_cast<int>(blockIdx.y) >= *g.num_tiles) return;
        const int4 t = g.tiles[blockIdx.y];
        e = t.x; row0 = t.y; rows = t.z;
    } else {
        row0 = blockIdx.y * C::BT;
        rows = min(C::BT, g.M - row0);
        if (rows <= 0) return;
    }
    const int n0 = blockIdx.x * C::BN;
    const int kbase = blockIdx.z * g.k_chunk;
    const int KC = g.k_chunk >> 6;
    const int KT = g.K >> 6;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int LDX = g.k_chunk + 8;
    bf16* Xs = reinterpret_cast<bf16*>(smem_raw);  // [NTERMS][BT][LDX]

    // weight stream of this warp's 16-row block: chunks kbase/64 .. + KC
    const int gq = lane >> 2;
    const unsigned char* wp = g.cw + static_cast<std::size_t>(e) * g.cw_stride_e +
                              (static_cast<std::size_t>((n0 >> 4) + warp) * KT + (kbase >> 6)) * CW_CHUNK;
    uint4 rc[C::D], rs0[C::D], rs1[C::D];
    unsigned rb0[C::D], rb1[C::D];
    auto issue = [&](int slot, int kt) {
        const unsigned char* ch = wp + static_cast<std::size_t>(kt) * CW_CHUNK;
        rc[slot] = __ldcs(reinterpret_cast<const uint4*>(ch + lane * 16));
        rs0[slot] = __ldcs(reinterpret_cast<const uint4*>(ch + 512 + lane * 32));
        rs1[slot] = __ldcs(reinterpret_cast<const uint4*>(ch + 512 + lane * 32 + 16));
        rb0[slot] = __ldcs(ch + 1536 + gq);
        rb1[slot] = __ldcs(ch + 1536 + gq + 8);
    };
#pragma unroll
    for (int u = 0; u < C::D; ++u)
        if (u < KC) issue(u, u);

    // stage the X slice
    const int cpr = g.k_chunk >> 3;
    for (int idx = tid; idx < C::BT * cpr; idx += C::NTH) {
        const int r = idx / cpr, kc = (idx - r * cpr) * 8;
        if (r < rows) {
            const int arow = g.a_rows ? g.a_rows[row0 + r] : row0 + r;
            const bf16* src = g.X + static_cast<std::size_t>(arow) * g.lda + kbase + kc;
#pragma unroll
            for (int p = 0; p < NTERMS; ++p) cp_async16(Xs + (p * C::BT + r) * LDX + kc, src + p * g.x_plane);
        } else {
#pragma unroll
            for (int p = 0; p < NTERMS; ++p) *reinterpret_cast<uint4*>(Xs + (p * C::BT + r) * LDX + kc) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int n8v = (rows + 7) / 8;
    float acc[1][C::NT8][4];
#pragma unroll
    for (int j = 0; j < C::NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[0][j][q] = 0.f;

    for (int kt0 = 0; kt0 < KC; kt0 += C::D) {
#pragma unroll
        for (int u = 0; u < C::D; ++u) {
            const int kt = kt0 + u;
            if (kt >= KC) break;
            unsigned af[4][4];
            const bool esc = cw_decode_regs(rc[u], rs0[u], rs1[u], rb0[u], rb1[u], af);
            if (kt + C::D < KC) issue(u, kt + C::D);
            if (__any_sync(0xffffffffu, esc)) {
                const std::size_t ci = static_cast<std::size_t>(e) * g.desc_stride_e +
                                       static_cast<std::size_t>((n0 >> 4) + warp) * KT + (kbase >> 6) + kt;
                cw_patch(af, __ldg(g.cw_desc + ci), g.cw_exc, lane);
            }
            float tmp[C::NT8][4];
#pragma unroll
            for (int j = 0; j < C::NT8; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) tmp[j][q] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = kt * 64 + ks * 16 + ((lane >> 3) & 1) * 8;
                if constexpr (C::NT8 >= 2) {
#pragma unroll
                    for (int j = 0; j < C::NT8; j += 2) {
                        if (j >= n8v) break;
                        const int tok = (j + (lane >> 4)) * 8 + (lane & 7);
#pragma unroll
                        for (int p = 0; p < NTERMS; ++p) {
                            unsigned b[4];
                            ldsm_x4(b, Xs + (p * C::BT + tok) * LDX + col);
                            mma_bf16(tmp[j], af[ks], b[0], b[1]);
                            if (j + 1 < n8v) mma_bf16(tmp[j + 1], af[ks], b[2], b[3]);
                        }
                    }
                } else {
                    const int tok = lane & 7;
#pragma unroll
                    for (int p = 0; p < NTERMS; ++p) {
                        unsigned b[2];
                        ldsm_x2(b, Xs + (p * C::BT + tok) * LDX + col);
                        mma_bf16(tmp[0], af[ks], b[0], b[1]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < C::NT8; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[0][j][q] = __fadd_rn(acc[0][j][q], tmp[j][q]);
        }
    }
    __syncthreads();  // the epilogue reuses the X slice's shared memory
    tc_epilogue<C, MODE>(g, acc, smem_raw, rows, row0, n0, tid, warp, 0, lane);
}

// Tile configurations: name, <WN, WT, MT, NT8, BK, ST>  (block = (WN*MT*16) weight rows x (WT*NT8*8) tokens)
// Last field: weight source (0 BF16 tiles, 1 compressed chunks via shared
// memory, 2 compressed chunks streamed into registers with ST chunks in flight).
#define TC_CONFIGS(X)                     \
    X(A8, 4, 1, 1, 1, 64, 4, 0)      /* 64 x 8            */ \
    X(A16, 4, 1, 1, 2, 64, 3, 0)     /* 64 x 16           */ \
    X(A32, 4, 1, 1, 4, 64, 3, 0)     /* 64 x 32           */ \
    X(A64, 4, 1, 1, 8, 32, 3, 0)     /* 64 x 64           */ \
    X(C64, 2, 2, 2, 4, 32, 3, 0)     /* 64 x 64           */ \
    X(B16, 8, 1, 1, 2, 64, 3, 0)     /* 128 x 16, 8 warps */ \
    X(B32, 8, 1, 1, 4, 64, 3, 0)     /* 128 x 32, 8 warps */ \
    X(B64, 8, 1, 1, 8, 32, 3, 0)     /* 128 x 64, 8 warps */ \
    X(W64, 4, 2, 2, 4, 32, 3, 0)     /* 128 x 64          */ \
    X(W128, 4, 2, 2, 8, 32, 3, 0)    /* 128 x 128         */ \
    X(A8c, 4, 1, 1, 1, 64, 3, 1)         /* 64 x 8            */ \
    X(A8c2, 4, 1, 1, 1, 64, 2, 1)        /* 64 x 8            */ \
    X(A16c, 4, 1, 1, 2, 64, 3, 1)        /* 64 x 16           */ \
    X(A16c2, 4, 1, 1, 2, 64, 2, 1)       /* 64 x 16           */ \
    X(B8c2, 8, 1, 1, 1, 64, 2, 1)        /* 128 x 8, 8 warps  */ \
    X(A32k, 4, 1, 1, 4, 32, 3, 0)    /* 64 x 32           */ \
    X(A48k, 4, 1, 1, 6, 32, 3, 0)    /* 64 x 48           */ \
    X(A64s2, 4, 1, 1, 8, 32, 2, 0)   /* 64 x 64           */ \
    X(C64s2, 2, 2, 2, 4, 32, 2, 0)   /* 64 x 64           */ \
    X(A32c2, 4, 1, 1, 4, 64, 2, 1)       /* 64 x 32           */ \
    X(A48c2, 4, 1, 1, 6, 64, 2, 1)       /* 64 x 48           */ \
    X(A64c2, 4, 1, 1, 8, 64, 2, 1)       /* 64 x 64           */ \
    X(B32c2, 8, 1, 1, 4, 64, 2, 1)       /* 128 x 32, 8 warps */ \
    X(B64c2, 8, 1, 1, 8, 64, 2, 1)       /* 128 x 64, 8 warps */ \
    X(R8d2, 4, 1, 1, 1, 64, 2, 2)        /* 64 x 8, 2 chunks in flight per warp */ \
    X(R8d3, 4, 1, 1, 1, 64, 3, 2)        /* 64 x 8            */ \
    X(R8d4, 4, 1, 1, 1, 64, 4, 2)        /* 64 x 8            */ \
    X(R16d3, 4, 1, 1, 2, 64, 3, 2)       /* 64 x 16           */ \
    X(RB8d3, 8, 1, 1, 1, 64, 3, 2)       /* 128 x 8, 8 warps  */ \
    X(RB16d3, 8, 1, 1, 2, 64, 3, 2)      /* 128 x 16, 8 warps */ \
    X(G64s2, 4, 2, 2, 4, 32, 2, 0)       /* 128 x 64, 8 warps */ \
    X(G64s3, 4, 2, 2, 4, 32, 3, 0)       /* 128 x 64, 8 warps */ \
    X(G128s2, 4, 2, 2, 8, 32, 2, 0)      /* 128 x 128, 8 warps */ \
    X(H64s2, 8, 1, 2, 8, 32, 2, 0)       /* 256 x 64, 8 warps */
template <int WN, int WT, int MT, int NT8, int BK, int ST, int WM>
using TcSel = std::conditional_t<WM == 2, Tr<WN, NT8, ST>, Tc<WN, WT, MT, NT8, BK, ST, WM == 1>>;
#define TC_DECL(name, a, b, c, d, e, f, g) using Tc##name = TcSel<a, b, c, d, e, f, g>;
TC_CONFIGS(TC_DECL)
#undef TC_DECL

// ---------------------------------------------------------------------------
// Row kernels (one block of 256 threads per 4096-wide row)
// ---------------------------------------------------------------------------
constexpr int RT = 256;
constexpr int RV = HID / (RT * 4);  // float4 per thread = 4

// Layer norm of a register-resident row (result returned in v), written as bf16 planes.
__device__ __forceinline__ void layer_norm_row(float4 (&v)[RV], const float* __restrict__ w,
                                               const float* __restrict__ b, bf16* __restrict__ out, float* red) {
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
        v[i] = o;
        split_store4(o, out + c, XN_PLANE);
    }
}

__global__ void __launch_bounds__(RT) embed_ln_kernel(const Plan* __restrict__ plan, const float* __restrict__ E,
                                                      const float* __restrict__ w, const float* __restrict__ b,
                                                      float* __restrict__ X, bf16* __restrict__ XN) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x;
    const float* src = E + static_cast<std::size_t>(plan->tok_id[t]) * HID;
    const std::size_t o = static_cast<std::size_t>(t) * HID;
    float4 v[RV];
#pragma unroll
    for (int i = 0; i < RV; ++i) {
        const int c = (threadIdx.x + i * RT) * 4;
        v[i] = *reinterpret_cast<const float4*>(src + c);
        *reinterpret_cast<float4*>(X + o + c) = v[i];
    }
    layer_norm_row(v, w, b, XN + o, red);
}

// hn = LN(h) and router logits. Grid (T, 4): block (t, q) recomputes the
// (deterministic) layer norm of row t and produces the logits of experts
// 4q..4q+3; block (t, 0) also writes the BF16 planes of hn. The last block to
// finish routes every token and groups the assignments by expert.
template <int EPB>
__global__ void __launch_bounds__(RT) ln_route_kernel(
    const float* __restrict__ H, const float* __restrict__ lw, const float* __restrict__ lb,
    const float* __restrict__ gate, bf16* __restrict__ HN, float* __restrict__ logits, int2* __restrict__ exp_ids,
    int* __restrict__ counter, int bt, int* __restrict__ assign_tok, int* __restrict__ tok_rows,
    int4* __restrict__ tiles, int* __restrict__ num_tiles, int* __restrict__ count_log) {
    __shared__ float red[RT / 32];
    __shared__ float rl[RT / 32][4];
    __shared__ int s_last;
    __shared__ int cnt[NEXP];
    __shared__ int off[NEXP + 1];
    __shared__ int2 s_ids[T_MAX];
    const int t = blockIdx.x, q = blockIdx.y;
    const int T = gridDim.x;
    const std::size_t o = static_cast<std::size_t>(t) * HID;
    // router weights do not depend on this layer's activations: load them first
    float4 gw[EPB][RV];
#pragma unroll
    for (int e = 0; e < EPB; ++e)
#pragma unroll
        for (int i = 0; i < RV; ++i)
            gw[e][i] = __ldg(reinterpret_cast<const float4*>(gate + static_cast<std::size_t>(EPB * q + e) * HID + (threadIdx.x + i * RT) * 4));
    float4 v[RV];
#pragma unroll
    for (int i = 0; i < RV; ++i) v[i] = *reinterpret_cast<const float4*>(H + o + (threadIdx.x + i * RT) * 4);
    {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < RV; ++i) s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
        const float mean = block_sum<RT>(s, red) / static_cast<float>(HID);
        float qq = 0.f;
#pragma unroll
        for (int i = 0; i < RV; ++i) {
            const float a = v[i].x - mean, b = v[i].y - mean, c = v[i].z - mean, d = v[i].w - mean;
            qq += (a * a + b * b) + (c * c + d * d);
        }
        const float var = block_sum<RT>(qq, red) / static_cast<float>(HID);
        const float inv = 1.0f / sqrtf(var + mc26::NORM_EPS);
#pragma unroll
        for (int i = 0; i < RV; ++i) {
            const int c = (threadIdx.x + i * RT) * 4;
            const float4 ww = *reinterpret_cast<const float4*>(lw + c);
            const float4 bb = *reinterpret_cast<const float4*>(lb + c);
            float4 y;
            y.x = (v[i].x - mean) * inv * ww.x + bb.x;
            y.y = (v[i].y - mean) * inv * ww.y + bb.y;
            y.z = (v[i].z - mean) * inv * ww.z + bb.z;
            y.w = (v[i].w - mean) * inv * ww.w + bb.w;
            v[i] = y;
            if (q == 0) split_store4(y, HN + o + c, XN_PLANE);
        }
    }
    float a[EPB];
#pragma unroll
    for (int e = 0; e < EPB; ++e) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < RV; ++i)
            s += v[i].x * gw[e][i].x + v[i].y * gw[e][i].y + v[i].z * gw[e][i].z + v[i].w * gw[e][i].w;
        a[e] = s;
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Lane reduction: an xor butterfly over bits 16, 8, 4, 2, 1 (with 4 experts
    // the first two stages also distribute the experts over lanes); both forms
    // add the same pairs in the same tree.
    if constexpr (EPB == 1) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a[0] += __shfl_xor_sync(0xffffffffu, a[0], o);
        if (lane == 0) rl[w][0] = a[0];
        __syncthreads();
        if (threadIdx.x == 0) {
            float score = 0.f;
#pragma unroll
            for (int k = 0; k < RT / 32; ++k) score += rl[k][0];
            logits[t * NEXP + q] = score;
        }
    } else {
#pragma unroll
    for (int half = 2, bit = 16; half >= 1; half >>= 1, bit >>= 1) {
        const bool up = (lane & bit) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float send = up ? a[i] : a[i + half];
            const float keep = up ? a[i + half] : a[i];
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, bit);
        }
    }
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 4);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
    if ((lane & 7) == 0) rl[w][lane >> 3] = a[0];
    __syncthreads();
    if (threadIdx.x < 4) {
        float score = 0.f;
#pragma unroll
        for (int k = 0; k < RT / 32; ++k) score += rl[k][threadIdx.x];
        logits[t * NEXP + 4 * q + threadIdx.x] = score;
    }
    }
    if (threadIdx.x == 0) {
        __threadfence();
        const int prev = atomicAdd(counter, 1);
        s_last = (prev == static_cast<int>(gridDim.y) * T - 1);
        if (s_last) *counter = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // routing (exact replica of the reference rule): the 16 lanes of a half-warp
    // quantize one score each (a division apiece, so this is spread out), then
    // every lane gathers them and lane 0 of the half-warp scans in expert order
    // (for many tokens one thread per token is already parallel enough)
    const bool split = T <= 2 * (RT / 16);
    for (int tt0 = 0; tt0 < T; tt0 += split ? RT / 16 : RT) {
        const int tt = tt0 + (split ? (threadIdx.x >> 4) : threadIdx.x);
        float sc[NEXP];
        auto quant = [&](int e) {
            const float score = __ldcg(&logits[tt * NEXP + e]);
            const float rounded = floorf(fabsf(score) / mc26::ROUTER_SCORE_QUANTUM + 0.5f) * mc26::ROUTER_SCORE_QUANTUM;
            return score < 0.0f ? -rounded : rounded;
        };
        if (split) {
            const float qv = tt < T ? quant(threadIdx.x & 15) : 0.f;
#pragma unroll
            for (int e = 0; e < NEXP; ++e) sc[e] = __shfl_sync(0xffffffffu, qv, (lane & 16) + e);
            if ((threadIdx.x & 15) != 0) continue;
        } else {
            if (tt >= T) continue;
#pragma unroll
            for (int e = 0; e < NEXP; ++e) sc[e] = quant(e);
        }
        if (tt >= T) continue;
        int first = -1;
        float bv = -INFINITY;
#pragma unroll
        for (int e = 0; e < NEXP; ++e)
            if (first < 0 || sc[e] > bv + mc26::ROUTER_TIE_EPS) { first = e; bv = sc[e]; }
        int second = -1;
        bv = -INFINITY;
#pragma unroll
        for (int e = 0; e < NEXP; ++e) {
            if (e == first) continue;
            if (second < 0 || sc[e] > bv + mc26::ROUTER_TIE_EPS) { second = e; bv = sc[e]; }
        }
        s_ids[tt] = make_int2(first, second);
        exp_ids[tt] = make_int2(first, second);
    }
    __syncthreads();

    // grouping: warp w handles experts w and w + 8
    for (int ee = 0; ee < 2; ++ee) {
        const int e = w + ee * 8;
        int c = 0;
        for (int base = 0; base < T; base += 32) {
            const int tt = base + lane;
            bool pred = false;
            if (tt < T) { const int2 id = s_ids[tt]; pred = (id.x == e) || (id.y == e); }
            c += __popc(__ballot_sync(0xffffffffu, pred));
        }
        if (lane == 0) cnt[e] = c;
    }
    __syncthreads();
    if (w == 0) {  // offsets and tile list (expert order) via inclusive scans over lanes 0..15
        const int c = lane < NEXP ? cnt[lane] : 0;
        const int nt = (c + bt - 1) / bt;
        int sc_c = c, sc_t = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, sc_c, o), z = __shfl_up_sync(0xffffffffu, sc_t, o);
            if (lane >= o) { sc_c += y; sc_t += z; }
        }
        if (lane < NEXP) {
            const int oo = sc_c - c, tb = sc_t - nt;
            off[lane] = oo;
            for (int k = 0; k < nt; ++k) tiles[tb + k] = make_int4(lane, oo + k * bt, min(bt, c - k * bt), 0);
            if (count_log) count_log[lane] = c;
        }
        if (lane == NEXP - 1) { off[NEXP] = sc_c; *num_tiles = sc_t; }
    }
    __syncthreads();
    for (int ee = 0; ee < 2; ++ee) {
        const int e = w + ee * 8;
        int running = off[e];
        for (int base = 0; base < T; base += 32) {
            const int tt = base + lane;
            bool pred = false;
            int which = 0;
            if (tt < T) {
                const int2 id = s_ids[tt];
                pred = (id.x == e) || (id.y == e);
                which = (id.x == e) ? 0 : 1;
            }
            const unsigned mask = __ballot_sync(0xffffffffu, pred);
            if (pred) {
                const int row = running + __popc(mask & ((1u << lane) - 1u));
                assign_tok[row] = tt;
                tok_rows[2 * tt + which] = row;
            }
            running += __popc(mask);
        }
    }
}

// x = (0.5*e0 + 0.5*e1) + h ; xn = LN(x) with the next layer's input norm (or the final norm)
__global__ void __launch_bounds__(RT) moe_epilogue_ln_kernel(const float* __restrict__ P, int S, long long ps,
                                                             const int2* __restrict__ tok_rows,
                                                             const float* __restrict__ H,
                                                             const float* __restrict__ lw, const float* __restrict__ lb,
                                                             float* __restrict__ X, bf16* __restrict__ XN) {
    __shared__ float red[RT / 32];
    const int t = blockIdx.x;
    const int2 rr = tok_rows[t];
    const std::size_t o = static_cast<std::size_t>(t) * HID;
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
        const float4 h = *reinterpret_cast<const float4*>(H + o + c);
        float4 r;
        r.x = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.x), __fmul_rn(0.5f, b.x)), h.x);
        r.y = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.y), __fmul_rn(0.5f, b.y)), h.y);
        r.z = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.z), __fmul_rn(0.5f, b.z)), h.z);
        r.w = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, a.w), __fmul_rn(0.5f, b.w)), h.w);
        v[i] = r;
        *reinterpret_cast<float4*>(X + o + c) = r;
    }
    layer_norm_row(v, lw, lb, XN + o, red);
}

// ---------------------------------------------------------------------------
// Causal attention. One block per (work item, kv head); a work item is a chunk
// of up to QC new tokens of one sequence (see Plan::item). The block gathers
// K/V for positions [0, last query]: cached ones from the KV cache, new ones
// from the QKV projection (bias already added) with RoPE applied to K, and
// appends the K/V of its own chunk to the cache. Warp h handles q head
// 4*g + h for every query of the chunk.
// ---------------------------------------------------------------------------
constexpr int AT = 128;
// padded K rows (16-byte aligned): lane-per-key 128-bit reads are conflict free,
// since a 128-bit shared load is served in quarter-warp phases
constexpr int KPAD = HDIM + 4;
__device__ __forceinline__ float4 rope_rotate(const float4 x, const float4 xp, const float2* __restrict__ cs, bool first_half) {
    const float2 c0 = cs[0], c1 = cs[1], c2 = cs[2], c3 = cs[3];
    float4 r;
    if (first_half) {
        r.x = x.x * c0.x - xp.x * c0.y; r.y = x.y * c1.x - xp.y * c1.y;
        r.z = x.z * c2.x - xp.z * c2.y; r.w = x.w * c3.x - xp.w * c3.y;
    } else {
        r.x = x.x * c0.x + xp.x * c0.y; r.y = x.y * c1.x + xp.y * c1.y;
        r.z = x.z * c2.x + xp.z * c2.y; r.w = x.w * c3.x + xp.w * c3.y;
    }
    return r;
}

__global__ void __launch_bounds__(AT) attention_kernel(const float* __restrict__ QKV, const Plan* __restrict__ plan,
                                                       const float2* __restrict__ rope, float* __restrict__ kc,
                                                       float* __restrict__ vc, int layer, bf16* __restrict__ AO,
                                                       int item_base, int compact) {
    __shared__ __align__(16) float Ks[MAX_POS][KPAD];
    __shared__ __align__(16) float Vs[MAX_POS][HDIM];
    __shared__ __align__(16) float qs[AT / 32][HDIM];
    const int4 item = plan->item[item_base + blockIdx.x];    // (seq, q_begin, q_count, first written query)
    const int4 isd = plan->item_sd[item_base + blockIdx.x];  // (slot, tok_begin, pos_begin, -)
    const int slot = isd.x, tok_begin = isd.y, pos_begin = isd.z;
    const int g = blockIdx.y;
    const int q0 = item.y, qn = item.z;
    const int npos = pos_begin + q0 + qn;  // keys needed: [0, npos)
    const std::size_t base = (static_cast<std::size_t>(slot) * NLAYER + layer) * MAX_POS * KVDIM + g * HDIM;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = g * 4 + w;

    // Issue every global load of the prologue before using any of them: cached
    // K/V rows, the K/V projections of new positions (first NEW_IT * AT / 32
    // of them) and this warp's first query.
    constexpr int LD_IT = (MAX_POS * 32 + AT - 1) / AT;
    constexpr int NEW_IT = 2;
    const int ncache = pos_begin * 32, nall = npos * 32;
    float4 kb[LD_IT], vb[LD_IT];
#pragma unroll
    for (int it = 0; it < LD_IT; ++it) {
        const int idx = threadIdx.x + it * AT;
        if (idx < ncache) {
            const int pp = idx >> 5, c = (idx & 31) * 4;
            kb[it] = *reinterpret_cast<const float4*>(kc + base + pp * KVDIM + c);
            vb[it] = *reinterpret_cast<const float4*>(vc + base + pp * KVDIM + c);
        }
    }
    float4 nx[NEW_IT], nxp[NEW_IT], nv[NEW_IT];
#pragma unroll
    for (int it = 0; it < NEW_IT; ++it) {
        const int idx = ncache + threadIdx.x + it * AT;
        if (idx < nall) {
            const int pp = idx >> 5, c = (idx & 31) * 4;
            const float* row = QKV + static_cast<std::size_t>(tok_begin + pp - pos_begin) * QKVDIM;
            nx[it] = *reinterpret_cast<const float4*>(row + QDIM + g * HDIM + c);
            nxp[it] = *reinterpret_cast<const float4*>(row + QDIM + g * HDIM + (c ^ 64));
            nv[it] = *reinterpret_cast<const float4*>(row + QDIM + KVDIM + g * HDIM + c);
        }
    }
    float4 qx, qxp;
    {
        const float* row = QKV + static_cast<std::size_t>(tok_begin + q0) * QKVDIM + h * HDIM;
        qx = *reinterpret_cast<const float4*>(row + lane * 4);
        qxp = *reinterpret_cast<const float4*>(row + ((lane * 4) ^ 64));
    }

    auto put_new = [&](int idx, float4 x, float4 xp, float4 v4) {
        const int pp = idx >> 5, c = (idx & 31) * 4;
        const float4 k4 = rope_rotate(x, xp, rope + pp * 64 + (c & 63), c < 64);
        if (pp >= pos_begin + item.w) {  // this item owns the cache write
            *reinterpret_cast<float4*>(kc + base + pp * KVDIM + c) = k4;
            *reinterpret_cast<float4*>(vc + base + pp * KVDIM + c) = v4;
        }
        *reinterpret_cast<float4*>(&Ks[pp][c]) = k4;
        *reinterpret_cast<float4*>(&Vs[pp][c]) = v4;
    };
#pragma unroll
    for (int it = 0; it < LD_IT; ++it) {
        const int idx = threadIdx.x + it * AT;
        if (idx < ncache) {
            const int pp = idx >> 5, c = (idx & 31) * 4;
            *reinterpret_cast<float4*>(&Ks[pp][c]) = kb[it];
            *reinterpret_cast<float4*>(&Vs[pp][c]) = vb[it];
        }
    }
#pragma unroll
    for (int it = 0; it < NEW_IT; ++it) {
        const int idx = ncache + threadIdx.x + it * AT;
        if (idx < nall) put_new(idx, nx[it], nxp[it], nv[it]);
    }
    for (int idx = ncache + NEW_IT * AT + threadIdx.x; idx < nall; idx += AT) {  // long prefill chunks
        const int pp = idx >> 5, c = (idx & 31) * 4;
        const float* row = QKV + static_cast<std::size_t>(tok_begin + pp - pos_begin) * QKVDIM;
        put_new(idx, *reinterpret_cast<const float4*>(row + QDIM + g * HDIM + c),
                *reinterpret_cast<const float4*>(row + QDIM + g * HDIM + (c ^ 64)),
                *reinterpret_cast<const float4*>(row + QDIM + KVDIM + g * HDIM + c));
    }
    __syncthreads();
    const float scale = sqrtf(static_cast<float>(HDIM));
    for (int qi = q0; qi < q0 + qn; ++qi) {
        const int t = tok_begin + qi;
        const int pos = pos_begin + qi;
        const int nk = pos + 1;
        if (qi > q0) {
            const float* row = QKV + static_cast<std::size_t>(t) * QKVDIM + h * HDIM;
            qx = *reinterpret_cast<const float4*>(row + lane * 4);
            qxp = *reinterpret_cast<const float4*>(row + ((lane * 4) ^ 64));
        }
        *reinterpret_cast<float4*>(&qs[w][lane * 4]) = rope_rotate(qx, qxp, rope + pos * 64 + ((lane * 4) & 63), lane < 16);
        __syncwarp();
        float sc0 = -INFINITY, sc1 = -INFINITY;
        {
            const int r0 = min(lane, nk - 1), r1 = min(lane + 32, nk - 1);
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
            // a0 sums the even dimensions in order, a1 the odd ones (128-bit loads)
            if (nk > 32) {
#pragma unroll 4
                for (int d = 0; d < HDIM; d += 4) {
                    const float4 qv = *reinterpret_cast<const float4*>(&qs[w][d]);
                    const float4 k0 = *reinterpret_cast<const float4*>(&Ks[r0][d]);
                    const float4 k1 = *reinterpret_cast<const float4*>(&Ks[r1][d]);
                    a0 += qv.x * k0.x; a1 += qv.y * k0.y; b0 += qv.x * k1.x; b1 += qv.y * k1.y;
                    a0 += qv.z * k0.z; a1 += qv.w * k0.w; b0 += qv.z * k1.z; b1 += qv.w * k1.w;
                }
            } else {  // at most 32 keys: one key per lane (same summation order as above)
#pragma unroll 4
                for (int d = 0; d < HDIM; d += 4) {
                    const float4 qv = *reinterpret_cast<const float4*>(&qs[w][d]);
                    const float4 k0 = *reinterpret_cast<const float4*>(&Ks[r0][d]);
                    a0 += qv.x * k0.x; a1 += qv.y * k0.y;
                    a0 += qv.z * k0.z; a1 += qv.w * k0.w;
                }
            }
            if (lane < nk) sc0 = (a0 + a1) / scale;
            if (lane + 32 < nk) sc1 = (b0 + b1) / scale;
        }
        const float m = warp_max(fmaxf(sc0, sc1));
        const float p0 = lane < nk ? expf(sc0 - m) : 0.f;
        const float p1 = lane + 32 < nk ? expf(sc1 - m) : 0.f;
        const float den = warp_sum(p0 + p1);
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        // normalize once per lane: the same quotients as dividing inside the
        // loop, but without a division (and its slow-path branch) per key
        const float n0 = p0 / den, n1 = p1 / den;
        auto pv = [&](int j) {
            const float pj = __shfl_sync(0xffffffffu, j < 32 ? n0 : n1, j & 31);
            const float4 v = *reinterpret_cast<const float4*>(&Vs[j][lane * 4]);
            o.x += pj * v.x; o.y += pj * v.y; o.z += pj * v.z; o.w += pj * v.w;
        };
        int j = 0;
        for (; j + 4 <= nk; j += 4) {  // same accumulation order as one key at a time
            pv(j); pv(j + 1); pv(j + 2); pv(j + 3);
        }
        for (; j < nk; ++j) pv(j);
        const int orow = compact ? item.x : t;  // compact: one output row per sequence
        split_store4(o, AO + static_cast<std::size_t>(orow) * QDIM + h * HDIM + lane * 4, AO_PLANE);
        __syncwarp();
    }
}

// Copies KV positions [0, npos) of every layer from slot src to slot dst
// (block (layer, 0) the K cache, block (layer, 1) the V cache).
__global__ void __launch_bounds__(256) copy_kv_kernel(float* __restrict__ kc, float* __restrict__ vc, int src, int dst,
                                                      int npos) {
    float* c = blockIdx.y == 0 ? kc : vc;
    const std::size_t lay = static_cast<std::size_t>(blockIdx.x) * MAX_POS * KVDIM;
    const float4* s = reinterpret_cast<const float4*>(c + static_cast<std::size_t>(src) * NLAYER * MAX_POS * KVDIM + lay);
    float4* d = reinterpret_cast<float4*>(c + static_cast<std::size_t>(dst) * NLAYER * MAX_POS * KVDIM + lay);
    for (int i = threadIdx.x; i < npos * (KVDIM / 4); i += 256) d[i] = s[i];
}

// logits = sum_s P + bias -> device copy + mapped host destination
__global__ void __launch_bounds__(256) lm_epilogue_kernel(const float* __restrict__ P, int S, long long ps,
                                                          const float* __restrict__ bias,
                                                          float* __restrict__ logits) {
    const int r = blockIdx.y;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= VOCAB) return;
    const float* p = P + static_cast<std::size_t>(r) * VOCAB + n;
    float v = p[0];
    for (int s = 1; s < S; ++s) v += p[s * ps];
    v += bias[n];
    logits[static_cast<std::size_t>(r) * VOCAB + n] = v;
}

// Copies each logits row to its (mapped) host destination; runs on a side
// stream so the PCIe writes overlap with the next iteration.
__global__ void __launch_bounds__(256) logits_copy_kernel(const float* __restrict__ logits,
                                                          float* const* __restrict__ dst) {
    const int r = blockIdx.y;
    float* d = dst[r];
    const float4* src = reinterpret_cast<const float4*>(logits + static_cast<std::size_t>(r) * VOCAB);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < VOCAB / 4; i += gridDim.x * 256)
        reinterpret_cast<float4*>(d)[i] = src[i];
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
// GEMM dispatch
// ---------------------------------------------------------------------------
template <class C>
void set_tc_attr() {
    if constexpr (C::REG) {
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        CK(cudaFuncSetAttribute(cwr_gemm_kernel<C, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_MAX));
        return;
    } else {
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CK(cudaFuncSetAttribute(tc_gemm_kernel<C, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    }
}
void set_all_tc_attrs() {
#define TC_ATTR(name, a, b, c, d, e, f, g) set_tc_attr<Tc##name>();
    TC_CONFIGS(TC_ATTR)
#undef TC_ATTR
}

enum class Cfg : int {
#define TC_ENUM(name, a, b, c, d, e, f, g) name,
    TC_CONFIGS(TC_ENUM)
#undef TC_ENUM
    COUNT
};

struct CfgInfo { int bn, bt, bk; bool cw; };
CfgInfo cfg_info(Cfg c) {
    switch (c) {
#define TC_INFO(name, a, b, cc, d, e, f, g) case Cfg::name: return {Tc##name::BN, Tc##name::BT, Tc##name::BK, Tc##name::CW};
        TC_CONFIGS(TC_INFO)
#undef TC_INFO
    default: return {64, 8, 64, false};
    }
}

template <class C>
void launch_tc(int mode, int terms, const TcArgs& a, int grid_y, int splits, cudaStream_t st) {
    dim3 grid(a.N / C::BN, grid_y, splits);
    if constexpr (C::REG) {
        const int sm = C::smem_bytes(a.k_chunk);
        if (sm > C::SMEM_MAX) throw std::runtime_error("register-streamed GEMM: K slice too large");
        if (terms == 1) {
            if (mode == 0) cwr_gemm_kernel<C, 0, 1><<<grid, C::NTH, sm, st>>>(a);
            else if (mode == 1) cwr_gemm_kernel<C, 1, 1><<<grid, C::NTH, sm, st>>>(a);
            else cwr_gemm_kernel<C, 2, 1><<<grid, C::NTH, sm, st>>>(a);
        } else {
            if (mode == 0) cwr_gemm_kernel<C, 0, 2><<<grid, C::NTH, sm, st>>>(a);
            else if (mode == 1) cwr_gemm_kernel<C, 1, 2><<<grid, C::NTH, sm, st>>>(a);
            else cwr_gemm_kernel<C, 2, 2><<<grid, C::NTH, sm, st>>>(a);
        }
        return;
    } else
    if (terms == 1) {
        if (mode == 0) tc_gemm_kernel<C, 0, 1><<<grid, C::NTH, C::SMEM, st>>>(a);
        else if (mode == 1) tc_gemm_kernel<C, 1, 1><<<grid, C::NTH, C::SMEM, st>>>(a);
        else tc_gemm_kernel<C, 2, 1><<<grid, C::NTH, C::SMEM, st>>>(a);
    } else {
        if (mode == 0) tc_gemm_kernel<C, 0, 2><<<grid, C::NTH, C::SMEM, st>>>(a);
        else if (mode == 1) tc_gemm_kernel<C, 1, 2><<<grid, C::NTH, C::SMEM, st>>>(a);
        else tc_gemm_kernel<C, 2, 2><<<grid, C::NTH, C::SMEM, st>>>(a);
    }
}

void dispatch_tc(Cfg c, int mode, int terms, const TcArgs& a, int grid_y, int splits, cudaStream_t st) {
    switch (c) {
#define TC_DISP(name, a1, b, cc, d, e, f, g) case Cfg::name: launch_tc<Tc##name>(mode, terms, a, grid_y, splits, st); break;
        TC_CONFIGS(TC_DISP)
#undef TC_DISP
    default: throw std::runtime_error("bad gemm config");
    }
}

// GEMM selection table, measured with prof/bench: for GEMM kind w (0 QKV, 1 O,
// 2 W13, 3 W2, 4 LM) and row bucket b, the tile config and split-K factor.
// Buckets are upper bounds on M (dense) or on the iteration token count T (grouped).
constexpr int NBUCKET = 17;
constexpr int BUCKET_MAX[NBUCKET] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024};
struct Choice { Cfg cfg; int splits; };
// BEGIN GEMM_TABLE
constexpr Choice GEMM_TABLE[5][NBUCKET] = {
    {{Cfg::R8d2, 8}, {Cfg::R8d2, 8}, {Cfg::R8d2, 8}, {Cfg::R8d3, 8}, {Cfg::A16c2, 4}, {Cfg::A16c2, 4}, {Cfg::A32c2, 8}, {Cfg::B32c2, 16}, {Cfg::A64s2, 8}, {Cfg::C64, 8}, {Cfg::B32c2, 16}, {Cfg::C64s2, 16}, {Cfg::A64s2, 16}, {Cfg::A64s2, 16}, {Cfg::A64s2, 16}, {Cfg::A64s2, 16}, {Cfg::A64s2, 16}},
    {{Cfg::R8d3, 8}, {Cfg::RB8d3, 4}, {Cfg::R8d3, 8}, {Cfg::RB8d3, 4}, {Cfg::R8d2, 8}, {Cfg::A16, 1}, {Cfg::A32k, 2}, {Cfg::A32k, 2}, {Cfg::A48k, 2}, {Cfg::C64s2, 2}, {Cfg::A48k, 1}, {Cfg::C64s2, 1}, {Cfg::A64s2, 2}, {Cfg::A64s2, 2}, {Cfg::A64s2, 2}, {Cfg::A64s2, 2}, {Cfg::A64s2, 2}},
    {{Cfg::R8d2, 4}, {Cfg::R8d2, 8}, {Cfg::R8d2, 8}, {Cfg::R8d2, 16}, {Cfg::R8d2, 8}, {Cfg::R8d2, 8}, {Cfg::A8c2, 2}, {Cfg::B8c2, 2}, {Cfg::A8c2, 1}, {Cfg::A16c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 4}},
    {{Cfg::R8d2, 1}, {Cfg::RB8d3, 1}, {Cfg::R8d2, 1}, {Cfg::R8d2, 1}, {Cfg::A8c2, 1}, {Cfg::A8c2, 1}, {Cfg::R8d2, 1}, {Cfg::RB8d3, 1}, {Cfg::RB8d3, 1}, {Cfg::A16c2, 1}, {Cfg::B32c2, 1}, {Cfg::A32c2, 1}, {Cfg::A32c2, 1}, {Cfg::A32c2, 1}, {Cfg::A32c2, 1}, {Cfg::A32c2, 1}, {Cfg::A32c2, 1}},
    {{Cfg::R8d3, 4}, {Cfg::R8d4, 4}, {Cfg::A8c2, 4}, {Cfg::A8c2, 4}, {Cfg::A32c2, 4}, {Cfg::A16c, 4}, {Cfg::A32c2, 4}, {Cfg::A32c2, 2}, {Cfg::A48k, 4}, {Cfg::A64, 4}, {Cfg::A48k, 2}, {Cfg::C64, 4}, {Cfg::C64, 4}, {Cfg::C64, 4}, {Cfg::C64, 4}, {Cfg::C64, 4}, {Cfg::C64, 4}}
};
// END GEMM_TABLE

int bucket_of(int m) {
    for (int b = 0; b < NBUCKET; ++b)
        if (m <= BUCKET_MAX[b]) return b;
    return NBUCKET - 1;
}

int g_copy_blocks = 8;  // blocks per logits row of the host copy (kernel path)
bool g_copy_dma = true;  // MC_COPY_DMA: copy logits rows with the copy engine instead of a kernel
bool g_use_cw = true;  // MC_CW=0 maps every compressed config to its BF16 counterpart (A/B testing)
Cfg plain_cfg(Cfg c) {
    switch (c) {
    case Cfg::A8c: case Cfg::A8c2: case Cfg::B8c2: case Cfg::R8d2: case Cfg::R8d3: case Cfg::R8d4: case Cfg::RB8d3: return Cfg::A8;
    case Cfg::A16c: case Cfg::A16c2: case Cfg::R16d3: case Cfg::RB16d3: return Cfg::A16;
    case Cfg::A32c2: case Cfg::B32c2: return Cfg::A32;
    case Cfg::A48c2: return Cfg::A48k;
    case Cfg::A64c2: case Cfg::B64c2: return Cfg::A64;
    default: return c;
    }
}
int g_one_term_mask = 0;  // bit i: GEMM i uses only the high BF16 term (0 QKV, 1 O, 2 W13, 3 W2, 4 LM)

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

}  // namespace

// ---------------------------------------------------------------------------
// GpuModel
// ---------------------------------------------------------------------------
GpuModel::GpuModel(int device, int kv_slots) : device_(device), kv_slots_(kv_slots) {
    if (const char* v = std::getenv("MC_GRAPHS")) use_graphs_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("MC_T1")) g_one_term_mask = std::atoi(v);
    if (const char* v = std::getenv("MC_CW")) g_use_cw = std::atoi(v) != 0;
    if (const char* v = std::getenv("MC_COPYB")) g_copy_blocks = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("MC_COPY_DMA")) g_copy_dma = std::atoi(v) != 0;
    CK(cudaSetDevice(device_));
    CK(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    {   // The logits copy must not be starved: the iteration after next waits for
        // it before reusing its buffer. MC_COPY_PRIO: 1 copy stream higher, 0 equal.
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        const char* v = std::getenv("MC_COPY_PRIO");
        const bool copy_high = !v || std::atoi(v) != 0;
        CK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, copy_high ? lo : 0));
        CK(cudaStreamCreateWithPriority(&copy_stream_, cudaStreamNonBlocking, copy_high ? hi : 0));
    }
    CK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
    for (auto& e : ev_copied_) {
        CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaEventRecord(e, copy_stream_));
    }
    set_all_tc_attrs();
    allocate();
}

GpuModel::~GpuModel() {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    cudaFree(arena_);
    cudaFree(cw_arena_);
    cudaFree(kcache_);
    cudaFree(vcache_);
    cudaFree(rope_);
    cudaFree(d_plan_);
    cudaFreeHost(h_plan_);
    cudaFreeHost(h_next_);
    cudaFree(x_); cudaFree(h_);
    cudaFree(xn_); cudaFree(hn_); cudaFree(ao_); cudaFree(act_);
    cudaFree(tickets_); cudaFree(group_ctr_);
    cudaFree(part_); cudaFree(logits_); cudaFree(d_outptr_); cudaFreeHost(h_outptr_);
    cudaFree(exp_ids_); cudaFree(rlogits_); cudaFree(qkv_); cudaFree(tok_rows_); cudaFree(assign_tok_); cudaFree(tiles_); cudaFree(num_tiles_);
    cudaStreamSynchronize(copy_stream_);
    for (auto& per_buf : graphs_)
        for (auto& ge : per_buf)
            if (ge) cudaGraphExecDestroy(ge);
    cudaEventDestroy(done_);
    for (auto& e : ev_copied_) cudaEventDestroy(e);
    cudaStreamDestroy(stream_);
    cudaStreamDestroy(copy_stream_);
}

void GpuModel::allocate() {
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) { const std::size_t o = off; off = align_up(off + bytes, 256); return o; };
    const std::size_t o_embed = take(static_cast<std::size_t>(VOCAB) * HID * 4);
    const std::size_t o_norm_w = take(HID * 4), o_norm_b = take(HID * 4);
    const std::size_t o_lm_w = take(static_cast<std::size_t>(VOCAB) * HID * 2);
    const std::size_t o_lm_b = take(VOCAB * 4);
    struct LO { std::size_t ln[4], wqkv, bqkv, wo, bo, gate, w13, w2; } lo[NLAYER];
    for (int l = 0; l < NLAYER; ++l) {
        for (int i = 0; i < 4; ++i) lo[l].ln[i] = take(HID * 4);
        lo[l].wqkv = take(static_cast<std::size_t>(HID) * QKVDIM * 2);
        lo[l].bqkv = take(QKVDIM * 4);
        lo[l].wo = take(static_cast<std::size_t>(QDIM) * HID * 2);
        lo[l].bo = take(HID * 4);
        lo[l].gate = take(static_cast<std::size_t>(NEXP) * HID * 4);
        lo[l].w13 = take(static_cast<std::size_t>(NEXP) * HID * 2 * INTER * 2);
        lo[l].w2 = take(static_cast<std::size_t>(NEXP) * INTER * HID * 2);
    }
    arena_bytes_ = off;
    CK(cudaMalloc(&arena_, arena_bytes_));
    {   // compressed copies: chunk data and descriptors
        std::size_t coff = 0;
        auto ctake = [&](std::size_t bytes) { const std::size_t o = coff; coff = align_up(coff + bytes, 256); return o; };
        auto chunks = [](std::size_t n, std::size_t k) { return (n / 16) * (k / 64); };
        const std::size_t c_lm = chunks(VOCAB, HID), c_qkv = chunks(QKVDIM, HID), c_o = chunks(HID, QDIM);
        const std::size_t c_w13 = NEXP * chunks(2 * INTER, HID), c_w2 = NEXP * chunks(HID, INTER);
        const std::size_t o_lmc = ctake(c_lm * CW_CHUNK), o_lmd = ctake(c_lm * 4);
        struct CO { std::size_t qc, qd, oc, od, ac, ad, bc, bd; } co[NLAYER];
        for (int l = 0; l < NLAYER; ++l) {
            co[l].qc = ctake(c_qkv * CW_CHUNK); co[l].qd = ctake(c_qkv * 4);
            co[l].oc = ctake(c_o * CW_CHUNK); co[l].od = ctake(c_o * 4);
            co[l].ac = ctake(c_w13 * CW_CHUNK); co[l].ad = ctake(c_w13 * 4);
            co[l].bc = ctake(c_w2 * CW_CHUNK); co[l].bd = ctake(c_w2 * 4);
        }
        const std::size_t o_exc = ctake(CW_EXC_CAP * 4);
        CK(cudaMalloc(&cw_arena_, coff));
        char* cb = static_cast<char*>(cw_arena_);
        lm_c_ = reinterpret_cast<unsigned char*>(cb + o_lmc);
        lm_d_ = reinterpret_cast<unsigned*>(cb + o_lmd);
        cw_exc_ = reinterpret_cast<unsigned*>(cb + o_exc);
        for (int l = 0; l < NLAYER; ++l) {
            LayerPtrs& L = layers_[l];
            L.qkv_c = reinterpret_cast<unsigned char*>(cb + co[l].qc); L.qkv_d = reinterpret_cast<unsigned*>(cb + co[l].qd);
            L.o_c = reinterpret_cast<unsigned char*>(cb + co[l].oc); L.o_d = reinterpret_cast<unsigned*>(cb + co[l].od);
            L.w13_c = reinterpret_cast<unsigned char*>(cb + co[l].ac); L.w13_d = reinterpret_cast<unsigned*>(cb + co[l].ad);
            L.w2_c = reinterpret_cast<unsigned char*>(cb + co[l].bc); L.w2_d = reinterpret_cast<unsigned*>(cb + co[l].bd);
        }
    }
    char* b = static_cast<char*>(arena_);
    embed_ = reinterpret_cast<float*>(b + o_embed);
    norm_w_ = reinterpret_cast<float*>(b + o_norm_w);
    norm_b_ = reinterpret_cast<float*>(b + o_norm_b);
    lm_w_ = reinterpret_cast<bf16*>(b + o_lm_w);
    lm_b_ = reinterpret_cast<float*>(b + o_lm_b);
    for (int l = 0; l < NLAYER; ++l) {
        LayerPtrs& L = layers_[l];
        L.ln1_w = reinterpret_cast<float*>(b + lo[l].ln[0]);
        L.ln1_b = reinterpret_cast<float*>(b + lo[l].ln[1]);
        L.ln2_w = reinterpret_cast<float*>(b + lo[l].ln[2]);
        L.ln2_b = reinterpret_cast<float*>(b + lo[l].ln[3]);
        L.wqkv = reinterpret_cast<bf16*>(b + lo[l].wqkv);
        L.bqkv = reinterpret_cast<float*>(b + lo[l].bqkv);
        L.wo = reinterpret_cast<bf16*>(b + lo[l].wo);
        L.bo = reinterpret_cast<float*>(b + lo[l].bo);
        L.gate = reinterpret_cast<float*>(b + lo[l].gate);
        L.w13 = reinterpret_cast<bf16*>(b + lo[l].w13);
        L.w2 = reinterpret_cast<bf16*>(b + lo[l].w2);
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

    const std::size_t T = T_MAX;
    CK(cudaMalloc(&x_, T * HID * 4));
    CK(cudaMalloc(&h_, T * HID * 4));
    CK(cudaMalloc(&xn_, TERMS * XN_PLANE * 2));
    CK(cudaMalloc(&hn_, TERMS * XN_PLANE * 2));
    CK(cudaMalloc(&ao_, TERMS * AO_PLANE * 2));
    CK(cudaMalloc(&act_, TERMS * ACT_PLANE * 2));
    CK(cudaMalloc(&tickets_, TICKETS * sizeof(int)));
    CK(cudaMemset(tickets_, 0, TICKETS * sizeof(int)));
    CK(cudaMalloc(&group_ctr_, sizeof(int)));
    CK(cudaMemset(group_ctr_, 0, sizeof(int)));
    part_cap_ = 2 * T * HID * 2;
    CK(cudaMalloc(&part_, part_cap_ * 4));
    CK(cudaMalloc(&logits_, static_cast<std::size_t>(2) * R_MAX * VOCAB * 4));
    CK(cudaMalloc(&d_outptr_, 2 * R_MAX * sizeof(float*)));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_outptr_), 2 * R_MAX * sizeof(float*), cudaHostAllocPortable));
    CK(cudaMalloc(&exp_ids_, T * sizeof(int2)));
    CK(cudaMalloc(&rlogits_, T * NEXP * sizeof(float)));
    CK(cudaMalloc(&qkv_, T * QKVDIM * sizeof(float)));
    if (const char* v = std::getenv("MC_STATS"); v && std::atoi(v) >= 3)
        CK(cudaHostAlloc(reinterpret_cast<void**>(&count_log_), NLAYER * NEXP * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaMalloc(&tok_rows_, T * sizeof(int2)));
    CK(cudaMalloc(&assign_tok_, 2 * T * sizeof(int)));
    CK(cudaMalloc(&tiles_, (2 * T + NEXP) * sizeof(int4)));
    CK(cudaMalloc(&num_tiles_, sizeof(int)));
}

void GpuModel::gemm(int which, int mode, const bf16* X, int lda, const int* a_rows, int M, const bf16* W,
                    long long w_stride_e, CwRef cw, int N, int K, const int4* tiles, const int* num_tiles,
                    int rows_total, int& splits, const float* bias, const float* resid, float* out,
                    const int* resid_rows) {
    // grouped GEMMs are indexed by the iteration token count T = rows_total / 2
    const Choice ch = GEMM_TABLE[which][bucket_of(tiles ? rows_total / 2 : M)];
    const Cfg cfg = (g_use_cw && cw.ok) ? ch.cfg : plain_cfg(ch.cfg);
    const CfgInfo ci = cfg_info(cfg);
    const int grid_y = tiles ? (rows_total + ci.bt - 1) / ci.bt + NEXP : (M + ci.bt - 1) / ci.bt;
    int s = ch.splits;
    while (s > 1 && ((K / 64) % s != 0 || static_cast<std::size_t>(s) * rows_total * N > part_cap_)) s >>= 1;
    if (mode != 0 && (N / ci.bn) * grid_y > TICKETS) s = 1;
    splits = s;
    TcArgs a;
    a.X = X; a.lda = lda; a.a_rows = a_rows; a.M = M;
    a.x_plane = lda == HID ? XN_PLANE : (lda == QDIM ? AO_PLANE : ACT_PLANE);
    a.W = W; a.w_stride_e = w_stride_e; a.N = N; a.K = K; a.k_chunk = K / s;
    a.P = part_; a.p_stride = static_cast<long long>(rows_total) * N;
    a.tiles = tiles; a.num_tiles = num_tiles;
    a.act = act_; a.tickets = tickets_;
    a.bias = bias; a.resid = resid; a.out = out; a.resid_rows = resid_rows;
    a.cw = cw.data; a.cw_stride_e = cw.chunks_per_e * CW_CHUNK;
    a.cw_desc = cw.desc; a.desc_stride_e = cw.chunks_per_e; a.cw_exc = cw_exc_;
    dispatch_tc(cfg, mode, ((g_one_term_mask >> which) & 1) ? 1 : 2, a, grid_y, s, stream_);
}

int GpuModel::launch() {
    const int buf = static_cast<int>(iter_++ & 1);
    const int T = h_plan_->T, R = h_plan_->R;
    if (T <= 0 || T > T_MAX || R <= 0 || R > R_MAX) throw std::runtime_error("invalid iteration plan");
    {
        int n = 0;
        for (int r = 0; r < R; ++r) {
            const SeqDesc& sd = h_plan_->seq[r];
            for (int q = 0; q < sd.n_tok; q += ATT_QC) {
                h_plan_->item_sd[n] = make_int4(sd.slot, sd.tok_begin, sd.pos_begin, 0);
                h_plan_->item[n++] = make_int4(r, q, std::min(ATT_QC, sd.n_tok - q), q);
            }
        }
        h_plan_->n_items = n;
        // last layer: only the final token of each sequence needs attention output
        for (int r = 0; r < R; ++r) {
            const SeqDesc& sd = h_plan_->seq[r];
            h_plan_->item[n + r] = make_int4(r, sd.n_tok - 1, 1, 0);
            h_plan_->item_sd[n + r] = make_int4(sd.slot, sd.tok_begin, sd.pos_begin, 0);
        }
    }
    std::memcpy(h_outptr_ + buf * R_MAX, h_plan_->out_ptr, R * sizeof(float*));
    // the copy of two iterations ago must be done before its logits buffer is reused
    CK(cudaStreamWaitEvent(stream_, ev_copied_[buf], 0));
    // Decode-only iterations (one token per sequence) are fully determined by R:
    // replay a captured CUDA graph to cut per-kernel launch gaps.
    const bool decode_only = (T == R);
    if (use_graphs_ && decode_only) {
        cudaGraphExec_t& ge = graphs_[buf][R];
        if (!ge) {
            cudaGraph_t gph;
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            enqueue_forward(buf, T, R, h_plan_->n_items);
            CK(cudaStreamEndCapture(stream_, &gph));
            CK(cudaGraphInstantiate(&ge, gph, 0));
            CK(cudaGraphDestroy(gph));
        }
        CK(cudaGraphLaunch(ge, stream_));
    } else {
        enqueue_forward(buf, T, R, h_plan_->n_items);
    }
    float* lg = logits_ + static_cast<std::size_t>(buf) * R_MAX * VOCAB;
    CK(cudaEventRecord(done_, stream_));
    CK(cudaStreamWaitEvent(copy_stream_, done_, 0));
    if (g_copy_dma) {
        // copy engine: no SM work, so the copy cannot stall the next iteration's kernels
        for (int r = 0; r < R; ++r)
            CK(cudaMemcpyAsync(h_plan_->out_ptr[r], lg + static_cast<std::size_t>(r) * VOCAB, VOCAB * sizeof(float),
                               cudaMemcpyDeviceToHost, copy_stream_));
    } else {
        logits_copy_kernel<<<dim3(g_copy_blocks, R), 256, 0, copy_stream_>>>(lg, d_outptr_ + buf * R_MAX);
        CK(cudaGetLastError());
    }
    CK(cudaEventRecord(ev_copied_[buf], copy_stream_));
    return buf;
}

void GpuModel::precapture(int rmax) {
    if (!use_graphs_) return;
    CK(cudaSetDevice(device_));
    rmax = std::min(rmax, R_MAX);
    for (int R = 1; R <= rmax; ++R)
        for (int buf = 0; buf < 2; ++buf) {
            cudaGraphExec_t& ge = graphs_[buf][R];
            if (ge) continue;
            cudaGraph_t gph;
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            enqueue_forward(buf, R, R, R);  // decode-only: T = R, one attention item per sequence
            CK(cudaStreamEndCapture(stream_, &gph));
            CK(cudaGraphInstantiate(&ge, gph, 0));
            CK(cudaGraphDestroy(gph));
            // upload now: the first launch would otherwise pay ~200 us for it
            CK(cudaGraphUpload(ge, stream_));
        }
}

void GpuModel::enqueue_forward(int buf, int T, int R, int n_items) {
    CK(cudaMemcpyAsync(d_plan_, h_plan_, sizeof(Plan), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_outptr_ + buf * R_MAX, h_outptr_ + buf * R_MAX, R_MAX * sizeof(float*), cudaMemcpyHostToDevice,
                       stream_));
    embed_ln_kernel<<<T, RT, 0, stream_>>>(d_plan_, embed_, layers_[0].ln1_w, layers_[0].ln1_b, x_, xn_);
    const int* last_tok = reinterpret_cast<const int*>(reinterpret_cast<const char*>(d_plan_) + offsetof(Plan, last_tok));
    for (int l = 0; l < NLAYER; ++l) {
        const LayerPtrs& L = layers_[l];
        // In the last layer only the final token of every sequence continues
        // past attention (its K/V are still written for every position), so
        // the rest of the layer runs on R compact rows.
        const bool last = l + 1 == NLAYER;
        const int TL = last ? R : T;
        const CfgInfo moe_ci = cfg_info(GEMM_TABLE[2][bucket_of(TL)].cfg);
        if (cfg_info(GEMM_TABLE[3][bucket_of(TL)].cfg).bt != moe_ci.bt) throw std::runtime_error("expert GEMM tile mismatch");
        int s = 1;
        gemm(0, 2, xn_, HID, nullptr, T, L.wqkv, 0, {L.qkv_c, L.qkv_d, 0, cw_ok_[l][0]}, QKVDIM, HID, nullptr, nullptr, T, s, L.bqkv,
             nullptr, qkv_);
        if (!last)
            attention_kernel<<<dim3(n_items, NKV), AT, 0, stream_>>>(qkv_, d_plan_, rope_, kcache_, vcache_,
                                                                              l, ao_, 0, 0);
        else
            attention_kernel<<<dim3(R, NKV), AT, 0, stream_>>>(qkv_, d_plan_, rope_, kcache_, vcache_, l, ao_,
                                                               n_items, 1);
        gemm(1, 2, ao_, QDIM, nullptr, TL, L.wo, 0, {L.o_c, L.o_d, 0, cw_ok_[l][1]}, HID, QDIM, nullptr, nullptr, TL, s, L.bo, x_, h_,
             last ? last_tok : nullptr);
        // few tokens: one expert per block (16 blocks per token) to spread the router weights
        if (TL <= 16)
            ln_route_kernel<1><<<dim3(TL, NEXP), RT, 0, stream_>>>(h_, L.ln2_w, L.ln2_b, L.gate, hn_, rlogits_, exp_ids_,
                                                                   group_ctr_, moe_ci.bt, assign_tok_,
                                                                   reinterpret_cast<int*>(tok_rows_), tiles_, num_tiles_,
                                                                   count_log_ ? count_log_ + l * NEXP : nullptr);
        else
            ln_route_kernel<4><<<dim3(TL, NEXP / 4), RT, 0, stream_>>>(h_, L.ln2_w, L.ln2_b, L.gate, hn_, rlogits_, exp_ids_,
                                                                       group_ctr_, moe_ci.bt, assign_tok_,
                                                                       reinterpret_cast<int*>(tok_rows_), tiles_, num_tiles_,
                                                                       count_log_ ? count_log_ + l * NEXP : nullptr);
        gemm(2, 1, hn_, HID, assign_tok_, 2 * TL, L.w13, static_cast<long long>(HID) * 2 * INTER,
             {L.w13_c, L.w13_d, (2 * INTER / 16) * (HID / 64), cw_ok_[l][2]}, 2 * INTER, HID, tiles_, num_tiles_, 2 * TL, s);
        gemm(3, 0, act_, INTER, nullptr, 2 * TL, L.w2, static_cast<long long>(INTER) * HID,
             {L.w2_c, L.w2_d, (HID / 16) * (INTER / 64), cw_ok_[l][3]}, HID, INTER, tiles_, num_tiles_, 2 * TL, s);
        const float* nw = !last ? layers_[l + 1].ln1_w : norm_w_;
        const float* nb = !last ? layers_[l + 1].ln1_b : norm_b_;
        moe_epilogue_ln_kernel<<<TL, RT, 0, stream_>>>(part_, s, static_cast<long long>(2 * TL) * HID, tok_rows_, h_,
                                                        nw, nb, x_, xn_);
    }
    int s = 1;
    gemm(4, 0, xn_, HID, nullptr, R, lm_w_, 0, {lm_c_, lm_d_, 0, cw_ok_[NLAYER][0]}, VOCAB, HID, nullptr, nullptr, R, s);
    float* lg = logits_ + static_cast<std::size_t>(buf) * R_MAX * VOCAB;
    lm_epilogue_kernel<<<dim3((VOCAB + 255) / 256, R), 256, 0, stream_>>>(part_, s, static_cast<long long>(R) * VOCAB,
                                                                          lm_b_, lg);
    argmax_kernel<<<R, 1024, 0, stream_>>>(lg, h_next_);
    CK(cudaGetLastError());
}

void GpuModel::copy_kv(int src, int dst, int npos) {
    // one kernel for both caches (a 2D memcpy per cache costs up to ~100 us of host time)
    copy_kv_kernel<<<dim3(NLAYER, 2), 256, 0, stream_>>>(kcache_, vcache_, src, dst, npos);
    CK(cudaGetLastError());
}

const int* GpuModel::wait() {
    CK(cudaEventSynchronize(done_));
    return h_next_;
}

void GpuModel::wait_copy(int buf) { CK(cudaEventSynchronize(ev_copied_[buf])); }

// ---------------------------------------------------------------------------
// Weight loading (shared by all local GPUs). FP32 tensors are read from the
// checkpoint, converted to BF16 (round-to-nearest-even; exact for this
// checkpoint) and rearranged into 64x64 tiles on the host, then copied to
// every local GPU.
// ---------------------------------------------------------------------------
namespace {

std::atomic<unsigned long long> g_inexact{0};

inline std::uint16_t to_bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0xffffu) != 0) g_inexact.fetch_add(1, std::memory_order_relaxed);
    const std::uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>((u + rounding) >> 16);
}

}  // namespace

// Packs a tiled BF16 block of n rows (n % 16 == 0) and K columns into
// compressed chunks (row-block major, then k). Exceptions are appended to exc
// as (lane << 21 | weight << 16 | bf16 bits); desc gets (local offset << 8 | count).
void pack_cw(const std::uint16_t* tiled, int n, int K, unsigned char* out, unsigned* desc, std::vector<unsigned>& exc) {
    const int KT = K / 64;
    for (int rb = 0; rb < n / 16; ++rb)
        for (int kt = 0; kt < KT; ++kt) {
            unsigned char* ch = out + (static_cast<std::size_t>(rb) * KT + kt) * CW_CHUNK;
            std::memset(ch, 0, CW_CHUNK);
            auto at = [&](int row, int k) -> std::uint16_t {
                const int nn = rb * 16 + row;
                return tiled[(static_cast<std::size_t>(nn >> 6) * KT + kt) * 4096 + (nn & 63) * 64 + k];
            };
            int base[16];
            for (int row = 0; row < 16; ++row) {
                int h[256] = {0};
                for (int k = 0; k < 64; ++k) h[(at(row, k) >> 7) & 255]++;
                // window [b - 14, b] with the most weights (b >= 15 keeps base - code >= 0)
                int pre[257];
                pre[0] = 0;
                for (int i = 0; i < 256; ++i) pre[i + 1] = pre[i] + (i == 0 ? 0 : h[i]);
                int best = 15, bestc = -1;
                for (int b = 15; b < 256; ++b) {
                    const int c = pre[b + 1] - pre[b - 14];
                    if (c > bestc) { bestc = c; best = b; }
                }
                base[row] = best;
                ch[1536 + row] = static_cast<unsigned char>(best);
            }
            const std::size_t e0 = exc.size();
            for (int lane = 0; lane < 32; ++lane) {
                const int gq = lane >> 2, tq = lane & 3;
                for (int i = 0; i < 32; ++i) {
                    const int ks = i >> 3, r = (i >> 1) & 3, hh = i & 1;
                    const int row = gq + (r & 1) * 8, k = ks * 16 + (r >> 1) * 8 + 2 * tq + hh;
                    const std::uint16_t b = at(row, k);
                    const int E = (b >> 7) & 255;
                    int code = base[row] - E;
                    if (E == 0 || code < 0 || code > 14) {
                        code = 15;
                        exc.push_back(static_cast<unsigned>(lane) << 21 | static_cast<unsigned>(i) << 16 | b);
                    }
                    ch[512 + lane * 32 + i] = static_cast<unsigned char>(((b >> 15) << 7) | (b & 0x7f));
                    unsigned word;
                    std::memcpy(&word, ch + lane * 16 + ks * 4, 4);
                    word |= static_cast<unsigned>(code) << (4 * r + 16 * hh);
                    std::memcpy(ch + lane * 16 + ks * 4, &word, 4);
                }
            }
            const std::size_t cnt = exc.size() - e0;
            if (cnt > 255) throw std::runtime_error("too many escapes in a compressed chunk");
            desc[static_cast<std::size_t>(rb) * KT + kt] = static_cast<unsigned>(e0 << 8 | cnt);
        }
}

namespace {

// Writes source row r (K floats) as destination row dr of a tiled [*][K] matrix.
inline void put_row_tiled(std::uint16_t* dst, int dr, const float* src, int K) {
    const int KT = K / 64;
    std::uint16_t* base = dst + static_cast<std::size_t>(dr >> 6) * KT * 4096 + (dr & 63) * 64;
    for (int kt = 0; kt < KT; ++kt)
        for (int k = 0; k < 64; ++k) base[static_cast<std::size_t>(kt) * 4096 + k] = to_bf16_bits(src[kt * 64 + k]);
}

struct Job {
    std::function<std::size_t(const ModelLoader&, float* scratch, void* out)> produce;  // returns bytes
    std::function<char*(GpuModel*)> dst;
    // optional compressed copy of the produced tiled block ([cw_rows][cw_k])
    int cw_rows = 0, cw_k = 0;
    int cw_slot = 0;  // escape counter slot: layer * 4 + kind (NLAYER * 4 for the LM head)
    std::function<std::pair<unsigned char*, unsigned*>(GpuModel*)> cw_dst;
};
std::atomic<std::size_t> g_exc_used{0};
std::atomic<std::size_t> g_exc_count[(NLAYER + 1) * 4];
std::atomic<std::size_t> g_chunk_count[(NLAYER + 1) * 4];

}  // namespace

void GpuModel::load_all(const ModelLoader& loader, const std::vector<GpuModel*>& models) {
    std::vector<Job> jobs;
    const std::size_t MAX_FLOATS = 2048 * HID;  // 8M floats = 32 MB per job

    auto add_f32 = [&](const std::string& name, std::size_t first, std::size_t count,
                       std::function<char*(GpuModel*)> dst) {
        Job j;
        j.produce = [name, first, count](const ModelLoader& ld, float*, void* out) {
            ld.read_range(name, first, count, static_cast<float*>(out));
            return count * 4;
        };
        j.dst = std::move(dst);
        jobs.push_back(std::move(j));
    };
    // rows [r0, r0+n) of a [*][K] fp32 tensor -> rows [dr0, dr0+n) of a tiled bf16 matrix
    // (r0, dr0, n multiples of 64; the produced block is contiguous in the tiled layout)
    auto add_tiled = [&](const std::string& name, std::size_t r0, std::size_t n, int K, int slot,
                         std::function<char*(GpuModel*)> dst,
                         std::function<std::pair<unsigned char*, unsigned*>(GpuModel*)> cw_dst) {
        Job j;
        j.cw_rows = static_cast<int>(n); j.cw_k = K; j.cw_slot = slot; j.cw_dst = std::move(cw_dst);
        j.produce = [name, r0, n, K](const ModelLoader& ld, float* scratch, void* out) {
            ld.read_range(name, r0 * K, n * K, scratch);
            std::uint16_t* o = static_cast<std::uint16_t*>(out);
            for (std::size_t r = 0; r < n; ++r) put_row_tiled(o, static_cast<int>(r), scratch + r * K, K);
            return n * K * 2;
        };
        j.dst = std::move(dst);
        jobs.push_back(std::move(j));
    };

    for (std::size_t r = 0; r < static_cast<std::size_t>(VOCAB); r += 2048) {
        const std::size_t n = std::min<std::size_t>(2048, VOCAB - r);
        add_f32("model.embed_tokens.weight", r * HID, n * HID,
                [r](GpuModel* m) { return reinterpret_cast<char*>(m->embed_ + r * HID); });
        const std::size_t c0 = (r / 16) * (HID / 64);
        add_tiled("lm_head.weight", r, n, HID, NLAYER * 4, [r](GpuModel* m) { return reinterpret_cast<char*>(m->lm_w_ + r * HID); },
                  [c0](GpuModel* m) { return std::make_pair(m->lm_c_ + c0 * CW_CHUNK, m->lm_d_ + c0); });
    }
    add_f32("lm_head.bias", 0, VOCAB, [](GpuModel* m) { return reinterpret_cast<char*>(m->lm_b_); });
    add_f32("model.norm.weight", 0, HID, [](GpuModel* m) { return reinterpret_cast<char*>(m->norm_w_); });
    add_f32("model.norm.bias", 0, HID, [](GpuModel* m) { return reinterpret_cast<char*>(m->norm_b_); });
    for (int l = 0; l < NLAYER; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_f32(p + "input_layernorm.weight", 0, HID, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln1_w); });
        add_f32(p + "input_layernorm.bias", 0, HID, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln1_b); });
        add_f32(p + "post_attention_layernorm.weight", 0, HID, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln2_w); });
        add_f32(p + "post_attention_layernorm.bias", 0, HID, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].ln2_b); });
        add_f32(p + "self_attn.q_proj.bias", 0, QDIM, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv); });
        add_f32(p + "self_attn.k_proj.bias", 0, KVDIM, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv + QDIM); });
        add_f32(p + "self_attn.v_proj.bias", 0, KVDIM, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bqkv + QDIM + KVDIM); });
        add_f32(p + "self_attn.o_proj.bias", 0, HID, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].bo); });
        add_f32(p + "block_sparse_moe.gate.weight", 0, static_cast<std::size_t>(NEXP) * HID,
                [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].gate); });
        // q/k/v rows stacked into one [3072][4096] tiled matrix
        auto qkv_cw = [l](std::size_t row0) {
            return [l, row0](GpuModel* m) {
                const std::size_t c0 = (row0 / 16) * (HID / 64);
                return std::make_pair(m->layers_[l].qkv_c + c0 * CW_CHUNK, m->layers_[l].qkv_d + c0);
            };
        };
        add_tiled(p + "self_attn.q_proj.weight", 0, QDIM, HID, l * 4 + 0, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].wqkv); },
                  qkv_cw(0));
        add_tiled(p + "self_attn.k_proj.weight", 0, KVDIM, HID, l * 4 + 0, [l](GpuModel* m) {
            return reinterpret_cast<char*>(m->layers_[l].wqkv + static_cast<std::size_t>(QDIM) * HID);
        }, qkv_cw(QDIM));
        add_tiled(p + "self_attn.v_proj.weight", 0, KVDIM, HID, l * 4 + 0, [l](GpuModel* m) {
            return reinterpret_cast<char*>(m->layers_[l].wqkv + static_cast<std::size_t>(QDIM + KVDIM) * HID);
        }, qkv_cw(QDIM + KVDIM));
        add_tiled(p + "self_attn.o_proj.weight", 0, HID, QDIM, l * 4 + 1, [l](GpuModel* m) { return reinterpret_cast<char*>(m->layers_[l].wo); },
                  [l](GpuModel* m) { return std::make_pair(m->layers_[l].o_c, m->layers_[l].o_d); });
        for (int e = 0; e < NEXP; ++e) {
            const std::string ep = p + "block_sparse_moe.experts." + std::to_string(e) + ".";
            Job j;  // w1/w3 interleaved in row groups of 8 -> tiled [896][4096]
            j.produce = [ep](const ModelLoader& ld, float* scratch, void* out) {
                std::uint16_t* o = static_cast<std::uint16_t*>(out);
                for (int which = 0; which < 2; ++which) {
                    ld.read_into(ep + (which == 0 ? "w1.weight" : "w3.weight"), scratch);
                    for (int r = 0; r < INTER; ++r) {
                        const int dr = (r >> 3) * 16 + which * 8 + (r & 7);
                        put_row_tiled(o, dr, scratch + static_cast<std::size_t>(r) * HID, HID);
                    }
                }
                return static_cast<std::size_t>(2 * INTER) * HID * 2;
            };
            j.dst = [l, e](GpuModel* m) {
                return reinterpret_cast<char*>(m->layers_[l].w13 + static_cast<std::size_t>(e) * 2 * INTER * HID);
            };
            j.cw_rows = 2 * INTER; j.cw_k = HID; j.cw_slot = l * 4 + 2;
            j.cw_dst = [l, e](GpuModel* m) {
                const std::size_t c0 = static_cast<std::size_t>(e) * (2 * INTER / 16) * (HID / 64);
                return std::make_pair(m->layers_[l].w13_c + c0 * CW_CHUNK, m->layers_[l].w13_d + c0);
            };
            jobs.push_back(std::move(j));
            add_tiled(ep + "w2.weight", 0, HID, INTER, l * 4 + 3, [l, e](GpuModel* m) {
                return reinterpret_cast<char*>(m->layers_[l].w2 + static_cast<std::size_t>(e) * HID * INTER);
            }, [l, e](GpuModel* m) {
                const std::size_t c0 = static_cast<std::size_t>(e) * (HID / 16) * (INTER / 64);
                return std::make_pair(m->layers_[l].w2_c + c0 * CW_CHUNK, m->layers_[l].w2_d + c0);
            });
        }
    }

    const int nthreads = 16;
    std::atomic<std::size_t> next{0};
    std::mutex err_mu;
    std::string err;
    g_inexact = 0;
    g_exc_used = 0;
    for (auto& c : g_exc_count) c = 0;
    for (auto& c : g_chunk_count) c = 0;
    const std::size_t CW_MAX_CHUNKS = MAX_FLOATS / 1024;
    auto worker = [&]() {
        try {
            float* scratch = new float[MAX_FLOATS];
            void* host = nullptr;
            CK(cudaHostAlloc(&host, MAX_FLOATS * 4, cudaHostAllocPortable));
            void* hcw = nullptr;
            CK(cudaHostAlloc(&hcw, CW_MAX_CHUNKS * (CW_CHUNK + 4), cudaHostAllocPortable));
            unsigned char* hcw_data = static_cast<unsigned char*>(hcw);
            unsigned* hcw_desc = reinterpret_cast<unsigned*>(hcw_data + CW_MAX_CHUNKS * CW_CHUNK);
            std::vector<unsigned> exc;
            std::vector<cudaStream_t> streams(models.size());
            for (std::size_t d = 0; d < models.size(); ++d) {
                CK(cudaSetDevice(models[d]->device_));
                CK(cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking));
            }
            for (;;) {
                const std::size_t ji = next.fetch_add(1);
                if (ji >= jobs.size()) break;
                const Job& j = jobs[ji];
                const std::size_t bytes = j.produce(loader, scratch, host);
                for (std::size_t d = 0; d < models.size(); ++d) {
                    CK(cudaSetDevice(models[d]->device_));
                    CK(cudaMemcpyAsync(j.dst(models[d]), host, bytes, cudaMemcpyHostToDevice, streams[d]));
                }
                if (j.cw_rows > 0) {
                    const std::size_t nch = static_cast<std::size_t>(j.cw_rows / 16) * (j.cw_k / 64);
                    if (nch > CW_MAX_CHUNKS) throw std::runtime_error("compressed job too large");
                    exc.clear();
                    pack_cw(static_cast<const std::uint16_t*>(host), j.cw_rows, j.cw_k, hcw_data, hcw_desc, exc);
                    const std::size_t base = g_exc_used.fetch_add(exc.size());
                    g_exc_count[j.cw_slot] += exc.size();
                    g_chunk_count[j.cw_slot] += nch;
                    if (base + exc.size() > CW_EXC_CAP) throw std::runtime_error("compressed exception table full");
                    for (std::size_t c = 0; c < nch; ++c) hcw_desc[c] += static_cast<unsigned>(base << 8);
                    for (std::size_t d = 0; d < models.size(); ++d) {
                        CK(cudaSetDevice(models[d]->device_));
                        const auto dst = j.cw_dst(models[d]);
                        CK(cudaMemcpyAsync(dst.first, hcw_data, nch * CW_CHUNK, cudaMemcpyHostToDevice, streams[d]));
                        CK(cudaMemcpyAsync(dst.second, hcw_desc, nch * 4, cudaMemcpyHostToDevice, streams[d]));
                        if (!exc.empty())
                            CK(cudaMemcpyAsync(models[d]->cw_exc_ + base, exc.data(), exc.size() * 4, cudaMemcpyHostToDevice,
                                               streams[d]));
                    }
                }
                for (std::size_t d = 0; d < models.size(); ++d) CK(cudaStreamSynchronize(streams[d]));
            }
            for (std::size_t d = 0; d < models.size(); ++d) {
                CK(cudaSetDevice(models[d]->device_));
                CK(cudaStreamDestroy(streams[d]));
            }
            CK(cudaFreeHost(host));
            CK(cudaFreeHost(hcw));
            delete[] scratch;
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = ex.what();
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nthreads; ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (!err.empty()) throw std::runtime_error("model load failed: " + err);
    // Escapes take a slow path; matrices with more than one per two chunks on
    // average (layer 0's W2 has ~5 per chunk) keep using their BF16 copy.
    int n_plain = 0;
    for (int i = 0; i < (NLAYER + 1) * 4; ++i) {
        const bool ok = g_exc_count[i].load() * 2 <= g_chunk_count[i].load();
        if (!ok && g_chunk_count[i].load() > 0) ++n_plain;
        for (GpuModel* m : models) m->cw_ok_[i / 4][i % 4] = ok;
    }
    if (std::getenv("MC_STATS"))
        std::fprintf(stderr, "compressed weights: %zu escapes, %d matrices kept in BF16\n", g_exc_used.load(), n_plain);
    if (g_inexact.load() != 0)
        std::fprintf(stderr, "warning: %llu weights were not exactly representable in bf16\n",
                     static_cast<unsigned long long>(g_inexact.load()));
    for (GpuModel* m : models) {
        CK(cudaSetDevice(m->device_));
        CK(cudaDeviceSynchronize());
    }
}

}  // namespace gpu
