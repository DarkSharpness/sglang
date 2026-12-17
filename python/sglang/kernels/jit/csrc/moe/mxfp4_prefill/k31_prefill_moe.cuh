// Kimi K3.1 single-GPU (TP=1, EP=1) prefill routed MoE kernel for SM103 (GB300).
// MXFP4 weights (W13, W2) x MXFP8 activations with fused SiTU activation and MXFP8 requantization.
//
// Architecture (Spec v1.2, 6-kernel deterministic chain):
//   1. route_hist_kernel:    multi-CTA block-privatized SMEM histogram -> block_counts[num_blocks, E]
//   2. route_plan_kernel:    1 CTA (1024 threads, 1/expert), dynamic tile_N in {64, 128, 192},
//                            5 prefix sums, LPT TaskDesc queue [192 -> 128 -> 64], padding -1 fill
//   3. route_scatter_kernel: multi-CTA deterministic scatter (warp-match, zero atomics, exact token order)
//   4. fc1_mxfp4_mxfp8_situ: 2-CTA TCGen05<2> persistent (M=256, dynamic N in {64, 128, 192}, K=128),
//                            LPT + ALONG_M work queue, uniform UTCCP SFA/SFB, FP32 SiTU + exact 1/448
//                            ue8m0_round_up, 32B-sector-complete act writes + per-TaskDesc 128x4 act_sf
//   5. fc2_mxfp4_mxfp8:      2-CTA TCGen05<2> persistent (M=256, dynamic N in {64, 128, 192}, K=128),
//                            2D 2-CTA TMA for A, SFA, B (act), SFB (act_sf), 32B-sector-complete BF16 stores
//   6. moe_finalize_fuse_shared (called from Python wrapper on gemm2_out + expanded_idx_to_permuted_idx)
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace device::k31_prefill_moe {

// Fixed Kimi K3.1 model dimensions and architecture constants.
inline constexpr uint32_t kNumExperts = 896;
inline constexpr uint32_t kTopK = 16;
inline constexpr uint32_t kHidden = 3584;
inline constexpr uint32_t kInter = 3072;
inline constexpr uint32_t kTwoInter = 2 * kInter;  // 6144
inline constexpr uint32_t kMaxTokens = 65536;

inline constexpr uint32_t kTileM = 256;  // 2-CTA M=256 (128 rows per CTA)
inline constexpr uint32_t kCtaM = 128;
inline constexpr uint32_t kMaxTileN = 192;
inline constexpr uint32_t kMaxHalfN = kMaxTileN / 2;  // 96 rows of B per CTA
inline constexpr uint32_t kTileK = 128;
inline constexpr uint32_t kAtomBytes = 512;              // one 128x4 UE8M0 scale atom
inline constexpr uint32_t kWeightBoxTx = 128 * 128 / 2;  // packed global bytes for 128x128 FP4 box

inline constexpr uint32_t kFc1MTiles = kTwoInter / kTileM;  // 24
inline constexpr uint32_t kFc2MTiles = kHidden / kTileM;    // 14
inline constexpr uint32_t kFc1KStages = kHidden / kTileK;   // 28
inline constexpr uint32_t kFc2KStages = kInter / kTileK;    // 24

inline constexpr uint32_t kNumThreads = 256;
inline constexpr uint32_t kFc1EpiWgs = 2;
inline constexpr uint32_t kFc1LoadBWarps = 8;
inline constexpr uint32_t kFc1NumThreads = (4u + 4u * kFc1EpiWgs + kFc1LoadBWarps) * 32u;  // 640 (20 warps)
inline constexpr uint32_t kRouteHistThreads = 256;
inline constexpr uint32_t kRoutePlanThreads = 1024;
inline constexpr uint32_t kMaxHistBlocks = 128;
inline constexpr uint32_t kInfoDepth = 4;
inline constexpr uint32_t kStages = 7;
inline constexpr uint32_t kSmemBudget = 227 * 1024;
inline constexpr uint32_t kTmemCols = 512;
inline constexpr uint32_t kTmemSfBase = 384;  // 2 x 192 accumulator cols, then 7 x 16 = 112 SF cols (<= 512)

// Metadata word indices inside workspace meta[16].
enum MetaIdx : uint32_t {
  META_NUM_TASKS = 0,
  META_TOTAL_PADDED = 1,
  META_TOTAL_SF_ATOMS = 2,
  META_CURSOR_FC1 = 3,
  META_CURSOR_FC2 = 4,
  META_WORDS = 16,
};

using tcgen05 = device::ptx::TCGen05<2>;

// Compact 16-byte task descriptor emitted by route_plan_kernel in LPT order [192 -> 128 -> 64].
struct alignas(16) TaskDesc {
  uint32_t expert_id;      // 0..895
  uint32_t row_start;      // starting row in permuted act / gemm2_out (multiple of 64)
  uint32_t sf_atom_start;  // starting 128x4 atom index in act_sf (per K-group)
  uint16_t tile_n;         // 64, 128, or 192
  uint16_t valid_n;        // 1..tile_n
};
static_assert(sizeof(TaskDesc) == 16);

// 32-byte packet sent from CTA 0 scheduler warp to CTA 1 scheduler warp via DSMEM st.async.
struct alignas(16) SchedPkt {
  TaskDesc td;
  uint32_t m_tile;
  uint32_t active;  // 1 = valid work item, 0 = end-of-work sentinel
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(SchedPkt) == 32);

// Workspace byte layout for a given max_tokens ceiling (256B aligned, 64-bit offsets).
struct WorkspaceLayout {
  uint32_t max_tokens;
  uint32_t max_routes;
  uint32_t max_padded_rows;
  uint32_t max_tasks;
  uint32_t max_sf_atoms;

  size_t off_meta;
  size_t off_block_counts;
  size_t off_tasks;
  size_t off_permuted_to_token;
  size_t off_act;
  size_t off_act_sf;
  size_t total_bytes;

  static SGL_DEVICE_HOST constexpr size_t align256(size_t x) {
    return (x + 255u) & ~size_t{255u};
  }

  static SGL_DEVICE_HOST WorkspaceLayout compute(uint32_t max_tok) {
    WorkspaceLayout l{};
    l.max_tokens = max_tok;
    l.max_routes = max_tok * kTopK;
    l.max_padded_rows = max_tok * kTopK + kNumExperts * 64u;
    l.max_tasks = (max_tok * kTopK) / 64u + kNumExperts;
    l.max_sf_atoms = (max_tok * kTopK) / 96u + kNumExperts;

    size_t cur = 0;
    l.off_meta = cur;
    cur = align256(cur + size_t(META_WORDS) * sizeof(uint32_t));
    l.off_block_counts = cur;
    cur = align256(cur + size_t(kMaxHistBlocks) * kNumExperts * sizeof(uint32_t));
    l.off_tasks = cur;
    cur = align256(cur + size_t(l.max_tasks) * sizeof(TaskDesc));
    l.off_permuted_to_token = cur;
    cur = align256(cur + size_t(l.max_padded_rows) * sizeof(int32_t));
    l.off_act = cur;
    cur = align256(cur + size_t(l.max_padded_rows) * kInter * sizeof(uint8_t));
    l.off_act_sf = cur;
    cur = align256(cur + size_t(kFc2KStages) * l.max_sf_atoms * kAtomBytes);
    l.total_bytes = cur;
    return l;
  }
};

// Contiguous token-aligned range [start, end) of flat top-k routes for histogram/scatter block b.
SGL_DEVICE_HOST void hist_block_range(
    uint32_t b, uint32_t num_blocks, uint32_t num_tokens, uint32_t& start, uint32_t& end) {
  const uint32_t tok_per_block = (num_tokens + num_blocks - 1u) / num_blocks;
  const uint32_t tok_start = b * tok_per_block < num_tokens ? b * tok_per_block : num_tokens;
  const uint32_t tok_end = tok_start + tok_per_block < num_tokens ? tok_start + tok_per_block : num_tokens;
  start = tok_start * kTopK;
  end = tok_end * kTopK;
}

// Local 2-CTA and cluster PTX wrappers (self-contained across SGLang header revisions).
namespace ptx {

SGL_DEVICE uint32_t cluster_rank() {
  uint32_t r;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SGL_DEVICE uint32_t mapa_cta(const void* ptr, uint32_t rank) {
  const uint32_t local = device::ptx::to_shared(ptr);
  uint32_t res;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(res) : "r"(local), "r"(rank));
  return res;
}

SGL_DEVICE void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(device::ptx::to_shared(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void mbar_arrive_cluster(uint32_t bar_cluster) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster) : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx_cluster(uint32_t bar_cluster, uint32_t bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(bar_cluster), "r"(bytes)
      : "memory");
}

SGL_DEVICE void bar_cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE void bar_cluster_sync_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <typename V>
SGL_DEVICE void st_async_16b_cluster(uint32_t dst_cluster, const V& value, uint32_t bar_cluster) {
  static_assert(sizeof(V) == 16);
  ulonglong2 packed;
  __builtin_memcpy(&packed, &value, sizeof(packed));
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" ::"r"(dst_cluster),
      "l"(packed.x),
      "l"(packed.y),
      "r"(bar_cluster)
      : "memory");
}

SGL_DEVICE void
tma_load_2d_2cta(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint32_t bar_cluster) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(bar_cluster)
      : "memory");
}

SGL_DEVICE void tma_gather4_2cta(
    uint32_t dst,
    const CUtensorMap* tmap,
    int32_t x,
    int32_t r0,
    int32_t r1,
    int32_t r2,
    int32_t r3,
    uint32_t bar_cluster) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(r0),
      "r"(r1),
      "r"(r2),
      "r"(r3),
      "r"(bar_cluster)
      : "memory");
}

SGL_DEVICE float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

}  // namespace ptx

// Exact UE8M0 round-up scale for a 32-element block: 2^ceil(log2(amax / 448)).
SGL_DEVICE uint32_t ue8m0_round_up(float amax) {
  const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const uint32_t e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u);
  return min(e, 254u);
}

// Kimi K3.1 SiTU: (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25)), sigmoid(g) = 0.5 * (1 + tanh(g / 2)).
SGL_DEVICE float situ_k31(float gate, float up) {
  const float g = 2.0f * ptx::tanh_approx(gate * 0.25f) * (1.0f + ptx::tanh_approx(gate * 0.5f));
  const float u = 25.0f * ptx::tanh_approx(up * 0.04f);
  return g * u;
}

template <uint32_t N>
struct Ring {
  uint32_t stage = 0;
  uint32_t phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

// ---- Step 1-3: Deterministic 3-kernel routing chain ------------------------------------------------------------

// Kernel 1: multi-CTA block-privatized SMEM histogram -> block_counts[num_blocks, E].
template <bool kUsePDL>
__global__ __launch_bounds__(kRouteHistThreads) void route_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ block_counts,
    uint32_t num_tokens,
    uint32_t num_blocks) {
  __shared__ uint32_t s_cnt[kNumExperts];
  const uint32_t tid = threadIdx.x;
  const uint32_t b = blockIdx.x;

  for (uint32_t i = tid; i < kNumExperts; i += kRouteHistThreads) {
    s_cnt[i] = 0u;
  }
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  uint32_t start = 0;
  uint32_t end = 0;
  hist_block_range(b, num_blocks, num_tokens, start, end);
  // start and end are multiples of kTopK (16), hence multiples of 4 (16B vectorized loads).
  const uint32_t vec_start = start >> 2;
  const uint32_t vec_end = end >> 2;
  for (uint32_t vi = vec_start + tid; vi < vec_end; vi += kRouteHistThreads) {
    AlignedVector<int32_t, 4> ids;
    ids.load(topk_ids, vi);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t e = static_cast<uint32_t>(ids[j]);
      if (e < kNumExperts) {
        atomicAdd(&s_cnt[e], 1u);
      }
    }
  }
  __syncthreads();

  uint32_t* dst = block_counts + size_t(b) * kNumExperts;
  for (uint32_t i = tid; i < kNumExperts; i += kRouteHistThreads) {
    dst[i] = s_cnt[i];
  }
  PDLTriggerSecondary<kUsePDL>();
}

// Block-wide exclusive prefix sum for 1024 threads (32 warps); writes total to `total`.
SGL_DEVICE uint32_t
block_excl_scan_1024(uint32_t val, uint32_t warp_id, uint32_t lane_id, uint32_t* s_scan, uint32_t& total) {
  const uint32_t incl = warp::inclusive_sum(val, lane_id);
  if (lane_id == 31u) s_scan[warp_id] = incl;
  __syncthreads();
  const uint32_t warp_val = s_scan[lane_id];
  const uint32_t warp_prefix = warp::reduce_sum(lane_id < warp_id ? warp_val : 0u);
  total = warp::reduce_sum(warp_val);
  __syncthreads();
  return warp_prefix + incl - val;
}

// Kernel 2: 1 CTA (1024 threads, 1/expert) dynamic {64, 128, 192} tile planning + LPT TaskDesc queue.
template <bool kUsePDL>
__global__ __launch_bounds__(kRoutePlanThreads, 1) void route_plan_kernel(
    uint32_t* __restrict__ block_counts,
    TaskDesc* __restrict__ tasks,
    int32_t* __restrict__ permuted_to_token,
    uint32_t* __restrict__ meta,
    uint32_t num_blocks) {
  __shared__ uint32_t s_scan[32];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = get_lane_id();

  PDLWaitPrimary<kUsePDL>();

  uint32_t m = 0u;
  if (tid < kNumExperts) {
    for (uint32_t b = 0; b < num_blocks; ++b) {
      m += block_counts[size_t(b) * kNumExperts + tid];
    }
  }

  // Exact Spec section 5 dynamic tile planner.
  uint32_t n192 = 0u;
  uint32_t n128 = 0u;
  uint32_t n64 = 0u;
  if (m > 0u) {
    uint32_t r = m;
    if (r > 256u) {
      const uint32_t peel = (r - 257u) / 192u + 1u;
      n192 += peel;
      r -= peel * 192u;
    }
    if (r <= 64u) {
      n64 = 1u;
    } else if (r <= 128u) {
      n128 = 1u;
    } else if (r <= 192u) {
      n192 += 1u;
    } else {
      n128 = 2u;
    }
  }

  const uint32_t padded = n192 * 192u + n128 * 128u + n64 * 64u;
  const uint32_t sf_atoms = n192 * 2u + n128 + n64;

  const uint32_t nt = n192 + n128 + n64;
  const bool is_multi = (nt >= 2u);

  uint32_t total_padded = 0u;
  uint32_t total_sf = 0u;
  uint32_t tot_multi = 0u;
  uint32_t tot192 = 0u;
  uint32_t tot128 = 0u;
  uint32_t tot64 = 0u;

  const uint32_t row_base = block_excl_scan_1024(padded, warp_id, lane_id, s_scan, total_padded);
  const uint32_t sf_base = block_excl_scan_1024(sf_atoms, warp_id, lane_id, s_scan, total_sf);
  const uint32_t off_multi = block_excl_scan_1024(is_multi ? nt : 0u, warp_id, lane_id, s_scan, tot_multi);
  const uint32_t off192 = block_excl_scan_1024(!is_multi ? n192 : 0u, warp_id, lane_id, s_scan, tot192);
  const uint32_t off128 = block_excl_scan_1024(!is_multi ? n128 : 0u, warp_id, lane_id, s_scan, tot128);
  const uint32_t off64 = block_excl_scan_1024(!is_multi ? n64 : 0u, warp_id, lane_id, s_scan, tot64);

  if (tid < kNumExperts) {
    // Convert block_counts[b, e] in place to exclusive permuted row start for block b.
    uint32_t running = row_base;
    for (uint32_t b = 0; b < num_blocks; ++b) {
      const size_t idx = size_t(b) * kNumExperts + tid;
      const uint32_t c = block_counts[idx];
      block_counts[idx] = running;
      running += c;
    }
    // Fill padding slots [row_base + m, row_base + padded) with -1 (at most 63 slots per expert).
    for (uint32_t p = m; p < padded; ++p) {
      permuted_to_token[row_base + p] = -1;
    }
    // Emit TaskDesc queue in expert-contiguous LPT order:
    // [multi-tile experts (all tiles of e contiguous)] -> [single 192] -> [single 128] -> [single 64].
    if (m > 0u) {
      uint32_t row = row_base;
      uint32_t sfa = sf_base;
      uint32_t rem = m;
      uint32_t cur =
          is_multi ? off_multi
                   : (tot_multi + (n192 ? off192 : (n128 ? (tot192 + off128) : (tot192 + tot128 + off64))));
      for (uint32_t i = 0; i < n192; ++i) {
        const uint32_t v = min(192u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 192u, static_cast<uint16_t>(v)};
        row += 192u;
        sfa += 2u;
        rem -= v;
      }
      for (uint32_t i = 0; i < n128; ++i) {
        const uint32_t v = min(128u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 128u, static_cast<uint16_t>(v)};
        row += 128u;
        sfa += 1u;
        rem -= v;
      }
      for (uint32_t i = 0; i < n64; ++i) {
        const uint32_t v = min(64u, rem);
        tasks[cur++] = TaskDesc{tid, row, sfa, 64u, static_cast<uint16_t>(v)};
        row += 64u;
        sfa += 1u;
        rem -= v;
      }
    }
  }

  if (tid == 0u) {
    meta[META_NUM_TASKS] = tot_multi + tot192 + tot128 + tot64;
    meta[META_TOTAL_PADDED] = total_padded;
    meta[META_TOTAL_SF_ATOMS] = total_sf;
    meta[META_CURSOR_FC1] = 0u;
    meta[META_CURSOR_FC2] = 0u;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel 3: multi-CTA deterministic scatter using warp-match (zero atomics, exact (token, k) order).
template <bool kUsePDL>
__global__ __launch_bounds__(kRouteHistThreads) void route_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ block_offsets,
    int32_t* __restrict__ permuted_to_token,
    int32_t* __restrict__ expanded_to_permuted,
    uint32_t num_tokens,
    uint32_t num_blocks) {
  __shared__ uint32_t s_cursor[kNumExperts];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = get_lane_id();
  const uint32_t b = blockIdx.x;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t* src_off = block_offsets + size_t(b) * kNumExperts;
  for (uint32_t i = tid; i < kNumExperts; i += kRouteHistThreads) {
    s_cursor[i] = src_off[i];
  }
  __syncthreads();

  uint32_t start = 0;
  uint32_t end = 0;
  hist_block_range(b, num_blocks, num_tokens, start, end);

  for (uint32_t chunk = start; chunk < end; chunk += kRouteHistThreads) {
    const uint32_t idx = chunk + tid;
    const bool in = idx < end;
    const int32_t raw_id = in ? topk_ids[idx] : -1;
    const uint32_t e = static_cast<uint32_t>(raw_id);
    const bool valid = in && (e < kNumExperts);
    // Distinct out-of-range keys for invalid lanes so they never match each other or valid experts.
    const uint32_t key = valid ? e : (kNumExperts + lane_id);
    const uint32_t match = __match_any_sync(warp::kFullMask, key);
    const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(match)) - 1);
    const uint32_t rank = static_cast<uint32_t>(__popc(match & ((1u << lane_id) - 1u)));
    const uint32_t cnt = static_cast<uint32_t>(__popc(match));

    uint32_t perm_pos = 0u;
    // Sequential warp turns preserve exact (token, k) ordering without any atomics.
    constexpr uint32_t kNumWarps = kRouteHistThreads / 32u;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      if (warp_id == w) {
        uint32_t base = 0u;
        if (valid && lane_id == leader) {
          base = s_cursor[key];
          s_cursor[key] = base + cnt;
        }
        base = __shfl_sync(warp::kFullMask, base, static_cast<int>(leader));
        if (valid) {
          perm_pos = base + rank;
        }
      }
      __syncthreads();
    }

    if (in) {
      expanded_to_permuted[idx] = valid ? static_cast<int32_t>(perm_pos) : -1;
      if (valid) {
        permuted_to_token[perm_pos] = static_cast<int32_t>(idx / kTopK);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ---- Step 4: 2-CTA Persistent FC1 (MXFP4 W13 x MXFP8 X -> SiTU -> MXFP8 act + 128x4 act_sf) --------------------

enum Role {
  WARP_TMA = 0,
  WARP_MMA = 1,
  WARP_SCHED = 2,
  WARP_SF = 3,
  WARP_EPI_START = 4,
};

// Named barriers for the 4 epilogue warps (0 is __syncthreads): 1,2 for quant block pairs, 3 for all 4 warps.
enum EpiBar {
  BAR_EPI_PAIR = 1,
  BAR_EPI_ALL = 3,
};

struct Fc1Params {
  const uint8_t* __restrict__ x_sf;              // [T, 112] UE8M0
  const int32_t* __restrict__ permuted_to_token;  // [max_padded_rows], -1 for padding
  const TaskDesc* __restrict__ tasks;            // [max_tasks]
  uint32_t* __restrict__ meta;                   // [META_WORDS]
  uint8_t* __restrict__ act;                     // [max_padded_rows, 3072] FP8 E4M3
  uint8_t* __restrict__ act_sf;                  // [24, max_sf_atoms, 512] UE8M0 128x4 atoms
  uint32_t max_sf_atoms;
};

struct Fc1Smem {
  static constexpr uint32_t kABoxBytes = kCtaM * kTileK;      // 16384 B
  static constexpr uint32_t kBBoxBytes = kMaxHalfN * kTileK;  // 12288 B
  static constexpr uint32_t kSlotBytes = 30720u;              // 16384 + 12288 + 512 + 1024 + 512 pad (1024B mult)
  static_assert(kSlotBytes % 1024 == 0);
  static_assert(kABoxBytes + kBBoxBytes + kAtomBytes + 2 * kAtomBytes <= kSlotBytes);

  struct Info {
    TaskDesc td;
    uint32_t m_tile;
    uint32_t active;
    uint32_t pad0;
    uint32_t pad1;
    int32_t tok[kMaxTileN];
  };

  uint8_t slots[kStages][kSlotBytes];
  alignas(16) uint8_t epi_act[kFc1EpiWgs][32][64];  // 2 WGs x 32 tokens x 64 ch = 4 KiB staging for STG.128
  Info info[kInfoDepth];
  SchedPkt sched_pkt[kInfoDepth];
  float amax[kFc1EpiWgs][4][32];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t tmem_full[2];
  uint64_t tmem_empty[2];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint64_t sched_full[kInfoDepth];
  uint64_t sched_empty[kInfoDepth];
  uint32_t tmem_base;

  SGL_DEVICE uint8_t* a(uint32_t s) {
    return slots[s];
  }
  SGL_DEVICE uint8_t* b(uint32_t s) {
    return slots[s] + kABoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes;
  }
  SGL_DEVICE uint8_t* sfb(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes + kAtomBytes;
  }
};
static_assert(sizeof(Fc1Smem) + 1024 <= kSmemBudget, "Fc1Smem exceeds 227 KiB budget");

template <bool kUsePDL>
__global__ __launch_bounds__(kFc1NumThreads, 1) void fc1_mxfp4_mxfp8_situ(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w13_sf,
    const __grid_constant__ CUtensorMap tmap_x,
    const Fc1Params p) {
  using Desc = device::ptx::TCGen05Common;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Fc1Smem& smem =
      *reinterpret_cast<Fc1Smem*>(smem_raw + ((1024u - (device::ptx::to_shared(smem_raw) & 1023u)) & 1023u));

  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = __shfl_sync(warp::kFullMask, ptx::cluster_rank(), 0);
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  // Prologue: TMEM alloc (both CTAs), mbarrier init, tensormap prefetch.
  if (warp_id == 3u) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == 1u && lane_id == 0u) {
    for (uint32_t s = 0; s < kStages; ++s) {
      device::ptx::mbar_init(&smem.full[s], 4u + 2u * kFc1LoadBWarps);  // 2 TMA + 2*8 LoadB + 2 SF
      device::ptx::mbar_init(&smem.empty[s], 1u);                       // CTA0 MMA commit_multicast(0x3)
    }
    for (uint32_t i = 0; i < 2u; ++i) {
      device::ptx::mbar_init(&smem.tmem_full[i], 1u);                // CTA0 MMA commit_multicast(0x3)
      device::ptx::mbar_init(&smem.tmem_empty[i], 8u * kFc1EpiWgs);  // 4*kFc1EpiWgs epi warps x 2 CTAs
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      device::ptx::mbar_init(&smem.info_full[i], 1u);
      device::ptx::mbar_init(&smem.info_empty[i], (cta_rank == 0u ? 3u : 2u) + kFc1EpiWgs + kFc1LoadBWarps);
      device::ptx::mbar_init(&smem.sched_full[i], 1u);
      device::ptx::mbar_init(&smem.sched_empty[i], 1u);
    }
    device::ptx::fence_barrier_init();
  } else if (warp_id == 0u && lane_id == 0u) {
    device::ptx::prefetch_tensormap(&tmap_w13);
    device::ptx::prefetch_tensormap(&tmap_w13_sf);
    device::ptx::prefetch_tensormap(&tmap_x);
  }

  PDLWaitPrimary<kUsePDL>();
  ptx::bar_cluster_sync_relaxed();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_tasks = p.meta[META_NUM_TASKS];
  const uint32_t total_work = num_tasks * kFc1MTiles;

  if (warp_id == WARP_TMA) {
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t e = inf.td.expert_id;
        const uint32_t m_tile = inf.m_tile;
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        iring.advance();
        const uint32_t m_128 = m_tile * 2u + cta_rank;
        const int32_t y_w = static_cast<int32_t>(e * kTwoInter + m_128 * kCtaM);
        const int32_t y_sf_base = static_cast<int32_t>((e * (kTwoInter / kCtaM) + m_128) * kFc1KStages);
        const uint32_t tx_bytes = kWeightBoxTx + kAtomBytes;

        for (uint32_t st = 0; st < kFc1KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
          const uint32_t a_dst = device::ptx::to_shared(smem.a(ring.stage));
          const uint32_t sfa_dst = device::ptx::to_shared(smem.sfa(ring.stage));
          const int32_t x_coord = static_cast<int32_t>(st * kTileK);

          ptx::mbar_arrive_expect_tx_cluster(bar0, tx_bytes);
          ptx::tma_load_2d_2cta(a_dst, &tmap_w13, x_coord, y_w, bar0);
          ptx::tma_load_2d_2cta(sfa_dst, &tmap_w13_sf, 0, y_sf_base + static_cast<int32_t>(st), bar0);
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_SCHED) {
    Ring<kInfoDepth> iring;
    uint32_t next_work = cluster_id;
    while (true) {
      SchedPkt pkt{};
      if (cta_rank == 0u) {
        if (warp::elect_one_lane()) {
          if (next_work < total_work) {
            const uint32_t task_id = next_work / kFc1MTiles;
            const uint32_t m_tile = next_work % kFc1MTiles;
            pkt.td = p.tasks[task_id];
            pkt.m_tile = m_tile;
            pkt.active = 1u;
            next_work = num_clusters + atomicAdd(&p.meta[META_CURSOR_FC1], 1u);
          } else {
            pkt.active = 0u;
          }
          // Send SchedPkt to CTA 1 via DSMEM st.async.
          ptx::mbar_wait_cluster(&smem.sched_empty[iring.stage], iring.phase ^ 1u);
          const uint32_t remote_bar = ptx::mapa_cta(&smem.sched_full[iring.stage], 1u);
          const uint32_t remote_pkt = ptx::mapa_cta(&smem.sched_pkt[iring.stage], 1u);
          const uint4 hi{pkt.m_tile, pkt.active, 0u, 0u};
          ptx::mbar_arrive_expect_tx_cluster(remote_bar, sizeof(SchedPkt));
          ptx::st_async_16b_cluster(remote_pkt, pkt.td, remote_bar);
          ptx::st_async_16b_cluster(remote_pkt + 16u, hi, remote_bar);
          smem.sched_pkt[iring.stage].td = pkt.td;
          smem.sched_pkt[iring.stage].m_tile = pkt.m_tile;
          smem.sched_pkt[iring.stage].active = pkt.active;
        }
        __syncwarp();
        pkt = smem.sched_pkt[iring.stage];
      } else {
        ptx::mbar_wait_cluster(&smem.sched_full[iring.stage], iring.phase);
        pkt = smem.sched_pkt[iring.stage];
        __syncwarp();
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.sched_empty[iring.stage], 0u));
        }
      }

      device::ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      auto& inf = smem.info[iring.stage];
      if (lane_id == 0u) {
        inf.td = pkt.td;
        inf.m_tile = pkt.m_tile;
        inf.active = pkt.active;
      }
      if (pkt.active != 0u) {
        const uint32_t tile_n = pkt.td.tile_n;
        const uint32_t row_start = pkt.td.row_start;
        for (uint32_t i = lane_id; i < tile_n; i += 32u) {
          inf.tok[i] = p.permuted_to_token[row_start + i];
        }
      }
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_full[iring.stage]);
      }
      iring.advance();
      if (pkt.active == 0u) break;
    }
  } else if (warp_id == WARP_SF) {
    // Single SF warp with coalesced uint4 (STS.128) + uint2 (STS.64) SMEM writes into 128x4 atoms.
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.active == 0u) break;
      const uint32_t tile_n = inf.td.tile_n;
      const uint32_t num_sub = tile_n >> 5;  // 2, 4, or 6 groups of 32 tokens
      int32_t tok[6];
#pragma unroll
      for (uint32_t g = 0; g < 6u; ++g) {
        tok[g] = (g < num_sub) ? inf.tok[(g << 5) + lane_id] : -1;
      }
      __syncwarp();
      if (lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();

      // 28 K-stages = 7 chunks of 4 stages (16B vectorized x_sf loads per token).
      constexpr uint32_t kSfChunks = kFc1KStages / 4u;  // 7
      for (uint32_t ch = 0; ch < kSfChunks; ++ch) {
        AlignedVector<uint32_t, 4> sf[6];
#pragma unroll
        for (uint32_t g = 0; g < 6u; ++g) {
          if (g < num_sub && tok[g] >= 0) {
            sf[g].load(p.x_sf + size_t(tok[g]) * (kHidden / 32u), ch);
          } else {
            sf[g].fill(0u);
          }
        }
#pragma unroll
        for (uint32_t sub = 0; sub < 4u; ++sub) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          uint8_t* dst_sfb = smem.sfb(ring.stage);
          if (num_sub >= 4u) {
            *reinterpret_cast<uint4*>(dst_sfb + lane_id * 16u) =
                make_uint4(sf[0][sub], sf[1][sub], sf[2][sub], sf[3][sub]);
            if (num_sub == 6u) {
              *reinterpret_cast<uint2*>(dst_sfb + kAtomBytes + lane_id * 16u) = make_uint2(sf[4][sub], sf[5][sub]);
            }
          } else {
            *reinterpret_cast<uint2*>(dst_sfb + lane_id * 16u) = make_uint2(sf[0][sub], sf[1][sub]);
          }
          device::ptx::fence_proxy_async_shared();
          __syncwarp();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.full[ring.stage], 0u));
          }
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_MMA) {
    // Only CTA 0 issues 2-CTA tcgen05.cp, tcgen05.mma, and commit_multicast.
    if (cta_rank == 0u) {
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      Ring<2> acc;
      Desc::MxInstrDesc idesc_base{};
      idesc_base.a_format = 5;      // E2M1
      idesc_base.b_format = 0;      // E4M3
      idesc_base.scale_format = 1;  // UE8M0
      idesc_base.m_dim = kTileM >> 4;

      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t tile_n = inf.td.tile_n;
        if (lane_id == 0u) {
          device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        }
        iring.advance();

        ptx::mbar_wait_cluster(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
        tcgen05::fence_after_thread_sync();
        const uint32_t taddr_d = tmem_base + acc.stage * kMaxTileN;
        Desc::MxInstrDesc idesc = idesc_base;
        idesc.n_dim = tile_n >> 3;
        const bool two_sfb = (tile_n == 192u);

        for (uint32_t st = 0; st < kFc1KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.full[ring.stage], ring.phase);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            const uint32_t sfa_col = tmem_base + kTmemSfBase + ring.stage * 16u;
            const uint32_t sfb_col = sfa_col + 8u;
            tcgen05::cp_32x128b_warpx4(sfa_col, Desc::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
            tcgen05::cp_32x128b_warpx4(sfb_col, Desc::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
            if (two_sfb) {
              tcgen05::cp_32x128b_warpx4(
                  sfb_col + 4u, Desc::make_desc_sf_chunk(smem.sfb(ring.stage) + kAtomBytes).bits);
            }
            const auto a0 = Desc::make_desc_kmajor_sw128(smem.a(ring.stage));
            const auto b0 = Desc::make_desc_kmajor_sw128(smem.b(ring.stage));
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
              const auto a = a0.advance_bytes(kk * 32u);
              const auto b = b0.advance_bytes(kk * 32u);
              tcgen05::mma_mxf8_ss(
                  taddr_d, a.bits, b.bits, idesc.with_sf_id(kk).bits, sfa_col, sfb_col, (st | kk) != 0u);
            }
            tcgen05::commit_multicast(&smem.empty[ring.stage], 0x3u);
          }
          ring.advance();
        }
        if (warp::elect_one_lane()) {
          tcgen05::commit_multicast(&smem.tmem_full[acc.stage], 0x3u);
        }
        acc.advance();
      }
    }
  } else if (warp_id >= WARP_EPI_START && warp_id < (WARP_EPI_START + 4u * kFc1EpiWgs)) {
    // 2 independent epilogue warp-groups (warps 4..7 and 8..11; warp_id % 4 == q matches TMEM row groups).
    const uint32_t epi_w = warp_id - WARP_EPI_START;
    const uint32_t wg = epi_w >> 2;      // 0 or 1
    const uint32_t q = epi_w & 3u;       // 0..3
    const uint32_t blk = q >> 1;         // 0 or 1 (32-channel quant block)
    const bool is_up = (lane_id & 8u) == 0u;
    const uint32_t ch_q = 16u * q + 2u * (lane_id & 7u) + (lane_id >> 4);
    const uint32_t k_sub = cta_rank * 2u + blk;  // 0..3 within k_group = m_tile
    const uint32_t epi_tid = (q << 5) + lane_id;
    const uint32_t flush_row = epi_tid >> 2;  // 0..31
    const uint32_t flush_v16 = epi_tid & 3u;  // 0..3 (4 x 16B = 64B row)
    const uint32_t pair_lane_bit = (lane_id >> 3) & 1u;
    const uint32_t bar_pair = 1u + wg * 3u + blk;
    const uint32_t bar_all = 3u + wg * 3u;

    Ring<2> acc;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t active = inf.active;
      const TaskDesc td = inf.td;
      const uint32_t m_tile = inf.m_tile;
      device::ptx::bar_sync(bar_all, 128u);
      if (q == 0u && lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (active == 0u) break;

      ptx::mbar_wait_cluster(&smem.tmem_full[acc.stage], acc.phase);
      tcgen05::fence_after_thread_sync();
      const uint32_t taddr_base = tmem_base + acc.stage * kMaxTileN + ((q * 32u) << 16);
      const uint32_t valid_subs = (td.valid_n + 31u) >> 5;
      const uint32_t ch_base = (m_tile * 2u + cta_rank) * 64u;
      bool tmem_released = false;

      uint32_t my_last_valid_sub = 99u;
      for (uint32_t s = wg; s < valid_subs; s += kFc1EpiWgs) {
        my_last_valid_sub = s;
      }
      if (my_last_valid_sub == 99u) {
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
        }
        tmem_released = true;
      }

      for (uint32_t sub = wg; sub < valid_subs; sub += kFc1EpiWgs) {
        const uint32_t sub_base = sub << 5;

        float d[32];
        tcgen05::ld_32x32b<32>(taddr_base + sub_base, d);
        if (sub == my_last_valid_sub) {
          tcgen05::wait_ld();
          tcgen05::fence_before_thread_sync();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
          }
          tmem_released = true;
        }

        // Pass 1: Pair-token 32-lane full utilization (4-pair ILP batches, zero divergence, butterfly amax).
        float val[16];
#pragma unroll
        for (uint32_t kg = 0; kg < 16u; kg += 4u) {
          if (sub_base + (kg << 1) < td.valid_n) {
            float v[4];
#pragma unroll
            for (uint32_t bi = 0; bi < 4u; ++bi) {
              const uint32_t k = kg + bi;
              const float d_even = d[2u * k];
              const float d_odd = d[2u * k + 1u];
              const float recv = __shfl_xor_sync(warp::kFullMask, is_up ? d_odd : d_even, 8);
              const float my_g = is_up ? recv : d_odd;
              const float my_u = is_up ? d_even : recv;
              v[bi] = situ_k31(my_g, my_u);
            }
#pragma unroll
            for (uint32_t bi = 0; bi < 4u; ++bi) {
              float m = fabsf(v[bi]);
              m = fmaxf(m, __shfl_xor_sync(warp::kFullMask, m, 1));
              m = fmaxf(m, __shfl_xor_sync(warp::kFullMask, m, 2));
              m = fmaxf(m, __shfl_xor_sync(warp::kFullMask, m, 4));
              m = fmaxf(m, __shfl_xor_sync(warp::kFullMask, m, 16));
              if ((lane_id & 23u) == 0u) {
                smem.amax[wg][q][2u * (kg + bi) + pair_lane_bit] = m;
              }
              val[kg + bi] = v[bi];
            }
          } else {
#pragma unroll
            for (uint32_t bi = 0; bi < 4u; ++bi) {
              val[kg + bi] = 0.0f;
            }
          }
        }
        device::ptx::bar_sync(bar_pair, 64u);

        // Compute UE8M0 scale byte for token (sub_base + lane_id).
        const uint32_t tok_n = sub_base + lane_id;
        const bool tok_valid = tok_n < td.valid_n;
        const uint32_t sb =
            tok_valid
                ? ue8m0_round_up(fmaxf(smem.amax[wg][2u * blk][lane_id], smem.amax[wg][2u * blk + 1u][lane_id]))
                : 0u;
        const float inv_lane = tok_valid ? __uint_as_float((254u - sb) << 23) : 0.0f;

        if (tok_valid && (q & 1u) == 0u) {
          const uint32_t atom_local = sub >> 2;
          const uint32_t sub_q = sub & 3u;
          const size_t sf_idx = (size_t(m_tile) * p.max_sf_atoms + td.sf_atom_start + atom_local) * kAtomBytes +
                                size_t(lane_id) * 16u + sub_q * 4u + k_sub;
          p.act_sf[sf_idx] = static_cast<uint8_t>(sb);
        }

        // Pass 2: Packed fp8x2 quantization + conflict-free STS.32 into epi_act[wg][32][64] (branchless).
#pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
          const uint32_t tok_local = (k << 1) + pair_lane_bit;
          const float inv = __shfl_sync(warp::kFullMask, inv_lane, static_cast<int>(tok_local));
          const float s0 = val[k] * inv;
          const float s1 = __shfl_xor_sync(warp::kFullMask, s0, 16);
          const uint16_t b2 = __nv_fp8x2_e4m3(make_float2(s0, s1)).__x;
          const uint16_t b2_hi = __shfl_xor_sync(warp::kFullMask, b2, 1);
          if ((lane_id & 17u) == 0u) {
            const uint32_t b4 = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b2_hi) << 16);
            *reinterpret_cast<uint32_t*>(&smem.epi_act[wg][tok_local][ch_q]) = b4;
          }
        }
        device::ptx::bar_sync(bar_all, 128u);

        // Coalesced 16B vectorized STG.128 flush (valid rows only).
        if (sub_base + flush_row < td.valid_n) {
          AlignedVector<uint32_t, 4> vec;
          vec.load(&smem.epi_act[wg][flush_row][0], flush_v16);
          vec.store(p.act + size_t(td.row_start + sub_base + flush_row) * kInter + ch_base, flush_v16);
        }
        if (sub + kFc1EpiWgs < valid_subs) {
          device::ptx::bar_sync(bar_all, 128u);
        }
      }
      if (!tmem_released) {
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
        }
      }
      acc.advance();
    }
  } else {
    // Dedicated Load-B warps (kFc1LoadBWarps = 6): split gather4 groups with 0-byte stack registers.
    if (warp::elect_one_lane()) {
      constexpr uint32_t kMaxGroupsPerWarp = (24u + kFc1LoadBWarps - 1u) / kFc1LoadBWarps;
      const uint32_t bw = warp_id - (WARP_EPI_START + 4u * kFc1EpiWgs);
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t tile_n = inf.td.tile_n;
        const uint32_t half_n = tile_n >> 1;
        const uint32_t col_off = cta_rank * half_n;
        const uint32_t num_groups = half_n >> 2;  // 8, 16, or 24
        int32_t r0[kMaxGroupsPerWarp], r1[kMaxGroupsPerWarp], r2[kMaxGroupsPerWarp], r3[kMaxGroupsPerWarp];
        uint32_t my_cnt = 0u;
#pragma unroll
        for (uint32_t i = 0; i < kMaxGroupsPerWarp; ++i) {
          const uint32_t g = bw + i * kFc1LoadBWarps;
          if (g < num_groups) {
            const uint32_t base = col_off + (g << 2);
            r0[i] = inf.tok[base + 0u];
            r1[i] = inf.tok[base + 1u];
            r2[i] = inf.tok[base + 2u];
            r3[i] = inf.tok[base + 3u];
            ++my_cnt;
          }
        }
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        iring.advance();

        const uint32_t my_tx = my_cnt << 9;
        for (uint32_t st = 0; st < kFc1KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
          const uint32_t b_dst = device::ptx::to_shared(smem.b(ring.stage));
          const int32_t x_coord = static_cast<int32_t>(st * kTileK);
          ptx::mbar_arrive_expect_tx_cluster(bar0, my_tx);
#pragma unroll
          for (uint32_t i = 0; i < kMaxGroupsPerWarp; ++i) {
            const uint32_t g = bw + i * kFc1LoadBWarps;
            if (g < num_groups) {
              ptx::tma_gather4_2cta(b_dst + (g << 9), &tmap_x, x_coord, r0[i], r1[i], r2[i], r3[i], bar0);
            }
          }
          ring.advance();
        }
      }
    }
  }

  // Teardown: cluster sync -> paired 2-CTA TMEM dealloc -> trailing cluster sync -> late PDL trigger.
  ptx::bar_cluster_sync_release();
  if (warp_id == 3u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
  ptx::bar_cluster_sync_relaxed();
  PDLTriggerSecondary<kUsePDL>();
}

// ---- Step 5: 2-CTA Persistent FC2 (MXFP4 W2 x MXFP8 act -> BF16 gemm2_out) -------------------------------------

struct Fc2Params {
  const TaskDesc* __restrict__ tasks;  // [max_tasks]
  uint32_t* __restrict__ meta;         // [META_WORDS]
  bf16_t* __restrict__ gemm2_out;      // [max_padded_rows, 3584] BF16
  uint32_t max_sf_atoms;
};

struct Fc2Smem {
  static constexpr uint32_t kABoxBytes = kCtaM * kTileK;      // 16384 B
  static constexpr uint32_t kBBoxBytes = kMaxHalfN * kTileK;  // 12288 B
  static constexpr uint32_t kSlotBytes = 30720u;              // 30 KiB (1024B mult)
  static_assert(kSlotBytes % 1024 == 0);

  uint8_t slots[kStages][kSlotBytes];
  alignas(16) bf16_t epi_bf16[32][kCtaM];  // 32 tokens x 128 BF16 = 8 KiB staging for 32B-complete STG.128
  SchedPkt info[kInfoDepth];
  SchedPkt sched_pkt[kInfoDepth];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t tmem_full[2];
  uint64_t tmem_empty[2];
  uint64_t info_full[kInfoDepth];
  uint64_t info_empty[kInfoDepth];
  uint64_t sched_full[kInfoDepth];
  uint64_t sched_empty[kInfoDepth];
  uint32_t tmem_base;

  SGL_DEVICE uint8_t* a(uint32_t s) {
    return slots[s];
  }
  SGL_DEVICE uint8_t* b(uint32_t s) {
    return slots[s] + kABoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes;
  }
  SGL_DEVICE uint8_t* sfb(uint32_t s) {
    return slots[s] + kABoxBytes + kBBoxBytes + kAtomBytes;
  }
};
static_assert(sizeof(Fc2Smem) + 1024 <= kSmemBudget, "Fc2Smem exceeds 227 KiB budget");

template <bool kUsePDL>
__global__ __launch_bounds__(kNumThreads, 1) void fc2_mxfp4_mxfp8(
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_w2_sf,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_act_sf,
    const Fc2Params p) {
  using Desc = device::ptx::TCGen05Common;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Fc2Smem& smem =
      *reinterpret_cast<Fc2Smem*>(smem_raw + ((1024u - (device::ptx::to_shared(smem_raw) & 1023u)) & 1023u));

  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x >> 5, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t cta_rank = __shfl_sync(warp::kFullMask, ptx::cluster_rank(), 0);
  const uint32_t cluster_id = blockIdx.x >> 1;
  const uint32_t num_clusters = gridDim.x >> 1;

  if (warp_id == 3u) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == 1u && lane_id == 0u) {
    for (uint32_t s = 0; s < kStages; ++s) {
      device::ptx::mbar_init(&smem.full[s], 2u);   // CTA0 TMA + CTA1 TMA
      device::ptx::mbar_init(&smem.empty[s], 1u);  // CTA0 MMA commit_multicast(0x3)
    }
    for (uint32_t i = 0; i < 2u; ++i) {
      device::ptx::mbar_init(&smem.tmem_full[i], 1u);   // CTA0 MMA commit_multicast(0x3)
      device::ptx::mbar_init(&smem.tmem_empty[i], 8u);  // 4 epi warps CTA0 + 4 epi warps CTA1
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      device::ptx::mbar_init(&smem.info_full[i], 1u);
      device::ptx::mbar_init(&smem.info_empty[i], cta_rank == 0u ? 3u : 2u);
      device::ptx::mbar_init(&smem.sched_full[i], 1u);
      device::ptx::mbar_init(&smem.sched_empty[i], 1u);
    }
    device::ptx::fence_barrier_init();
  } else if (warp_id == 0u && lane_id == 0u) {
    device::ptx::prefetch_tensormap(&tmap_w2);
    device::ptx::prefetch_tensormap(&tmap_w2_sf);
    device::ptx::prefetch_tensormap(&tmap_act);
    device::ptx::prefetch_tensormap(&tmap_act_sf);
  }

  PDLWaitPrimary<kUsePDL>();
  ptx::bar_cluster_sync_relaxed();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_tasks = p.meta[META_NUM_TASKS];
  const uint32_t total_work = num_tasks * kFc2MTiles;

  if (warp_id == WARP_TMA) {
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const SchedPkt inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        iring.advance();

        const uint32_t e = inf.td.expert_id;
        const uint32_t m_tile = inf.m_tile;
        const uint32_t tile_n = inf.td.tile_n;
        const uint32_t half_n = tile_n >> 1;          // 32, 64, or 96
        const uint32_t num_b_boxes = half_n >> 5;     // 1, 2, or 3 boxes of {128, 32}
        const bool two_sfb = (tile_n == 192u);
        const uint32_t num_sfb_atoms = two_sfb ? 2u : 1u;
        const uint32_t m_128 = m_tile * 2u + cta_rank;
        const int32_t y_w = static_cast<int32_t>(e * kHidden + m_128 * kCtaM);
        const int32_t y_sfa_base = static_cast<int32_t>((e * (kHidden / kCtaM) + m_128) * kFc2KStages);
        const int32_t y_act_base = static_cast<int32_t>(inf.td.row_start + cta_rank * half_n);
        const uint32_t tx_bytes = kWeightBoxTx + kAtomBytes + half_n * kTileK + num_sfb_atoms * kAtomBytes;

        for (uint32_t st = 0; st < kFc2KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.empty[ring.stage], ring.phase ^ 1u);
          const uint32_t bar0 = ptx::mapa_cta(&smem.full[ring.stage], 0u);
          const uint32_t a_dst = device::ptx::to_shared(smem.a(ring.stage));
          const uint32_t b_dst = device::ptx::to_shared(smem.b(ring.stage));
          const uint32_t sfa_dst = device::ptx::to_shared(smem.sfa(ring.stage));
          const uint32_t sfb_dst = device::ptx::to_shared(smem.sfb(ring.stage));
          const int32_t x_coord = static_cast<int32_t>(st * kTileK);
          const int32_t y_sfb = static_cast<int32_t>(st * p.max_sf_atoms + inf.td.sf_atom_start);

          ptx::mbar_arrive_expect_tx_cluster(bar0, tx_bytes);
          ptx::tma_load_2d_2cta(a_dst, &tmap_w2, x_coord, y_w, bar0);
          ptx::tma_load_2d_2cta(sfa_dst, &tmap_w2_sf, 0, y_sfa_base + static_cast<int32_t>(st), bar0);
          for (uint32_t bb = 0; bb < num_b_boxes; ++bb) {
            ptx::tma_load_2d_2cta(b_dst + bb * (32u * kTileK), &tmap_act, x_coord, y_act_base + int32_t(bb * 32u), bar0);
          }
          ptx::tma_load_2d_2cta(sfb_dst, &tmap_act_sf, 0, y_sfb, bar0);
          if (two_sfb) {
            ptx::tma_load_2d_2cta(sfb_dst + kAtomBytes, &tmap_act_sf, 0, y_sfb + 1, bar0);
          }
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_SCHED) {
    Ring<kInfoDepth> iring;
    uint32_t next_work = cluster_id;
    while (true) {
      SchedPkt pkt{};
      if (cta_rank == 0u) {
        if (warp::elect_one_lane()) {
          if (next_work < total_work) {
            const uint32_t task_id = next_work / kFc2MTiles;
            const uint32_t m_tile = next_work % kFc2MTiles;
            pkt.td = p.tasks[task_id];
            pkt.m_tile = m_tile;
            pkt.active = 1u;
            next_work = num_clusters + atomicAdd(&p.meta[META_CURSOR_FC2], 1u);
          } else {
            pkt.active = 0u;
          }
          ptx::mbar_wait_cluster(&smem.sched_empty[iring.stage], iring.phase ^ 1u);
          const uint32_t remote_bar = ptx::mapa_cta(&smem.sched_full[iring.stage], 1u);
          const uint32_t remote_pkt = ptx::mapa_cta(&smem.sched_pkt[iring.stage], 1u);
          const uint4 hi{pkt.m_tile, pkt.active, 0u, 0u};
          ptx::mbar_arrive_expect_tx_cluster(remote_bar, sizeof(SchedPkt));
          ptx::st_async_16b_cluster(remote_pkt, pkt.td, remote_bar);
          ptx::st_async_16b_cluster(remote_pkt + 16u, hi, remote_bar);
          smem.sched_pkt[iring.stage].td = pkt.td;
          smem.sched_pkt[iring.stage].m_tile = pkt.m_tile;
          smem.sched_pkt[iring.stage].active = pkt.active;
        }
        __syncwarp();
        pkt = smem.sched_pkt[iring.stage];
      } else {
        ptx::mbar_wait_cluster(&smem.sched_full[iring.stage], iring.phase);
        pkt = smem.sched_pkt[iring.stage];
        __syncwarp();
        if (lane_id == 0u) {
          ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.sched_empty[iring.stage], 0u));
        }
      }

      device::ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1u);
      if (lane_id == 0u) {
        smem.info[iring.stage] = pkt;
        device::ptx::mbar_arrive(&smem.info_full[iring.stage]);
      }
      iring.advance();
      if (pkt.active == 0u) break;
    }
  } else if (warp_id == WARP_MMA) {
    if (cta_rank == 0u) {
      Ring<kStages> ring;
      Ring<kInfoDepth> iring;
      Ring<2> acc;
      Desc::MxInstrDesc idesc_base{};
      idesc_base.a_format = 5;      // E2M1
      idesc_base.b_format = 0;      // E4M3
      idesc_base.scale_format = 1;  // UE8M0
      idesc_base.m_dim = kTileM >> 4;

      while (true) {
        device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const auto& inf = smem.info[iring.stage];
        if (inf.active == 0u) break;
        const uint32_t tile_n = inf.td.tile_n;
        if (lane_id == 0u) {
          device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        }
        iring.advance();

        ptx::mbar_wait_cluster(&smem.tmem_empty[acc.stage], acc.phase ^ 1u);
        tcgen05::fence_after_thread_sync();
        const uint32_t taddr_d = tmem_base + acc.stage * kMaxTileN;
        Desc::MxInstrDesc idesc = idesc_base;
        idesc.n_dim = tile_n >> 3;
        const bool two_sfb = (tile_n == 192u);

        for (uint32_t st = 0; st < kFc2KStages; ++st) {
          ptx::mbar_wait_cluster(&smem.full[ring.stage], ring.phase);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            const uint32_t sfa_col = tmem_base + kTmemSfBase + ring.stage * 16u;
            const uint32_t sfb_col = sfa_col + 8u;
            tcgen05::cp_32x128b_warpx4(sfa_col, Desc::make_desc_sf_chunk(smem.sfa(ring.stage)).bits);
            tcgen05::cp_32x128b_warpx4(sfb_col, Desc::make_desc_sf_chunk(smem.sfb(ring.stage)).bits);
            if (two_sfb) {
              tcgen05::cp_32x128b_warpx4(
                  sfb_col + 4u, Desc::make_desc_sf_chunk(smem.sfb(ring.stage) + kAtomBytes).bits);
            }
            const auto a0 = Desc::make_desc_kmajor_sw128(smem.a(ring.stage));
            const auto b0 = Desc::make_desc_kmajor_sw128(smem.b(ring.stage));
#pragma unroll
            for (uint32_t kk = 0; kk < 4u; ++kk) {
              const auto a = a0.advance_bytes(kk * 32u);
              const auto b = b0.advance_bytes(kk * 32u);
              tcgen05::mma_mxf8_ss(
                  taddr_d, a.bits, b.bits, idesc.with_sf_id(kk).bits, sfa_col, sfb_col, (st | kk) != 0u);
            }
            tcgen05::commit_multicast(&smem.empty[ring.stage], 0x3u);
          }
          ring.advance();
        }
        if (warp::elect_one_lane()) {
          tcgen05::commit_multicast(&smem.tmem_full[acc.stage], 0x3u);
        }
        acc.advance();
      }
    }
  } else if (warp_id >= WARP_EPI_START) {
    const uint32_t q = warp_id - WARP_EPI_START;  // 0..3
    const uint32_t local_o = 32u * q + 4u * (lane_id & 7u) + (lane_id >> 3);
    const uint32_t epi_tid = (q << 5) + lane_id;
    const uint32_t flush_row = epi_tid >> 4;  // 0..7 (8 rows per wave)
    const uint32_t flush_v16 = epi_tid & 15u;  // 0..15 (16 x 16B = 256B = 128 BF16 per row)

    Ring<2> acc;
    Ring<kInfoDepth> iring;
    while (true) {
      device::ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const SchedPkt inf = smem.info[iring.stage];
      device::ptx::bar_sync(BAR_EPI_ALL, 128u);
      if (q == 0u && lane_id == 0u) {
        device::ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      }
      iring.advance();
      if (inf.active == 0u) break;

      ptx::mbar_wait_cluster(&smem.tmem_full[acc.stage], acc.phase);
      tcgen05::fence_after_thread_sync();
      const uint32_t taddr_base = tmem_base + acc.stage * kMaxTileN + ((q * 32u) << 16);
      const uint32_t num_chunks = inf.td.tile_n >> 6;
      const uint32_t h_base = (inf.m_tile * 2u + cta_rank) * kCtaM;

      for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        const uint32_t chunk_base = chunk << 6;
        float d[64];
        tcgen05::ld_32x32b<64>(taddr_base + chunk_base, d);
        if (chunk + 1u == num_chunks) {
          tcgen05::wait_ld();
          tcgen05::fence_before_thread_sync();
          if (lane_id == 0u) {
            ptx::mbar_arrive_cluster(ptx::mapa_cta(&smem.tmem_empty[acc.stage], 0u));
          }
        }

        // Flush 64 tokens in two 32-token halves through SMEM epi_bf16[32][128] for 32B-complete STG.128.
#pragma unroll
        for (uint32_t half = 0; half < 2u; ++half) {
          const uint32_t half_base = chunk_base + (half << 5);
          if (half_base >= inf.td.valid_n) break;
#pragma unroll
          for (uint32_t n = 0; n < 32u; ++n) {
            smem.epi_bf16[n][local_o] = __float2bfloat16_rn(d[(half << 5) + n]);
          }
          device::ptx::bar_sync(BAR_EPI_ALL, 128u);

          const uint32_t valid_half = min(32u, inf.td.valid_n - half_base);
#pragma unroll
          for (uint32_t w = 0; w < 4u; ++w) {
            const uint32_t r = (w << 3) + flush_row;
            if (r < valid_half) {
              AlignedVector<bf16_t, 8> vec;
              vec.load(&smem.epi_bf16[r][0], flush_v16);
              vec.store(p.gemm2_out + size_t(inf.td.row_start + half_base + r) * kHidden + h_base, flush_v16);
            }
          }
          device::ptx::bar_sync(BAR_EPI_ALL, 128u);
        }
      }
      acc.advance();
    }
  }

  ptx::bar_cluster_sync_release();
  if (warp_id == 3u) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
  ptx::bar_cluster_sync_relaxed();
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::k31_prefill_moe

// ---- TVM-FFI Host Wrapper --------------------------------------------------------------------------------------

template <bool kUsePDL>
struct K31PrefillMoe {
  static int64_t workspace_bytes(int64_t max_tokens) {
    using namespace host;
    using namespace device::k31_prefill_moe;
    CHECK_HOST(max_tokens >= 1 && max_tokens <= kMaxTokens)
        << "k31_prefill_moe: max_tokens must be in [1, " << kMaxTokens << "], got " << max_tokens;
    const auto layout = WorkspaceLayout::compute(static_cast<uint32_t>(max_tokens));
    return static_cast<int64_t>(layout.total_bytes);
  }

  static void route(
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView workspace,
      int64_t max_tokens,
      tvm::ffi::TensorView expanded_idx) {
    using namespace host;
    using namespace device::k31_prefill_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kTopK})  // topk_ids
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(topk_ids);
    TensorMatcher({-1})  // workspace
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);
    TensorMatcher({-1})  // expanded_idx
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(expanded_idx);

    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(max_tokens >= 1 && max_tokens <= kMaxTokens) << "max_tokens = " << max_tokens;
    CHECK_HOST(num_tokens >= 1 && num_tokens <= static_cast<uint32_t>(max_tokens))
        << "num_tokens = " << num_tokens << " exceeds max_tokens = " << max_tokens;
    CHECK_HOST(expanded_idx.size(0) == int64_t{num_tokens} * kTopK) << "expanded_idx size mismatch";
    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0) << "topk_ids must be 16B aligned";

    const auto layout = WorkspaceLayout::compute(static_cast<uint32_t>(max_tokens));
    CHECK_HOST(workspace.size(0) >= static_cast<int64_t>(layout.total_bytes)) << "workspace too small";

    const DLDevice dev = device.unwrap();
    auto* ws = static_cast<uint8_t*>(workspace.data_ptr());
    auto* meta = reinterpret_cast<uint32_t*>(ws + layout.off_meta);
    auto* block_counts = reinterpret_cast<uint32_t*>(ws + layout.off_block_counts);
    auto* tasks = reinterpret_cast<TaskDesc*>(ws + layout.off_tasks);
    auto* permuted_to_token = reinterpret_cast<int32_t*>(ws + layout.off_permuted_to_token);
    auto* exp_out = static_cast<int32_t*>(expanded_idx.data_ptr());

    const uint32_t num_routes = num_tokens * kTopK;
    const uint32_t num_blocks = std::min(kMaxHistBlocks, std::max(1u, div_ceil(num_routes, 1024u)));

    LaunchKernel(num_blocks, kRouteHistThreads, dev).config({.use_pdl = kUsePDL})(
        route_hist_kernel<kUsePDL>,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        block_counts,
        num_tokens,
        num_blocks);

    LaunchKernel(1, kRoutePlanThreads, dev).config({.use_pdl = kUsePDL})(
        route_plan_kernel<kUsePDL>,
        block_counts,
        tasks,
        permuted_to_token,
        meta,
        num_blocks);

    LaunchKernel(num_blocks, kRouteHistThreads, dev).config({.use_pdl = kUsePDL})(
        route_scatter_kernel<kUsePDL>,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        block_counts,
        permuted_to_token,
        exp_out,
        num_tokens,
        num_blocks);
  }

  static void fc1(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView x_sf,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView workspace,
      int64_t max_tokens) {
    using namespace host;
    using namespace device::k31_prefill_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden})  // x (FP8 E4M3 bytes)
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({T, kHidden / 32})  // x_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x_sf);
    TensorMatcher({kNumExperts, kTwoInter, kHidden / 2})  // w13
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({kNumExperts, kTwoInter, kHidden / 32})  // w13_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13_sf);
    TensorMatcher({-1})  // workspace
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);

    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(max_tokens >= 1 && max_tokens <= kMaxTokens) << "max_tokens = " << max_tokens;
    CHECK_HOST(num_tokens >= 1 && num_tokens <= static_cast<uint32_t>(max_tokens)) << "num_tokens = " << num_tokens;
    const auto layout = WorkspaceLayout::compute(static_cast<uint32_t>(max_tokens));
    CHECK_HOST(workspace.size(0) >= static_cast<int64_t>(layout.total_bytes)) << "workspace too small";

    const DLDevice dev = device.unwrap();
    auto* ws = static_cast<uint8_t*>(workspace.data_ptr());

    constexpr uint32_t kSmem = sizeof(Fc1Smem) + 1024u;
    static_assert(kSmem <= kSmemBudget);
    constexpr auto kernel = fc1_mxfp4_mxfp8_situ<kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);

    const uint32_t num_sm = runtime::get_sm_count(dev.device_id);
    const uint32_t num_clusters = num_sm / 2u;
    CHECK_HOST(num_clusters >= 1u) << "2-CTA cluster requires at least 2 SMs";
    const uint32_t grid = num_clusters * 2u;

    const uint64_t total_w13_sf_atoms = uint64_t(kNumExperts) * (kTwoInter / kCtaM) * kFc1KStages;
    const auto map_w13 = tma::make_map(
        w13.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        {kHidden, uint64_t(kNumExperts) * kTwoInter},
        {kHidden / 2},
        {kTileK, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_w13_sf = tma::make_map(
        w13_sf.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, total_w13_sf_atoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});
    const auto map_x = tma::make_map(
        x.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {kHidden, num_tokens},
        {kHidden},
        {kTileK, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

    const Fc1Params params{
        .x_sf = static_cast<const uint8_t*>(x_sf.data_ptr()),
        .permuted_to_token = reinterpret_cast<const int32_t*>(ws + layout.off_permuted_to_token),
        .tasks = reinterpret_cast<const TaskDesc*>(ws + layout.off_tasks),
        .meta = reinterpret_cast<uint32_t*>(ws + layout.off_meta),
        .act = ws + layout.off_act,
        .act_sf = ws + layout.off_act_sf,
        .max_sf_atoms = layout.max_sf_atoms,
    };

    LaunchKernel(grid, kFc1NumThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(2, 1, 1)})(kernel, map_w13, map_w13_sf, map_x, params);
  }

  static void fc2(
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView workspace,
      int64_t max_tokens,
      tvm::ffi::TensorView gemm2_out) {
    using namespace host;
    using namespace device::k31_prefill_moe;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kNumExperts, kHidden, kInter / 2})  // w2
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({kNumExperts, kHidden, kInter / 32})  // w2_sf
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w2_sf);
    TensorMatcher({-1})  // workspace
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);
    TensorMatcher({-1, kHidden})  // gemm2_out
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(gemm2_out);

    CHECK_HOST(reinterpret_cast<uintptr_t>(w2_sf.data_ptr()) % 16 == 0) << "w2_sf must be 16B aligned";
    CHECK_HOST(max_tokens >= 1 && max_tokens <= kMaxTokens) << "max_tokens = " << max_tokens;
    const auto layout = WorkspaceLayout::compute(static_cast<uint32_t>(max_tokens));
    CHECK_HOST(workspace.size(0) >= static_cast<int64_t>(layout.total_bytes)) << "workspace too small";
    CHECK_HOST(gemm2_out.size(0) >= static_cast<int64_t>(layout.max_padded_rows)) << "gemm2_out too small";

    const DLDevice dev = device.unwrap();
    auto* ws = static_cast<uint8_t*>(workspace.data_ptr());
    const uint8_t* act = ws + layout.off_act;
    const uint8_t* act_sf = ws + layout.off_act_sf;

    constexpr uint32_t kSmem = sizeof(Fc2Smem) + 1024u;
    static_assert(kSmem <= kSmemBudget);
    constexpr auto kernel = fc2_mxfp4_mxfp8<kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);

    const uint32_t num_sm = runtime::get_sm_count(dev.device_id);
    const uint32_t num_clusters = num_sm / 2u;
    CHECK_HOST(num_clusters >= 1u) << "2-CTA cluster requires at least 2 SMs";
    const uint32_t grid = num_clusters * 2u;

    const uint64_t total_w2_sf_atoms = uint64_t(kNumExperts) * (kHidden / kCtaM) * kFc2KStages;
    const uint64_t total_act_sf_atoms = uint64_t(kFc2KStages) * layout.max_sf_atoms;
    const auto map_w2 = tma::make_map(
        w2.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        {kInter, uint64_t(kNumExperts) * kHidden},
        {kInter / 2},
        {kTileK, kCtaM},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_w2_sf = tma::make_map(
        w2_sf.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, total_w2_sf_atoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});
    const auto map_act = tma::make_map(
        act,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {kInter, layout.max_padded_rows},
        {kInter},
        {kTileK, 32},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto map_act_sf = tma::make_map(
        act_sf,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        {kAtomBytes / 4, total_act_sf_atoms},
        {kAtomBytes},
        {kAtomBytes / 4, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE});

    const Fc2Params params{
        .tasks = reinterpret_cast<const TaskDesc*>(ws + layout.off_tasks),
        .meta = reinterpret_cast<uint32_t*>(ws + layout.off_meta),
        .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
        .max_sf_atoms = layout.max_sf_atoms,
    };

    LaunchKernel(grid, kNumThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(2, 1, 1)})(
            kernel, map_w2, map_w2_sf, map_act, map_act_sf, params);
  }

  // Convenience single-call launcher (route + fc1 + fc2) for minimal Python/FFI overhead.
  static void run_gemms(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView x_sf,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView workspace,
      int64_t max_tokens,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx) {
    route(topk_ids, workspace, max_tokens, expanded_idx);
    fc1(x, x_sf, w13, w13_sf, workspace, max_tokens);
    fc2(w2, w2_sf, workspace, max_tokens, gemm2_out);
  }
};

}  // namespace sglang
