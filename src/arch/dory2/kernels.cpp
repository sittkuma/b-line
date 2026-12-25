// Native Battlemage SYCL/ESIMD XMX GPU kernels for B-Line Dory 2.0 (4B):
//   - Hardware DPAS VNNI-2 Group-32 ESIMD XMX GEMV/GEMM for Q8_0 (g32), W4_G32 (signed [-7..7]+8, g32),
//     and BF16 with 256B single-burst W4 loads, B70 32-Xe-core Split-K, and fused epilogues
//   - Fused vkqz+ba mixed-format projection for decode/verify (-56 kernel launches/step)
//   - oneDNN 3.11 BF16 XMX prefill GEMM (rows>=64) via 256B-coalesced ESIMD VNNI dequant
//   - Chunk-8 Forward-Decay WY XMX DPAS Householder-3 GDP prefill (M=3, K=64, V=32, 0 overflow!)
//   - 256B-coalesced zero-barrier ESIMD Householder-3 GDP decode (S[8,64] per thread in 32 GRFs, 4 threads/head)
//   - Cooperative 2-thread SLM ESIMD XMX FlashAttention-2 Pure NoPE GQA prefill (BQ=8, BK=16, D=128)
//   - Batched single-kernel speculative GDP state copy + coupled Gumbel-Max draft argmax
// All work-group sizes are strict powers of 2; all ESIMD kernel payloads are compact (<= 256 B).

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/util/gumbel.hpp"

namespace xenithium::arch::dory2 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

inline bool env_enabled(const char *name, bool def_val = true) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

inline float d_silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float d_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float d_softplus(float x, float threshold = 20.0f) {
  return (x > threshold) ? x : sycl::log1p(sycl::exp(x));
}

inline int8_t clamp_i8(float v) {
  const int qi = static_cast<int>(sycl::rint(v));
  return static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
}

inline uint8_t clamp_u4(float v) {
  const int qi = static_cast<int>(sycl::rint(v));
  return static_cast<uint8_t>(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
}

// ---- ESIMD XMX DPAS VNNI-2 Weight Loaders (256B single-burst W4_G32, 0 stride-2 BF16 writes!) ------

SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> unpack_w4_128_contig(esimd::simd<uint8_t, 128> bytes) {
  esimd::simd<bf16, 128> blo = esimd::simd<float, 128>(esimd::simd<int16_t, 128>(bytes & uint8_t(15)) - int16_t(8));
  esimd::simd<bf16, 128> bhi = esimd::simd<float, 128>(esimd::simd<int16_t, 128>(bytes >> 4) - int16_t(8));
  esimd::simd<uint32_t, 128> p32 =
      esimd::simd<uint32_t, 128>(blo.bit_cast_view<uint16_t>().read()) |
      (esimd::simd<uint32_t, 128>(bhi.bit_cast_view<uint16_t>().read()) << 16u);
  return p32.bit_cast_view<bf16>().read();
}

template <WeightFormat FMT, bool STREAM>
SYCL_ESIMD_FUNCTION inline void load_vnni_group(const void *wdata, size_t blk,
                                                esimd::simd<bf16, 256> &b0,
                                                esimd::simd<bf16, 256> &b1) {
  if constexpr (FMT == WeightFormat::q8_0) {
    const int8_t *p = static_cast<const int8_t *>(wdata) + blk * 512;
    esimd::simd<int8_t, 256> q0, q1;
    if constexpr (STREAM) {
      q0 = esimd::block_load<int8_t, 256>(p, kPastL2);
      q1 = esimd::block_load<int8_t, 256>(p + 256, kPastL2);
    } else {
      q0 = esimd::block_load<int8_t, 256>(p);
      q1 = esimd::block_load<int8_t, 256>(p + 256);
    }
    b0 = esimd::simd<float, 256>(q0);
    b1 = esimd::simd<float, 256>(q1);
  } else if constexpr (FMT == WeightFormat::w4_g32) {
    // Single 256B LSC burst for the entire 32-K x 16-N group (both DPAS calls)!
    const uint8_t *p = static_cast<const uint8_t *>(wdata) + blk * 256;
    esimd::simd<uint8_t, 256> raw;
    if constexpr (STREAM) {
      raw = esimd::block_load<uint8_t, 256>(p, kPastL2);
    } else {
      raw = esimd::block_load<uint8_t, 256>(p);
    }
    b0 = unpack_w4_128_contig(raw.select<128, 1>(0).read());
    b1 = unpack_w4_128_contig(raw.select<128, 1>(128).read());
  } else {
    const bf16 *p = static_cast<const bf16 *>(wdata) + blk * 512;
    if constexpr (STREAM) {
      b0.select<128, 1>(0) = esimd::block_load<bf16, 128>(p, kPastL2);
      b0.select<128, 1>(128) = esimd::block_load<bf16, 128>(p + 128, kPastL2);
      b1.select<128, 1>(0) = esimd::block_load<bf16, 128>(p + 256, kPastL2);
      b1.select<128, 1>(128) = esimd::block_load<bf16, 128>(p + 384, kPastL2);
    } else {
      b0.select<128, 1>(0) = esimd::block_load<bf16, 128>(p);
      b0.select<128, 1>(128) = esimd::block_load<bf16, 128>(p + 128);
      b1.select<128, 1>(0) = esimd::block_load<bf16, 128>(p + 256);
      b1.select<128, 1>(128) = esimd::block_load<bf16, 128>(p + 384);
    }
  }
}

// ---- ESIMD XMX DPAS VNNI-2 Linear Kernels (payload = 72 B <= 512 B) --------------------------------

struct DoryLinArgs {
  const void *wdata;
  const bf16 *wscale;
  const float *bias;
  const bf16 *x;
  void *y;
  const bf16 *aux;
  int rows;
  int N;
  int K;
  int ntiles;
  int ng;
  uint8_t epilogue;
};

template <typename OutT>
SYCL_ESIMD_FUNCTION inline void store_epilogue_16(const DoryLinArgs &a, int row, int tile,
                                                  esimd::simd<float, 16> v) {
  const int n0 = tile * 16;
  if (a.bias != nullptr) {
    v += esimd::block_load<float, 16>(a.bias + n0);
  }
  if constexpr (std::is_same_v<OutT, float>) {
    float *dst = static_cast<float *>(a.y) + static_cast<size_t>(row) * a.N + n0;
    esimd::block_store<float, 16>(dst, v);
  } else {
    bf16 *dst = static_cast<bf16 *>(a.y) + static_cast<size_t>(row) * a.N + n0;
    const uint8_t ep = a.epilogue;
    if (ep == static_cast<uint8_t>(LinearEpilogue::None)) {
      const esimd::simd<bf16, 16> vb = v;
      esimd::block_store<bf16, 16>(dst, vb);
    } else if (ep == static_cast<uint8_t>(LinearEpilogue::Relu2)) {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      const esimd::simd<float, 16> r = esimd::max<float>(vf, esimd::simd<float, 16>(0.0f));
      const esimd::simd<bf16, 16> out = r * r;
      esimd::block_store<bf16, 16>(dst, out);
    } else if (ep == static_cast<uint8_t>(LinearEpilogue::MulVec)) {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      const esimd::simd<float, 16> av =
          a.aux ? esimd::simd<float, 16>(esimd::block_load<bf16, 16>(a.aux + n0)) : esimd::simd<float, 16>(1.0f);
      const esimd::simd<bf16, 16> out = vf * av;
      esimd::block_store<bf16, 16>(dst, out);
    } else if (ep == static_cast<uint8_t>(LinearEpilogue::AddTo)) {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      const esimd::simd<float, 16> cur = esimd::block_load<bf16, 16>(dst);
      const esimd::simd<bf16, 16> out = cur + vf;
      esimd::block_store<bf16, 16>(dst, out);
    } else {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      esimd::simd<float, 16> mv = vf;
      if (a.aux != nullptr) {
        const esimd::simd<float, 16> g = esimd::block_load<bf16, 16>(a.aux + n0);
        const esimd::simd<bf16, 16> mg = vf * g;
        mv = mg;
      }
      const esimd::simd<float, 16> cur = esimd::block_load<bf16, 16>(dst);
      const esimd::simd<bf16, 16> out = cur + mv;
      esimd::block_store<bf16, 16>(dst, out);
    }
  }
}

template <WeightFormat FMT, typename OutT, int kM, int KS, bool STREAM>
class DoryLinSmallK;

template <WeightFormat FMT, typename OutT, int kM, int KS, bool STREAM>
sycl::event launch_vnni_small(sycl::queue &q, const DoryLinArgs &args) {
  constexpr int kAcc = kM * 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryLinSmallK<FMT, OutT, kM, KS, STREAM>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = g_begin; g < g_end; ++g) {
            const size_t blk = static_cast<size_t>(g) * args.ntiles + tile;
            esimd::simd<bf16, 256> b0, b1;
            load_vnni_group<FMT, STREAM>(args.wdata, blk, b0, b1);

            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              const int rs = (r < args.rows) ? r : (args.rows - 1);
              const bf16 *xp = args.x + static_cast<size_t>(rs) * args.K + g * 32;
              a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp);
              a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp + 16);
            }

            if constexpr (FMT == WeightFormat::bf16) {
              acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b0, a0);
              acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b1, a1);
            } else {
              esimd::simd<float, kAcc> gsum(0.0f);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
              const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(args.wscale + blk * 16);
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
              }
            }
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) {
                store_epilogue_16<OutT>(args, r, tile, acc.template select<16, 1>(r * 16));
              }
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < args.rows; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(
                    static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              store_epilogue_16<OutT>(args, r, tile, sum);
            }
          }
        });
  });
}

// Fused vkqz + ba mixed-format ESIMD XMX kernel for decode/verify (rows <= 8, saves 56 launches/step!)
struct DoryFusedVkqzBaArgs {
  const void *w_vkqz;
  const bf16 *s_vkqz;
  const void *w_ba;
  const bf16 *s_ba;
  const bf16 *x;
  bf16 *y_vkqz;
  bf16 *y_ba;
  int rows;
  int N_vkqz;
  int N_ba;
  int K;
  int nt_vkqz;
  int nt_ba;
  int ng;
};

template <WeightFormat FV, WeightFormat FB, int kM, int KS, bool STREAM>
class DoryGdpVkqzBaK;

template <WeightFormat FV, WeightFormat FB, int kM, int KS, bool STREAM>
sycl::event launch_gdp_vkqz_ba(sycl::queue &q, const DoryFusedVkqzBaArgs &a) {
  constexpr int kAcc = kM * 16;
  const size_t total_tiles = static_cast<size_t>(a.nt_vkqz + a.nt_ba);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryGdpVkqzBaK<FV, FB, kM, KS, STREAM>>(
        sycl::nd_range<1>(total_tiles * KS, KS),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int gtile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * a.ng / KS;
          const int g_end = (part + 1) * a.ng / KS;
          const bool is_vkqz = (gtile < a.nt_vkqz);
          const int tile = is_vkqz ? gtile : (gtile - a.nt_vkqz);
          const int ntiles = is_vkqz ? a.nt_vkqz : a.nt_ba;

          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = g_begin; g < g_end; ++g) {
            const size_t blk = static_cast<size_t>(g) * ntiles + tile;
            esimd::simd<bf16, 256> b0, b1;
            esimd::simd<float, 16> sc(1.0f);
            if (is_vkqz) {
              load_vnni_group<FV, STREAM>(a.w_vkqz, blk, b0, b1);
              if constexpr (FV != WeightFormat::bf16) sc = esimd::block_load<bf16, 16>(a.s_vkqz + blk * 16);
            } else {
              load_vnni_group<FB, STREAM>(a.w_ba, blk, b0, b1);
              if constexpr (FB != WeightFormat::bf16) sc = esimd::block_load<bf16, 16>(a.s_ba + blk * 16);
            }
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              const int rs = (r < a.rows) ? r : (a.rows - 1);
              const bf16 *xp = a.x + static_cast<size_t>(rs) * a.K + g * 32;
              a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp);
              a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp + 16);
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
            }
          }

          bf16 *y_base = is_vkqz ? a.y_vkqz : a.y_ba;
          const int y_ld = is_vkqz ? a.N_vkqz : a.N_ba;
          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < a.rows) {
                const esimd::simd<bf16, 16> out = acc.template select<16, 1>(r * 16);
                esimd::block_store<bf16, 16>(y_base + static_cast<size_t>(r) * y_ld + tile * 16, out);
              }
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < a.rows; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(
                    static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              const esimd::simd<bf16, 16> out = sum;
              esimd::block_store<bf16, 16>(y_base + static_cast<size_t>(r) * y_ld + tile * 16, out);
            }
          }
        });
  });
}

// Batched multi-row (9..32 rows, e.g. C=16 concurrency) with Split-K and 16/32 rows per item.
template <WeightFormat FMT, typename OutT, int kChains, int KS>
class DoryLinMedK;

template <WeightFormat FMT, typename OutT, int kChains, int KS>
sycl::event launch_vnni_med(sycl::queue &q, const DoryLinArgs &args) {
  constexpr int kM = kChains * 8;
  constexpr int kAcc = kM * 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryLinMedK<FMT, OutT, kChains, KS>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          esimd::simd<float, 128> acc[kChains];
#pragma unroll
          for (int c = 0; c < kChains; ++c) acc[c] = 0.0f;

          for (int g = g_begin; g < g_end; ++g) {
            const size_t blk = static_cast<size_t>(g) * args.ntiles + tile;
            esimd::simd<bf16, 256> b0, b1;
            load_vnni_group<FMT, false>(args.wdata, blk, b0, b1);
            esimd::simd<float, 16> sc(1.0f);
            if constexpr (FMT != WeightFormat::bf16) {
              sc = esimd::block_load<bf16, 16>(args.wscale + blk * 16);
            }

#pragma unroll
            for (int c = 0; c < kChains; ++c) {
              const int rbase = c * 8;
              esimd::simd<bf16, 128> a0, a1;
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const int gr = rbase + r;
                if (gr < args.rows) {
                  const bf16 *xp = args.x + static_cast<size_t>(gr) * args.K + g * 32;
                  a0.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp);
                  a1.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp + 16);
                } else {
                  a0.select<16, 1>(r * 16) = bf16(0.0f);
                  a1.select<16, 1>(r * 16) = bf16(0.0f);
                }
              }
              if constexpr (FMT == WeightFormat::bf16) {
                acc[c] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[c], b0, a0);
                acc[c] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[c], b1, a1);
              } else {
                esimd::simd<float, 128> gsum(0.0f);
                gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b0, a0);
                gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b1, a1);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  acc[c].template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
                }
              }
            }
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int c = 0; c < kChains; ++c) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const int gr = c * 8 + r;
                if (gr < args.rows) {
                  store_epilogue_16<OutT>(args, gr, tile, acc[c].template select<16, 1>(r * 16));
                }
              }
            }
          } else {
#pragma unroll
            for (int c = 0; c < kChains; ++c) {
              const uint32_t off = static_cast<uint32_t>((part * kAcc + c * 128) * sizeof(float));
              esimd::slm_block_store<float, 64>(off, acc[c].template select<64, 1>(0));
              esimd::slm_block_store<float, 64>(off + 256u, acc[c].template select<64, 1>(64));
            }
            esimd::barrier();
            for (int gr = part; gr < args.rows; gr += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(
                    static_cast<uint32_t>((p * kAcc + gr * 16) * sizeof(float)));
              }
              store_epilogue_16<OutT>(args, gr, tile, sum);
            }
          }
        });
  });
}

// Register-Tiled 2D Prefill ESIMD XMX GEMM: 16 rows (2 M-chains) x 64 cols (4 N-tiles) per thread,
// WG = (4 M, 4 N) = 16 threads covering 64 x 256 output tile (~128 FLOPs/byte W4, 4x register A-reuse,
// 8x effective B-reuse, 16x effective A-reuse, 0 stack spills, 0 extra scratch VRAM!).
template <WeightFormat FMT, typename OutT>
class DoryLinPrefill4NK;

template <WeightFormat FMT, typename OutT>
sycl::event launch_vnni_prefill(sycl::queue &q, const DoryLinArgs &args) {
  constexpr int kTileM = 16;
  constexpr int kNT = 4;  // 4 x 16 = 64 output cols per thread
  constexpr int kWgM = 4;
  constexpr int kWgN = 4;
  const int m_tiles = (args.rows + kTileM - 1) / kTileM;
  const int n_groups = (args.ntiles + kNT - 1) / kNT;
  const size_t gm = static_cast<size_t>((m_tiles + kWgM - 1) / kWgM) * kWgM;
  const size_t gn = static_cast<size_t>((n_groups + kWgN - 1) / kWgN) * kWgN;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryLinPrefill4NK<FMT, OutT>>(
        sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kWgM, kWgN)),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
          const int mt = static_cast<int>(it.get_global_id(0));
          const int ng_id = static_cast<int>(it.get_global_id(1));
          const int row0 = mt * kTileM;
          const int t0 = ng_id * kNT;
          if (t0 >= args.ntiles || row0 >= args.rows) return;

          const bool has_m1 = (row0 + 8 < args.rows);
          const bool has_t1 = (t0 + 1 < args.ntiles);
          const bool has_t2 = (t0 + 2 < args.ntiles);
          const bool has_t3 = (t0 + 3 < args.ntiles);
          const bool full16 = (row0 + 16 <= args.rows);

          // 8 explicit [8, 16] FP32 accumulators (64 GRFs, 0 arrays -> 0 stack spills!)
          esimd::simd<float, 128> acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
          esimd::simd<float, 128> acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

          for (int g = 0; g < args.ng; ++g) {
            // 1. Load A[16, 32] ONCE into 16 GRFs and reuse across all 4 N-tiles!
            esimd::simd<bf16, 128> a00, a01, a10(bf16(0.0f)), a11(bf16(0.0f));
            if (full16) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const bf16 *xp0 = args.x + static_cast<size_t>(row0 + r) * args.K + g * 32;
                a00.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp0);
                a01.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp0 + 16);
                const bf16 *xp1 = args.x + static_cast<size_t>(row0 + 8 + r) * args.K + g * 32;
                a10.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp1);
                a11.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp1 + 16);
              }
            } else {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const int gr0 = row0 + r;
                if (gr0 < args.rows) {
                  const bf16 *xp = args.x + static_cast<size_t>(gr0) * args.K + g * 32;
                  a00.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp);
                  a01.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp + 16);
                } else {
                  a00.select<16, 1>(r * 16) = bf16(0.0f);
                  a01.select<16, 1>(r * 16) = bf16(0.0f);
                }
                const int gr1 = row0 + 8 + r;
                if (gr1 < args.rows) {
                  const bf16 *xp = args.x + static_cast<size_t>(gr1) * args.K + g * 32;
                  a10.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp);
                  a11.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp + 16);
                }
              }
            }

            // 2. Stream one N-tile of B at a time (16 GRFs), multiplying against BOTH M-chains!
            auto do_ntile = [&](int tile, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
              const size_t blk = static_cast<size_t>(g) * args.ntiles + tile;
              esimd::simd<bf16, 256> b0, b1;
              load_vnni_group<FMT, false>(args.wdata, blk, b0, b1);
              if constexpr (FMT == WeightFormat::bf16) {
                c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b0, a00);
                c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b1, a01);
                if (has_m1) {
                  c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, b0, a10);
                  c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, b1, a11);
                }
              } else {
                const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(args.wscale + blk * 16);
                esimd::simd<float, 128> gsum(0.0f);
                gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b0, a00);
                gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b1, a01);
#pragma unroll
                for (int r = 0; r < 8; ++r) c0.select<16, 1>(r * 16) += gsum.select<16, 1>(r * 16) * sc;
                if (has_m1) {
                  gsum = 0.0f;
                  gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b0, a10);
                  gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b1, a11);
#pragma unroll
                  for (int r = 0; r < 8; ++r) c1.select<16, 1>(r * 16) += gsum.select<16, 1>(r * 16) * sc;
                }
              }
            };

            do_ntile(t0 + 0, acc00, acc10);
            if (has_t1) do_ntile(t0 + 1, acc01, acc11);
            if (has_t2) do_ntile(t0 + 2, acc02, acc12);
            if (has_t3) do_ntile(t0 + 3, acc03, acc13);
          }

          auto flush_ntile = [&](int tile, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              if (row0 + r < args.rows) store_epilogue_16<OutT>(args, row0 + r, tile, c0.template select<16, 1>(r * 16));
            }
            if (has_m1) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                if (row0 + 8 + r < args.rows) store_epilogue_16<OutT>(args, row0 + 8 + r, tile, c1.template select<16, 1>(r * 16));
              }
            }
          };

          flush_ntile(t0 + 0, acc00, acc10);
          if (has_t1) flush_ntile(t0 + 1, acc01, acc11);
          if (has_t2) flush_ntile(t0 + 2, acc02, acc12);
          if (has_t3) flush_ntile(t0 + 3, acc03, acc13);
        });
  });
}

template <WeightFormat FMT, typename OutT, int kM, bool STREAM>
sycl::event dispatch_small_ks(sycl::queue &q, const DoryLinArgs &a) {
  // B70 32-Xe-core (2,048 thread slots) power-of-2 Split-K heuristic.
  int ks = 1;
  if (a.ntiles >= 2048) {
    ks = 1;
  } else if (a.ntiles >= 512) {
    ks = (a.ng >= 32) ? 2 : 1;
  } else if (a.ntiles >= 256) {
    ks = (a.ng >= 64) ? 4 : ((a.ng >= 16) ? 2 : 1);
  } else if (a.ntiles >= 128) {
    if (a.ng >= 64) ks = 8;
    else if (a.ng >= 8) ks = 4;
    else ks = 1;
  } else {
    if (a.ng >= 32) ks = 16;
    else if (a.ng >= 16) ks = 8;
    else if (a.ng >= 8) ks = 4;
    else ks = 1;
  }
  if (ks >= 16) return launch_vnni_small<FMT, OutT, kM, 16, STREAM>(q, a);
  if (ks >= 8) return launch_vnni_small<FMT, OutT, kM, 8, STREAM>(q, a);
  if (ks >= 4) return launch_vnni_small<FMT, OutT, kM, 4, STREAM>(q, a);
  if (ks >= 2) return launch_vnni_small<FMT, OutT, kM, 2, STREAM>(q, a);
  return launch_vnni_small<FMT, OutT, kM, 1, STREAM>(q, a);
}

template <WeightFormat FMT, typename OutT>
sycl::event dispatch_vnni_fmt(sycl::queue &q, const DoryLinArgs &a, bool stream_l2,
                              const GpuPrefillScratch * /*pf_sc*/) {
  if (a.rows <= 8) {
    const bool st = stream_l2;
    if (a.rows == 1) {
      return st ? dispatch_small_ks<FMT, OutT, 1, true>(q, a) : dispatch_small_ks<FMT, OutT, 1, false>(q, a);
    }
    if (a.rows <= 2) {
      return st ? dispatch_small_ks<FMT, OutT, 2, true>(q, a) : dispatch_small_ks<FMT, OutT, 2, false>(q, a);
    }
    if (a.rows <= 4) {
      return st ? dispatch_small_ks<FMT, OutT, 4, true>(q, a) : dispatch_small_ks<FMT, OutT, 4, false>(q, a);
    }
    return st ? dispatch_small_ks<FMT, OutT, 8, true>(q, a) : dispatch_small_ks<FMT, OutT, 8, false>(q, a);
  }
  if (a.rows <= 32) {
    int ks = 1;
    if (a.ntiles < 256 && a.ng >= 64) ks = 4;
    else if (a.ntiles < 512 && a.ng >= 16) ks = 2;
    if (a.rows <= 16) {
      if (ks == 4) return launch_vnni_med<FMT, OutT, 2, 4>(q, a);
      if (ks == 2) return launch_vnni_med<FMT, OutT, 2, 2>(q, a);
      return launch_vnni_med<FMT, OutT, 2, 1>(q, a);
    }
    if (ks == 4) return launch_vnni_med<FMT, OutT, 4, 4>(q, a);
    if (ks == 2) return launch_vnni_med<FMT, OutT, 4, 2>(q, a);
    return launch_vnni_med<FMT, OutT, 4, 1>(q, a);
  }
  return launch_vnni_prefill<FMT, OutT>(q, a);
}

// Reference row-major fallback (used when w.vnni == false, e.g. XEN_DORY2_FAST_LINEAR=0 kill switch)
template <typename OutT>
sycl::event launch_linear_fallback(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                                   const bf16 *x_bf16, OutT *y_out, int rows,
                                   LinearEpilogue epilogue, const bf16 *aux_vec) {
  const int N = w.rows;
  const int K = w.cols;
  if (K % 32 != 0) throw std::invalid_argument("dory2 linear requires K % 32 == 0");
  const int ng = K / 32;
  const WeightFormat fmt = w.fmt;
  const void *wdata = w.data;
  const bf16 *wscale = w.scale;
  const uint8_t ep = static_cast<uint8_t>(epilogue);

  auto write_val = [=](OutT *dst_ptr, int out_r, float sum) {
    if constexpr (std::is_same_v<OutT, float>) {
      *dst_ptr = sum;
    } else {
      const float vb = static_cast<float>(bf16(sum));
      if (ep == static_cast<uint8_t>(LinearEpilogue::None)) {
        *dst_ptr = bf16(sum);
      } else if (ep == static_cast<uint8_t>(LinearEpilogue::Relu2)) {
        const float r = vb > 0.0f ? vb : 0.0f;
        *dst_ptr = bf16(r * r);
      } else if (ep == static_cast<uint8_t>(LinearEpilogue::MulVec)) {
        const float av = aux_vec ? static_cast<float>(aux_vec[out_r]) : 1.0f;
        *dst_ptr = bf16(vb * av);
      } else if (ep == static_cast<uint8_t>(LinearEpilogue::AddTo)) {
        *dst_ptr = bf16(static_cast<float>(*dst_ptr) + vb);
      } else {
        const float g = aux_vec ? static_cast<float>(aux_vec[out_r]) : 1.0f;
        *dst_ptr = bf16(static_cast<float>(*dst_ptr) + static_cast<float>(bf16(vb * g)));
      }
    }
  };

  if (rows <= 8 && (K % 64 == 0)) {
    constexpr int kSgsPerWg = 4;
    constexpr int kWg = kSgsPerWg * 16;
    const size_t n_wgs = static_cast<size_t>((N + kSgsPerWg - 1) / kSgsPerWg);
    const int n_pairs = K / 64;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(n_wgs * kWg, kWg),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int out_r = static_cast<int>(it.get_group(0)) * kSgsPerWg + sg_id;
            if (out_r >= N) return;
            const int grp_half = lane >> 3;
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            if (fmt == WeightFormat::q8_0) {
              const uint32_t *q32 = reinterpret_cast<const uint32_t *>(
                  static_cast<const int8_t *>(wdata) + static_cast<size_t>(out_r) * K);
              const bf16 *srow = wscale + static_cast<size_t>(out_r) * ng;
              for (int p = 0; p < n_pairs; ++p) {
                const float sc = static_cast<float>(srow[p * 2 + grp_half]);
                const uint32_t wpack = q32[p * 16 + lane];
                const float w0 = static_cast<float>(static_cast<int8_t>(wpack & 0xFFu)) * sc;
                const float w1 = static_cast<float>(static_cast<int8_t>((wpack >> 8) & 0xFFu)) * sc;
                const float w2 = static_cast<float>(static_cast<int8_t>((wpack >> 16) & 0xFFu)) * sc;
                const float w3 = static_cast<float>(static_cast<int8_t>((wpack >> 24) & 0xFFu)) * sc;
                const int col0 = p * 64 + lane * 4;
                for (int r = 0; r < rows; ++r) {
                  const bf16 *xr = x_bf16 + static_cast<size_t>(r) * K + col0;
                  acc[r] += w0 * static_cast<float>(xr[0]) + w1 * static_cast<float>(xr[1]) +
                            w2 * static_cast<float>(xr[2]) + w3 * static_cast<float>(xr[3]);
                }
              }
            } else if (fmt == WeightFormat::w4_g32) {
              const uint16_t *w16 = reinterpret_cast<const uint16_t *>(
                  static_cast<const uint8_t *>(wdata) + static_cast<size_t>(out_r) * (K / 2));
              const bf16 *srow = wscale + static_cast<size_t>(out_r) * ng;
              for (int p = 0; p < n_pairs; ++p) {
                const float sc = static_cast<float>(srow[p * 2 + grp_half]);
                const uint16_t wpack = w16[p * 16 + lane];
                const float w0 = static_cast<float>(static_cast<int>(wpack & 0x0Fu) - 8) * sc;
                const float w1 = static_cast<float>(static_cast<int>((wpack >> 4) & 0x0Fu) - 8) * sc;
                const float w2 = static_cast<float>(static_cast<int>((wpack >> 8) & 0x0Fu) - 8) * sc;
                const float w3 = static_cast<float>(static_cast<int>((wpack >> 12) & 0x0Fu) - 8) * sc;
                const int col0 = p * 64 + lane * 4;
                for (int r = 0; r < rows; ++r) {
                  const bf16 *xr = x_bf16 + static_cast<size_t>(r) * K + col0;
                  acc[r] += w0 * static_cast<float>(xr[0]) + w1 * static_cast<float>(xr[1]) +
                            w2 * static_cast<float>(xr[2]) + w3 * static_cast<float>(xr[3]);
                }
              }
            } else {
              const bf16 *brow = static_cast<const bf16 *>(wdata) + static_cast<size_t>(out_r) * K;
              for (int p = 0; p < n_pairs; ++p) {
                const int col0 = p * 64 + lane * 4;
                const float w0 = static_cast<float>(brow[col0 + 0]);
                const float w1 = static_cast<float>(brow[col0 + 1]);
                const float w2 = static_cast<float>(brow[col0 + 2]);
                const float w3 = static_cast<float>(brow[col0 + 3]);
                for (int r = 0; r < rows; ++r) {
                  const bf16 *xr = x_bf16 + static_cast<size_t>(r) * K + col0;
                  acc[r] += w0 * static_cast<float>(xr[0]) + w1 * static_cast<float>(xr[1]) +
                            w2 * static_cast<float>(xr[2]) + w3 * static_cast<float>(xr[3]);
                }
              }
            }
            const float bv = bias_f32 ? bias_f32[out_r] : 0.0f;
            for (int r = 0; r < rows; ++r) {
              const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>()) + bv;
              if (lane == 0) write_val(y_out + static_cast<size_t>(r) * N + out_r, out_r, sum);
            }
          });
    });
  }

  constexpr int kBM = 16, kBN = 16, kBK = 32;
  const size_t grid_m = static_cast<size_t>((rows + kBM - 1) / kBM);
  const size_t grid_n = static_cast<size_t>((N + kBN - 1) / kBN);
  const size_t total_wgs = grid_m * grid_n;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_x(sycl::range<1>(kBM * kBK), h);
    sycl::local_accessor<float, 1> sm_w(sycl::range<1>(kBN * kBK), h);
    h.parallel_for(sycl::nd_range<1>(total_wgs * 256, 256), [=](sycl::nd_item<1> it) {
      const size_t wg = it.get_group(0);
      const int lid = static_cast<int>(it.get_local_id(0));
      const int tm = lid >> 4;
      const int tn = lid & 15;
      const int bm = static_cast<int>(wg / grid_n) * kBM;
      const int bn = static_cast<int>(wg % grid_n) * kBN;
      float acc = 0.0f;
      for (int g = 0; g < ng; ++g) {
        const int k0 = g * kBK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int idx = lid + p * 256;
          const int gr = bm + (idx >> 5);
          sm_x[idx] = (gr < rows) ? static_cast<float>(x_bf16[static_cast<size_t>(gr) * K + k0 + (idx & 31)]) : 0.0f;
        }
        if (fmt == WeightFormat::q8_0) {
          const int8_t *qbase = static_cast<const int8_t *>(wdata);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int idx = lid + p * 256;
            const int gn = bn + (idx >> 5);
            if (gn < N) {
              const float sc = static_cast<float>(wscale[static_cast<size_t>(gn) * ng + g]);
              sm_w[idx] = static_cast<float>(qbase[static_cast<size_t>(gn) * K + k0 + (idx & 31)]) * sc;
            } else {
              sm_w[idx] = 0.0f;
            }
          }
        } else if (fmt == WeightFormat::w4_g32) {
          const uint8_t *w4base = static_cast<const uint8_t *>(wdata);
          const int r = lid >> 4;
          const int j = lid & 15;
          const int gn = bn + r;
          if (gn < N) {
            const float sc = static_cast<float>(wscale[static_cast<size_t>(gn) * ng + g]);
            const uint8_t packed = w4base[static_cast<size_t>(gn) * (K / 2) + g * 16 + j];
            sm_w[r * 32 + 2 * j] = static_cast<float>(static_cast<int>(packed & 0x0Fu) - 8) * sc;
            sm_w[r * 32 + 2 * j + 1] = static_cast<float>(static_cast<int>(packed >> 4) - 8) * sc;
          } else {
            sm_w[r * 32 + 2 * j] = 0.0f;
            sm_w[r * 32 + 2 * j + 1] = 0.0f;
          }
        } else {
          const bf16 *bbase = static_cast<const bf16 *>(wdata);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int idx = lid + p * 256;
            const int gn = bn + (idx >> 5);
            sm_w[idx] = (gn < N) ? static_cast<float>(bbase[static_cast<size_t>(gn) * K + k0 + (idx & 31)]) : 0.0f;
          }
        }
        sycl::group_barrier(it.get_group());
        const float *xr = &sm_x[tm * 32];
        const float *wr = &sm_w[tn * 32];
#pragma unroll
        for (int k = 0; k < 32; ++k) acc += xr[k] * wr[k];
        sycl::group_barrier(it.get_group());
      }
      const int gr = bm + tm;
      const int gn = bn + tn;
      if (gr < rows && gn < N) {
        const float val = acc + (bias_f32 ? bias_f32[gn] : 0.0f);
        write_val(y_out + static_cast<size_t>(gr) * N + gn, gn, val);
      }
    });
  });
}

template <typename OutT>
sycl::event launch_linear(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                          const bf16 *x_bf16, OutT *y_out, int rows,
                          LinearEpilogue epilogue, const bf16 *aux_vec,
                          const GpuPrefillScratch *pf_sc) {
  if constexpr (std::is_same_v<OutT, float>) {
    if (epilogue != LinearEpilogue::None) {
      throw std::invalid_argument("dory2 linear_f32 only supports LinearEpilogue::None");
    }
  }
  if (w.vnni && (w.rows % 16 == 0) && (w.cols % 32 == 0)) {
    DoryLinArgs a{};
    a.wdata = w.data;
    a.wscale = w.scale;
    a.bias = bias_f32;
    a.x = x_bf16;
    a.y = y_out;
    a.aux = aux_vec;
    a.rows = rows;
    a.N = w.rows;
    a.K = w.cols;
    a.ntiles = w.rows / 16;
    a.ng = w.cols / 32;
    a.epilogue = static_cast<uint8_t>(epilogue);
    if (w.fmt == WeightFormat::q8_0) return dispatch_vnni_fmt<WeightFormat::q8_0, OutT>(q, a, w.stream_l2, pf_sc);
    if (w.fmt == WeightFormat::w4_g32) return dispatch_vnni_fmt<WeightFormat::w4_g32, OutT>(q, a, w.stream_l2, pf_sc);
    return dispatch_vnni_fmt<WeightFormat::bf16, OutT>(q, a, w.stream_l2, pf_sc);
  }
  return launch_linear_fallback<OutT>(q, w, bias_f32, x_bf16, y_out, rows, epilogue, aux_vec);
}

// ---- KV Quantization helper ------------------------------------------------------------------------

inline void quant_write_kv_128(const bf16 *k_src, const bf16 *v_src,
                               uint8_t *kc_dst, sycl::half *ks_dst,
                               uint8_t *vc_dst, sycl::half *vs_dst,
                               float *sm_k, float *sm_v, int tid, int kv_bytes,
                               sycl::group<1> grp) {
  const float kv_val = static_cast<float>(k_src[tid]);
  const float vv_val = static_cast<float>(v_src[tid]);
  sm_k[tid] = kv_val;
  sm_v[tid] = vv_val;
  sycl::group_barrier(grp);

  if (kv_bytes == 1) {
    const int g = tid >> 5;
    const int l = tid & 31;
    float *rk = sm_k + 128 + g * 32;
    float *rv = sm_v + 128 + g * 32;

    rk[l] = kv_val;
    rv[l] = vv_val;
    sycl::group_barrier(grp);
    for (int s = 16; s > 0; s >>= 1) {
      if (l < s) {
        rk[l] = sycl::fmin(rk[l], rk[l + s]);
        rv[l] = sycl::fmin(rv[l], rv[l + s]);
      }
      sycl::group_barrier(grp);
    }
    const float kmin = rk[0];
    const float vmin = rv[0];
    sycl::group_barrier(grp);

    rk[l] = kv_val;
    rv[l] = vv_val;
    sycl::group_barrier(grp);
    for (int s = 16; s > 0; s >>= 1) {
      if (l < s) {
        rk[l] = sycl::fmax(rk[l], rk[l + s]);
        rv[l] = sycl::fmax(rv[l], rv[l + s]);
      }
      sycl::group_barrier(grp);
    }
    const float sk = (rk[0] - kmin) / 15.0f;
    const float sv = (rv[0] - vmin) / 15.0f;
    const float ik = (sk > 1e-12f) ? (1.0f / sk) : 0.0f;
    const float iv = (sv > 1e-12f) ? (1.0f / sv) : 0.0f;
    if (l == 0) {
      ks_dst[g * 2 + 0] = sycl::half(sk);
      ks_dst[g * 2 + 1] = sycl::half(kmin);
      vs_dst[g * 2 + 0] = sycl::half(sv);
      vs_dst[g * 2 + 1] = sycl::half(vmin);
    }
    sm_k[tid] = static_cast<float>(clamp_u4((kv_val - kmin) * ik));
    sm_v[tid] = static_cast<float>(clamp_u4((vv_val - vmin) * iv));
    sycl::group_barrier(grp);
    if (tid < 64) {
      const uint8_t k0 = static_cast<uint8_t>(sm_k[2 * tid + 0]);
      const uint8_t k1 = static_cast<uint8_t>(sm_k[2 * tid + 1]);
      kc_dst[tid] = static_cast<uint8_t>((k0 & 0x0Fu) | ((k1 & 0x0Fu) << 4));
      const uint8_t v0 = static_cast<uint8_t>(sm_v[2 * tid + 0]);
      const uint8_t v1 = static_cast<uint8_t>(sm_v[2 * tid + 1]);
      vc_dst[tid] = static_cast<uint8_t>((v0 & 0x0Fu) | ((v1 & 0x0Fu) << 4));
    }
  } else {
    float *rk = sm_k + 128;
    float *rv = sm_v + 128;
    rk[tid] = sycl::fabs(kv_val);
    rv[tid] = sycl::fabs(vv_val);
    sycl::group_barrier(grp);
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s) {
        rk[tid] = sycl::fmax(rk[tid], rk[tid + s]);
        rv[tid] = sycl::fmax(rv[tid], rv[tid + s]);
      }
      sycl::group_barrier(grp);
    }
    const float sk = rk[0] / 127.0f;
    const float sv = rv[0] / 127.0f;
    const float ik = (sk > 1e-12f) ? (1.0f / sk) : 0.0f;
    const float iv = (sv > 1e-12f) ? (1.0f / sv) : 0.0f;
    if (tid == 0) {
      ks_dst[0] = sycl::half(sk);
      vs_dst[0] = sycl::half(sv);
    }
    reinterpret_cast<int8_t *>(kc_dst)[tid] = clamp_i8(kv_val * ik);
    reinterpret_cast<int8_t *>(vc_dst)[tid] = clamp_i8(vv_val * iv);
  }
}

// ---- ESIMD 256B-Coalesced Zero-Barrier Householder-3 GDP (payload = 112 B <= 512 B) ----------------

struct DoryGdpArgs {
  const float *conv_out;
  const bf16 *ba_in;
  const float *A_log;
  const float *dt_bias;
  float *ssm_base;
  bf16 *out_bf16;
  float *spec_ssm_log;
  const int32_t *d_slot_ids;
  const int32_t *d_log_idx;
  int row_stride;
  int b_off;
  int a_off;
  int rows;
  int M;
  int H;
  int HV;
  int conv_dim;
  int vdim;
  int kdim;
  int rep;
  float q_scale;
};

SYCL_ESIMD_FUNCTION inline float esimd_sigmoid(float x) {
  return 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]);
}

SYCL_ESIMD_FUNCTION inline float esimd_softplus(float x) {
  if (x > 20.0f) return x;
  return esimd::log(esimd::simd<float, 1>(1.0f + esimd::exp(esimd::simd<float, 1>(x))[0]))[0];
}

SYCL_ESIMD_FUNCTION inline float esimd_exp1(float x) {
  return esimd::exp(esimd::simd<float, 1>(x))[0];
}

SYCL_ESIMD_FUNCTION inline float esimd_rsqrt1(float x) {
  return esimd::rsqrt(esimd::simd<float, 1>(x))[0];
}

template <int MODE>
class DoryGdpEsimdK;

template <int MODE>
sycl::event launch_gdp_esimd(sycl::queue &q, const DoryGdpArgs &a, int n_batch) {
  const size_t total_wgs = static_cast<size_t>(n_batch) * static_cast<size_t>(a.HV);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryGdpEsimdK<MODE>>(
        sycl::nd_range<1>(total_wgs * 4, 4),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int sub_v = static_cast<int>(it.get_local_id(0));
          const int bi = (MODE == 2) ? (wg / a.HV) : 0;
          const int hv = (MODE == 2) ? (wg % a.HV) : wg;
          const int v_base = sub_v * 8;
          const int hk = hv / a.rep;

          float *S_g = nullptr;
          if constexpr (MODE == 0) {
            S_g = a.ssm_base + static_cast<size_t>(hv) * (32 * 64);
          } else if constexpr (MODE == 1) {
            const int slot = a.d_slot_ids[0];
            S_g = a.ssm_base + (static_cast<size_t>(slot) * a.HV + hv) * (32 * 64);
          } else {
            const int slot = a.d_slot_ids[bi];
            S_g = a.ssm_base + (static_cast<size_t>(slot) * a.HV + hv) * (32 * 64);
          }

          esimd::simd<float, 64> s0 = esimd::block_load<float, 64>(S_g + (v_base + 0) * 64);
          esimd::simd<float, 64> s1 = esimd::block_load<float, 64>(S_g + (v_base + 1) * 64);
          esimd::simd<float, 64> s2 = esimd::block_load<float, 64>(S_g + (v_base + 2) * 64);
          esimd::simd<float, 64> s3 = esimd::block_load<float, 64>(S_g + (v_base + 3) * 64);
          esimd::simd<float, 64> s4 = esimd::block_load<float, 64>(S_g + (v_base + 4) * 64);
          esimd::simd<float, 64> s5 = esimd::block_load<float, 64>(S_g + (v_base + 5) * 64);
          esimd::simd<float, 64> s6 = esimd::block_load<float, 64>(S_g + (v_base + 6) * 64);
          esimd::simd<float, 64> s7 = esimd::block_load<float, 64>(S_g + (v_base + 7) * 64);

          const float neg_A = -esimd_exp1(a.A_log[hv]);
          const float dtb = a.dt_bias[hv];
          const int t_begin = (MODE == 2) ? bi : 0;
          const int t_end = (MODE == 2) ? (bi + 1) : a.rows;

          for (int t = t_begin; t < t_end; ++t) {
            const float *crow = a.conv_out + static_cast<size_t>(t) * a.conv_dim;
            const bf16 *vrow = a.ba_in + static_cast<size_t>(t) * a.row_stride;
            const float decay = esimd_exp1(neg_A * esimd_softplus(static_cast<float>(vrow[a.a_off + hv]) + dtb));
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;

            for (int step = 0; step < a.M; ++step) {
              const float *kp = crow + a.M * a.vdim + step * a.kdim + hk * 64;
              const esimd::simd<float, 64> kv = esimd::block_load<float, 64>(kp);
              const float inv = esimd_rsqrt1(esimd::reduce<float>(kv * kv, std::plus<>()) + 1e-6f);
              const esimd::simd<float, 64> ks = kv * inv;
              const float beta = esimd_sigmoid(static_cast<float>(vrow[a.b_off + step * a.HV + hv]));
              const esimd::simd<float, 8> vv = esimd::block_load<float, 8>(crow + step * a.vdim + hv * 32 + v_base);

              s0 += ((vv[0] - esimd::reduce<float>(s0 * ks, std::plus<>())) * beta) * ks;
              s1 += ((vv[1] - esimd::reduce<float>(s1 * ks, std::plus<>())) * beta) * ks;
              s2 += ((vv[2] - esimd::reduce<float>(s2 * ks, std::plus<>())) * beta) * ks;
              s3 += ((vv[3] - esimd::reduce<float>(s3 * ks, std::plus<>())) * beta) * ks;
              s4 += ((vv[4] - esimd::reduce<float>(s4 * ks, std::plus<>())) * beta) * ks;
              s5 += ((vv[5] - esimd::reduce<float>(s5 * ks, std::plus<>())) * beta) * ks;
              s6 += ((vv[6] - esimd::reduce<float>(s6 * ks, std::plus<>())) * beta) * ks;
              s7 += ((vv[7] - esimd::reduce<float>(s7 * ks, std::plus<>())) * beta) * ks;
            }

            const float *qp = crow + a.M * a.vdim + a.M * a.kdim + hk * 64;
            const esimd::simd<float, 64> qv = esimd::block_load<float, 64>(qp);
            const float qinv = esimd_rsqrt1(esimd::reduce<float>(qv * qv, std::plus<>()) + 1e-6f) * a.q_scale;
            const esimd::simd<float, 64> qs = qv * qinv;

            esimd::simd<float, 8> ov;
            ov[0] = esimd::reduce<float>(s0 * qs, std::plus<>());
            ov[1] = esimd::reduce<float>(s1 * qs, std::plus<>());
            ov[2] = esimd::reduce<float>(s2 * qs, std::plus<>());
            ov[3] = esimd::reduce<float>(s3 * qs, std::plus<>());
            ov[4] = esimd::reduce<float>(s4 * qs, std::plus<>());
            ov[5] = esimd::reduce<float>(s5 * qs, std::plus<>());
            ov[6] = esimd::reduce<float>(s6 * qs, std::plus<>());
            ov[7] = esimd::reduce<float>(s7 * qs, std::plus<>());
            const esimd::simd<bf16, 8> ob = ov;
            esimd::block_store<bf16, 8>(a.out_bf16 + static_cast<size_t>(t) * a.vdim + hv * 32 + v_base, ob);

            if constexpr (MODE != 2) {
              if (a.spec_ssm_log != nullptr) {
                const int base_idx = (MODE == 1 && a.d_log_idx != nullptr) ? a.d_log_idx[0] : 0;
                if (base_idx >= 0) {
                  const int log_row = base_idx + t;
                  float *lg = a.spec_ssm_log + (static_cast<size_t>(log_row) * a.HV + hv) * (32 * 64);
                  esimd::block_store<float, 64>(lg + (v_base + 0) * 64, s0);
                  esimd::block_store<float, 64>(lg + (v_base + 1) * 64, s1);
                  esimd::block_store<float, 64>(lg + (v_base + 2) * 64, s2);
                  esimd::block_store<float, 64>(lg + (v_base + 3) * 64, s3);
                  esimd::block_store<float, 64>(lg + (v_base + 4) * 64, s4);
                  esimd::block_store<float, 64>(lg + (v_base + 5) * 64, s5);
                  esimd::block_store<float, 64>(lg + (v_base + 6) * 64, s6);
                  esimd::block_store<float, 64>(lg + (v_base + 7) * 64, s7);
                }
              }
            }
          }

          esimd::block_store<float, 64>(S_g + (v_base + 0) * 64, s0);
          esimd::block_store<float, 64>(S_g + (v_base + 1) * 64, s1);
          esimd::block_store<float, 64>(S_g + (v_base + 2) * 64, s2);
          esimd::block_store<float, 64>(S_g + (v_base + 3) * 64, s3);
          esimd::block_store<float, 64>(S_g + (v_base + 4) * 64, s4);
          esimd::block_store<float, 64>(S_g + (v_base + 5) * 64, s5);
          esimd::block_store<float, 64>(S_g + (v_base + 6) * 64, s6);
          esimd::block_store<float, 64>(S_g + (v_base + 7) * 64, s7);
        });
  });
}

// ---- Chunk-8 Forward-Decay WY XMX DPAS Householder-3 GDP Prefill (C=8, M=3, U=24, K=64, V=32) ------

struct DoryGdpWyScanArgs {
  const bf16 *wy_W;       // [n_chunks, HV, 2, 4, 256]
  const float *wy_U;      // [n_chunks, HV, 32, 32] ([v_row, u])
  const bf16 *wy_Kdec;    // [n_chunks, HV, 4, 2, 256]
  const bf16 *wy_Qdec;    // [n_chunks, HV, 4, 256]
  const bf16 *wy_Mintra;  // [n_chunks, HV, 2, 256]
  const float *wy_gend;   // [n_chunks, HV]
  float *ssm_slot;        // [HV, 32, 64]
  bf16 *out_bf16;         // [rows, vdim]
  int n_chunks;
  int HV;
  int vdim;
};

class DoryGdpWyScanK;

sycl::event launch_gdp_wy_chunk8(sycl::queue &q, const float *conv_out_f32,
                                 const bf16 *ba_in, int row_stride, int b_off, int a_off,
                                 const float *A_log, const float *dt_bias,
                                 float *ssm_state_slot, bf16 *out_bf16,
                                 int n_chunks, int H, int HV,
                                 const GpuPrefillScratch &pf_sc) {
  const int vdim = HV * 32;
  const int kdim = H * 64;
  const int conv_dim = 3 * vdim + 4 * kdim;
  const int rep = HV / H;
  const float q_scale = 1.0f / std::sqrt(64.0f);

  bf16 *wy_W = pf_sc.wy_W;
  float *wy_U = pf_sc.wy_U;
  bf16 *wy_Kdec = pf_sc.wy_Kdec;
  bf16 *wy_Qdec = pf_sc.wy_Qdec;
  bf16 *wy_Mintra = pf_sc.wy_Mintra;
  float *wy_gend = pf_sc.wy_gend;

  // Stage 1: Single-Subgroup (SIMD32) per-(chunk, hv) WY Precompute with precomputed exp tables + float4 dots!
  const size_t n_wgs = static_cast<size_t>(n_chunks) * static_cast<size_t>(HV);
  sycl::event ev_pre = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(24 * 64), h);
    sycl::local_accessor<float, 1> sm_q(sycl::range<1>(8 * 64), h);
    sycl::local_accessor<float, 1> sm_A(sycl::range<1>(24 * 24), h);
    sycl::local_accessor<float, 1> sm_T(sycl::range<1>(24 * 24), h);
    sycl::local_accessor<float, 1> sm_expG(sycl::range<1>(8), h);
    sycl::local_accessor<float, 1> sm_expDiff(sycl::range<1>(64), h);  // [a*8 + b] = exp(G[a] - G[b]) for a >= b
    sycl::local_accessor<float, 1> sm_beta(sycl::range<1>(24), h);
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          auto sg = it.get_sub_group();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..31 (1 single SIMD32 subgroup!)
          const int ch = static_cast<int>(wg / HV);
          const int hv = static_cast<int>(wg % HV);
          const int hk = hv / rep;
          const int t0 = ch * 8;

          // 1a. Thread 0 computes prefix log-decays G[0..7], exp(G[t]), exp(G[a]-G[b]), and betas[0..23]
          if (tid == 0) {
            const float neg_A = -sycl::exp(A_log[hv]);
            const float dtb = dt_bias[hv];
            float G[8];
            float acc_g = 0.0f;
            for (int t = 0; t < 8; ++t) {
              const bf16 *vrow = ba_in + static_cast<size_t>(t0 + t) * row_stride;
              acc_g += neg_A * d_softplus(static_cast<float>(vrow[a_off + hv]) + dtb, 20.0f);
              G[t] = acc_g;
              sm_expG[t] = sycl::exp(acc_g);
              for (int s = 0; s < 3; ++s) {
                sm_beta[t * 3 + s] = d_sigmoid(static_cast<float>(vrow[b_off + s * HV + hv]));
              }
            }
            for (int a = 0; a < 8; ++a) {
              for (int b = 0; b <= a; ++b) sm_expDiff[a * 8 + b] = sycl::exp(G[a] - G[b]);
            }
            wy_gend[wg] = sm_expG[7];
          }

          // 1b. Threads 0..23 normalize k[0..23]; threads 24..31 normalize q[0..7] * q_scale (float4 vectorized!)
          if (tid < 24) {
            const int t = tid / 3;
            const int s = tid % 3;
            const float *kp = conv_out_f32 + static_cast<size_t>(t0 + t) * conv_dim + 3 * vdim + s * kdim + hk * 64;
            float ss = 0.0f;
            for (int d = 0; d < 64; d += 4) {
              const float v0 = kp[d], v1 = kp[d + 1], v2 = kp[d + 2], v3 = kp[d + 3];
              ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            const float inv = sycl::rsqrt(ss + 1e-6f);
            for (int d = 0; d < 64; ++d) sm_k[tid * 64 + d] = kp[d] * inv;
          } else {
            const int t = tid - 24;
            const float *qp = conv_out_f32 + static_cast<size_t>(t0 + t) * conv_dim + 3 * vdim + 3 * kdim + hk * 64;
            float ss = 0.0f;
            for (int d = 0; d < 64; d += 4) {
              const float v0 = qp[d], v1 = qp[d + 1], v2 = qp[d + 2], v3 = qp[d + 3];
              ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            const float inv = sycl::rsqrt(ss + 1e-6f) * q_scale;
            for (int d = 0; d < 64; ++d) sm_q[t * 64 + d] = qp[d] * inv;
          }
          sycl::group_barrier(sg);

          auto dot64 = [&](const float *a, const float *b) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int d = 0; d < 64; d += 4) {
              s0 += a[d + 0] * b[d + 0];
              s1 += a[d + 1] * b[d + 1];
              s2 += a[d + 2] * b[d + 2];
              s3 += a[d + 3] * b[d + 3];
            }
            return (s0 + s1) + (s2 + s3);
          };
          const float *sm_kp = sm_k.get_multi_ptr<sycl::access::decorated::no>().get();
          const float *sm_qp = sm_q.get_multi_ptr<sycl::access::decorated::no>().get();

          // 2. Build strictly lower-triangular A[24, 24] (0 exp calls!) and init T = I
          for (int idx = tid; idx < 24 * 24; idx += 32) {
            const int u = idx / 24;
            const int j = idx % 24;
            if (j < u) {
              const float dot = dot64(sm_kp + u * 64, sm_kp + j * 64);
              sm_A[idx] = sm_beta[u] * sm_expDiff[(u / 3) * 8 + (j / 3)] * dot;
            } else {
              sm_A[idx] = 0.0f;
            }
            sm_T[idx] = (u == j) ? 1.0f : 0.0f;
          }
          sycl::group_barrier(sg);

          // 3. Single-subgroup forward substitution T = (I + A)^-1 (0 WG barrier stalls!)
          for (int u = 1; u < 24; ++u) {
            if (tid < u) {
              float acc = 0.0f;
              for (int r = tid; r < u; ++r) acc += sm_A[u * 24 + r] * sm_T[r * 24 + tid];
              sm_T[u * 24 + tid] = -acc;
            }
            sycl::group_barrier(sg);
          }

          // 4a. U_mat[v_row=0..31, u=0..31]: thread tid owns v_row = tid!
          float *U_dst = wy_U + wg * (32 * 32) + tid * 32;
          float v_scaled[24];
          for (int j = 0; j < 24; ++j) {
            const int t = j / 3;
            const int s = j % 3;
            const float *vp = conv_out_f32 + static_cast<size_t>(t0 + t) * conv_dim + s * vdim + hv * 32;
            v_scaled[j] = sm_beta[j] * vp[tid];
          }
          for (int u = 0; u < 24; ++u) {
            float acc = 0.0f;
            for (int j = 0; j <= u; ++j) acc += sm_T[u * 24 + j] * v_scaled[j];
            U_dst[u] = acc;
          }
          for (int u = 24; u < 32; ++u) U_dst[u] = 0.0f;

          // 4b. W_vnni (0 exp calls!)
          bf16 *W_dst = wy_W + wg * (2 * 4 * 256);
          const int kt_w = tid / 8;
          const int kp_w = tid % 8;
          const int d0 = tid * 2;
          float ks0[24], ks1[24];
          for (int j = 0; j < 24; ++j) {
            const float fac = sm_beta[j] * sm_expG[j / 3];
            ks0[j] = fac * sm_kp[j * 64 + d0 + 0];
            ks1[j] = fac * sm_kp[j * 64 + d0 + 1];
          }
          for (int u = 0; u < 32; ++u) {
            float w0 = 0.0f, w1 = 0.0f;
            if (u < 24) {
              for (int j = 0; j <= u; ++j) {
                const float tv = sm_T[u * 24 + j];
                w0 += tv * ks0[j];
                w1 += tv * ks1[j];
              }
            }
            const int nt = u / 16;
            const int n = u % 16;
            bf16 *bp = W_dst + (nt * 4 + kt_w) * 256 + kp_w * 32 + n * 2;
            bp[0] = bf16(w0);
            bp[1] = bf16(w1);
          }

          // 4c. Qdec_vnni (0 exp calls!)
          bf16 *Q_dst = wy_Qdec + wg * (4 * 256);
          for (int n = 0; n < 16; ++n) {
            bf16 *bp = Q_dst + kt_w * 256 + kp_w * 32 + n * 2;
            if (n < 8) {
              const float gfac = sm_expG[n];
              bp[0] = bf16(gfac * sm_qp[n * 64 + d0 + 0]);
              bp[1] = bf16(gfac * sm_qp[n * 64 + d0 + 1]);
            } else {
              bp[0] = bf16(0.0f);
              bp[1] = bf16(0.0f);
            }
          }

          // 4d. Kdec_vnni (0 exp calls!)
          bf16 *K_dst = wy_Kdec + wg * (4 * 2 * 256);
          for (int pass = 0; pass < 2; ++pass) {
            const int d = pass * 32 + tid;
            const int nt = d / 16;
            const int n = d % 16;
            for (int kt = 0; kt < 2; ++kt) {
              for (int kp = 0; kp < 8; ++kp) {
                const int u0 = kt * 16 + kp * 2 + 0;
                const int u1 = u0 + 1;
                const float v0 = (u0 < 24) ? (sm_expDiff[7 * 8 + (u0 / 3)] * sm_kp[u0 * 64 + d]) : 0.0f;
                const float v1 = (u1 < 24) ? (sm_expDiff[7 * 8 + (u1 / 3)] * sm_kp[u1 * 64 + d]) : 0.0f;
                bf16 *bp = K_dst + (nt * 2 + kt) * 256 + kp * 32 + n * 2;
                bp[0] = bf16(v0);
                bp[1] = bf16(v1);
              }
            }
          }

          // 4e. Mintra_vnni (0 exp calls, vectorized dot64!)
          bf16 *M_dst = wy_Mintra + wg * (2 * 256);
          const int kt_m = tid / 16;
          const int n_m = tid % 16;
          for (int kp = 0; kp < 8; ++kp) {
            const int u0 = kt_m * 16 + kp * 2 + 0;
            const int u1 = u0 + 1;
            float m0 = 0.0f, m1 = 0.0f;
            if (n_m < 8) {
              const int lim = n_m * 3 + 2;
              if (u0 <= lim) m0 = sm_expDiff[n_m * 8 + (u0 / 3)] * dot64(sm_qp + n_m * 64, sm_kp + u0 * 64);
              if (u1 <= lim) m1 = sm_expDiff[n_m * 8 + (u1 / 3)] * dot64(sm_qp + n_m * 64, sm_kp + u1 * 64);
            }
            bf16 *bp = M_dst + kt_m * 256 + kp * 32 + n_m * 2;
            bp[0] = bf16(m0);
            bp[1] = bf16(m1);
          }
        });
  });

  // Stage 2: ESIMD XMX DPAS Chunk-8 Scan (4 threads/hv = 384 threads, 72 GRFs, 0 barriers, 0 arrays!)
  DoryGdpWyScanArgs sa{wy_W, wy_U, wy_Kdec, wy_Qdec, wy_Mintra, wy_gend, ssm_state_slot, out_bf16, n_chunks, HV, vdim};
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_pre);
    h.parallel_for<DoryGdpWyScanK>(
        sycl::nd_range<1>(static_cast<size_t>(HV) * 4, 4),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const int hv = static_cast<int>(it.get_group(0));
          const int sub_v = static_cast<int>(it.get_local_id(0));  // 0..3 -> 8 V-rows
          const int v_base = sub_v * 8;
          float *S_g = sa.ssm_slot + static_cast<size_t>(hv) * (32 * 64);

          // Load S[v_base..v_base+7, 0..63] into 4 x [8, 16] FP32 tiles s0..s3 (32 GRFs!)
          esimd::simd<float, 128> s0, s1, s2, s3;
#pragma unroll
          for (int vi = 0; vi < 8; ++vi) {
            const float *sr = S_g + (v_base + vi) * 64;
            s0.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(sr + 0);
            s1.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(sr + 16);
            s2.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(sr + 32);
            s3.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(sr + 48);
          }

          auto load_b = [](const bf16 *p) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, 256> {
            esimd::simd<bf16, 256> b;
            b.select<128, 1>(0) = esimd::block_load<bf16, 128>(p);
            b.select<128, 1>(128) = esimd::block_load<bf16, 128>(p + 128);
            return b;
          };

          for (int ch = 0; ch < sa.n_chunks; ++ch) {
            const size_t idx = static_cast<size_t>(ch) * sa.HV + hv;
            const esimd::simd<bf16, 128> sb0 = s0;
            const esimd::simd<bf16, 128> sb1 = s1;
            const esimd::simd<bf16, 128> sb2 = s2;
            const esimd::simd<bf16, 128> sb3 = s3;

            // 1. P[8, 32] = S[8, 64] * W[32, 64]^T
            const bf16 *Wp = sa.wy_W + idx * (2 * 4 * 256);
            esimd::simd<float, 128> p0(0.0f), p1(0.0f);
            p0 = xmx::dpas<8, 8, float, float, bf16, bf16>(p0, load_b(Wp + 0 * 256), sb0);
            p0 = xmx::dpas<8, 8, float, float, bf16, bf16>(p0, load_b(Wp + 1 * 256), sb1);
            p0 = xmx::dpas<8, 8, float, float, bf16, bf16>(p0, load_b(Wp + 2 * 256), sb2);
            p0 = xmx::dpas<8, 8, float, float, bf16, bf16>(p0, load_b(Wp + 3 * 256), sb3);
            p1 = xmx::dpas<8, 8, float, float, bf16, bf16>(p1, load_b(Wp + 4 * 256), sb0);
            p1 = xmx::dpas<8, 8, float, float, bf16, bf16>(p1, load_b(Wp + 5 * 256), sb1);
            p1 = xmx::dpas<8, 8, float, float, bf16, bf16>(p1, load_b(Wp + 6 * 256), sb2);
            p1 = xmx::dpas<8, 8, float, float, bf16, bf16>(p1, load_b(Wp + 7 * 256), sb3);

            // 2. Delta[8, 32] = U_mat[v_base..+7, 0..31] - P[8, 32]
            const float *Up = sa.wy_U + idx * (32 * 32) + v_base * 32;
            esimd::simd<float, 128> u0, u1;
#pragma unroll
            for (int vi = 0; vi < 8; ++vi) {
              u0.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(Up + vi * 32 + 0);
              u1.select<16, 1>(vi * 16) = esimd::block_load<float, 16>(Up + vi * 32 + 16);
            }
            const esimd::simd<bf16, 128> d0 = u0 - p0;
            const esimd::simd<bf16, 128> d1 = u1 - p1;

            // 3. O[8, 8] (in cols 0..7 of [8, 16]) = S * Qdec^T + Delta * Mintra^T
            const bf16 *Qp = sa.wy_Qdec + idx * (4 * 256);
            const bf16 *Mp = sa.wy_Mintra + idx * (2 * 256);
            esimd::simd<float, 128> omat(0.0f);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Qp + 0 * 256), sb0);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Qp + 1 * 256), sb1);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Qp + 2 * 256), sb2);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Qp + 3 * 256), sb3);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Mp + 0 * 256), d0);
            omat = xmx::dpas<8, 8, float, float, bf16, bf16>(omat, load_b(Mp + 1 * 256), d1);

            // Store 8 tokens x 8 V-rows to out_bf16
            const int t0 = ch * 8;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              const esimd::simd<bf16, 8> ot = omat.select<8, 16>(t);
              esimd::block_store<bf16, 8>(sa.out_bf16 + static_cast<size_t>(t0 + t) * sa.vdim + hv * 32 + v_base, ot);
            }

            // 4. S[8, 64] = Gend * S + Delta[8, 32] * Kdec[32, 64]
            const float g_end = sa.wy_gend[idx];
            const bf16 *Kp = sa.wy_Kdec + idx * (4 * 2 * 256);
            s0 *= g_end; s1 *= g_end; s2 *= g_end; s3 *= g_end;
            s0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s0, load_b(Kp + 0 * 256), d0);
            s0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s0, load_b(Kp + 1 * 256), d1);
            s1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s1, load_b(Kp + 2 * 256), d0);
            s1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s1, load_b(Kp + 3 * 256), d1);
            s2 = xmx::dpas<8, 8, float, float, bf16, bf16>(s2, load_b(Kp + 4 * 256), d0);
            s2 = xmx::dpas<8, 8, float, float, bf16, bf16>(s2, load_b(Kp + 5 * 256), d1);
            s3 = xmx::dpas<8, 8, float, float, bf16, bf16>(s3, load_b(Kp + 6 * 256), d0);
            s3 = xmx::dpas<8, 8, float, float, bf16, bf16>(s3, load_b(Kp + 7 * 256), d1);
          }

          // Write updated S back to global memory
#pragma unroll
          for (int vi = 0; vi < 8; ++vi) {
            float *sr = S_g + (v_base + vi) * 64;
            esimd::block_store<float, 16>(sr + 0, s0.select<16, 1>(vi * 16));
            esimd::block_store<float, 16>(sr + 16, s1.select<16, 1>(vi * 16));
            esimd::block_store<float, 16>(sr + 32, s2.select<16, 1>(vi * 16));
            esimd::block_store<float, 16>(sr + 48, s3.select<16, 1>(vi * 16));
          }
        });
  });
}

// ---- Cooperative 2-Thread SLM ESIMD XMX FlashAttention-2 Pure NoPE GQA (BQ=8, BK=16, D=128) --------

struct DoryFaArgs {
  const bf16 *qkv_in;
  const uint8_t *k_codes;
  const sycl::half *k_scales;
  const uint8_t *v_codes;
  const sycl::half *v_scales;
  bf16 *out_bf16;
  const int32_t *d_slot;
  const int32_t *d_pos0;
  int qkv_stride;
  int slot_val;
  int pos0_val;
  int rows;
  int max_ctx;
  int q_heads;
  int kv_heads;
  int rep;
  int n_qb;
  float scale;
};

// Load 64 dims of K or V for 1 token in ONE single 32B (int4) or 64B (int8) LSC burst!
template <int KV_BYTES>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 64> load_kv_64(const uint8_t *codes, const sycl::half *scales,
                                                            size_t kv_idx, int d_half) {
  if constexpr (KV_BYTES == 1) {
    // 64 dims = 32 packed bytes (1 load!) + 2 groups of 32 = 4 half scales (1 load!)
    esimd::simd<uint8_t, 32> b = esimd::block_load<uint8_t, 32>(codes + kv_idx * 64 + d_half * 32);
    const esimd::simd<float, 4> sc = esimd::block_load<sycl::half, 4>(scales + kv_idx * 8 + d_half * 4);
    const float s0 = sc[0], m0 = sc[1], s1 = sc[2], m1 = sc[3];
    esimd::simd<uint8_t, 32> q0, q1;
    q0.select<16, 2>(0) = b.select<16, 1>(0) & uint8_t(0x0Fu);
    q0.select<16, 2>(1) = b.select<16, 1>(0) >> 4;
    q1.select<16, 2>(0) = b.select<16, 1>(16) & uint8_t(0x0Fu);
    q1.select<16, 2>(1) = b.select<16, 1>(16) >> 4;
    esimd::simd<bf16, 64> out;
    out.select<32, 1>(0) = esimd::simd<float, 32>(q0) * s0 + m0;
    out.select<32, 1>(32) = esimd::simd<float, 32>(q1) * s1 + m1;
    return out;
  } else {
    const float sc = static_cast<float>(scales[kv_idx]);
    const esimd::simd<int8_t, 64> c =
        esimd::block_load<int8_t, 64>(reinterpret_cast<const int8_t *>(codes) + kv_idx * 128 + d_half * 64);
    return esimd::simd<float, 64>(c) * sc;
  }
}

template <int KV_BYTES, bool DEV_PTR>
class DoryNopeFa2CoopK;

template <int KV_BYTES, bool DEV_PTR>
sycl::event launch_nope_fa2(sycl::queue &q, const DoryFaArgs &a) {
  // Cooperative 2-thread WG (d_half=0 owns d=0..63, d_half=1 owns d=64..127).
  // Strict power-of-2 WG=2, 100% uniform loop/barriers, 2x less Q*K^T & 4x fewer KV loads!
  const size_t n_wgs = static_cast<size_t>(a.q_heads) * static_cast<size_t>(a.n_qb);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryNopeFa2CoopK<KV_BYTES, DEV_PTR>>(
        sycl::nd_range<1>(n_wgs * 2u, 2u),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          // SLM layout (1024 B): [0..511]=S_half1 (128 float), [512..767]=p_bf16 (128 bf16), [768..799]=alpha (8 float), [800..831]=l_cur (8 float)
          esimd::slm_init<1024>();
          const size_t pair_id = it.get_group(0);
          const int d_half = static_cast<int>(it.get_local_id(0));  // 0 or 1
          const int qh = static_cast<int>(pair_id / a.n_qb);
          const int qb = static_cast<int>(pair_id % a.n_qb);
          const int kh = qh / a.rep;
          const int r0 = qb * 8;
          const int r_valid = (a.rows - r0 < 8) ? (a.rows - r0) : 8;
          const int slot = DEV_PTR ? a.d_slot[0] : a.slot_val;
          const int pos0 = DEV_PTR ? a.d_pos0[0] : a.pos0_val;
          const int max_tok = ((pos0 + r0 + r_valid) < a.max_ctx) ? (pos0 + r0 + r_valid) : a.max_ctx;
          const size_t slot_base = static_cast<size_t>(slot) * a.max_ctx;
          const int d_base = d_half * 64;

          // Load this half's Q[8, 64] ONCE into 4 x [8, 16] BF16 registers (16 GRFs total!)
          esimd::simd<bf16, 128> q0(bf16(0.0f)), q1(bf16(0.0f)), q2(bf16(0.0f)), q3(bf16(0.0f));
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (r < r_valid) {
              const bf16 *qp = a.qkv_in + static_cast<size_t>(r0 + r) * a.qkv_stride +
                               static_cast<size_t>(qh) * 128 + d_base;
              q0.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(qp + 0);
              q1.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(qp + 16);
              q2.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(qp + 32);
              q3.select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(qp + 48);
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
          esimd::simd<float, 8> m_cur(-1e30f);
          esimd::simd<float, 8> l_cur(0.0f);

          for (int tok0 = 0; tok0 < max_tok; tok0 += 16) {
            const int t_cnt = ((max_tok - tok0) < 16) ? (max_tok - tok0) : 16;

            // 1. Each thread computes its 64-dim half of S[8, 16] = Q_half * K_half^T (4 DPAS, 16 coalesced KV loads!)
            esimd::simd<uint32_t, 128> k0_32(0u), k1_32(0u), k2_32(0u), k3_32(0u);
            for (int t = 0; t < t_cnt; ++t) {
              const size_t kv_idx = (slot_base + tok0 + t) * a.kv_heads + kh;
              esimd::simd<bf16, 64> kb = load_kv_64<KV_BYTES>(a.k_codes, a.k_scales, kv_idx, d_half);
              esimd::simd<uint32_t, 32> ku = kb.bit_cast_view<uint32_t>().read();
              k0_32.select<8, 16>(t) = ku.select<8, 1>(0);
              k1_32.select<8, 16>(t) = ku.select<8, 1>(8);
              k2_32.select<8, 16>(t) = ku.select<8, 1>(16);
              k3_32.select<8, 16>(t) = ku.select<8, 1>(24);
            }
            esimd::simd<float, 128> S_half(0.0f);
            S_half = xmx::dpas<8, 8, float, float, bf16, bf16>(S_half, k0_32.bit_cast_view<bf16>().read(), q0);
            S_half = xmx::dpas<8, 8, float, float, bf16, bf16>(S_half, k1_32.bit_cast_view<bf16>().read(), q1);
            S_half = xmx::dpas<8, 8, float, float, bf16, bf16>(S_half, k2_32.bit_cast_view<bf16>().read(), q2);
            S_half = xmx::dpas<8, 8, float, float, bf16, bf16>(S_half, k3_32.bit_cast_view<bf16>().read(), q3);

            if (d_half == 1) {
              esimd::slm_block_store<float, 64>(0u, S_half.select<64, 1>(0));
              esimd::slm_block_store<float, 64>(256u, S_half.select<64, 1>(64));
            }
            esimd::barrier();

            // 2. Thread 0 sums S = S_half0 + S_half1, runs causal online softmax, broadcasts p_bf16 + alpha
            esimd::simd<bf16, 128> p_bf16(bf16(0.0f));
            esimd::simd<float, 8> alpha_v(1.0f);
            if (d_half == 0) {
              esimd::simd<float, 128> S;
              S.select<64, 1>(0) = S_half.select<64, 1>(0) + esimd::slm_block_load<float, 64>(0u);
              S.select<64, 1>(64) = S_half.select<64, 1>(64) + esimd::slm_block_load<float, 64>(256u);
              const esimd::simd<int, 16> tidx = esimd::simd<int, 16>(0, 1);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                if (r >= r_valid) continue;
                const int seq_r = ((pos0 + r0 + r + 1) < a.max_ctx) ? (pos0 + r0 + r + 1) : a.max_ctx;
                const int lim = seq_r - tok0;
                if (lim <= 0) continue;
                const int eff = (lim < t_cnt) ? lim : t_cnt;
                esimd::simd<float, 16> sr = S.select<16, 1>(r * 16) * a.scale;
                const auto mask_oob = (tidx >= eff);
                sr.merge(esimd::simd<float, 16>(-1e30f), mask_oob);
                const float rmax = esimd::hmax<float>(sr);
                const float mo = m_cur[r];
                const float mn = (mo > rmax) ? mo : rmax;
                const float alpha = (mo > -1e29f) ? esimd_exp1(mo - mn) : 0.0f;
                esimd::simd<float, 16> pr = esimd::exp(sr - mn);
                pr.merge(esimd::simd<float, 16>(0.0f), mask_oob);
                l_cur[r] = l_cur[r] * alpha + esimd::reduce<float>(pr, std::plus<>());
                m_cur[r] = mn;
                alpha_v[r] = alpha;
                p_bf16.select<16, 1>(r * 16) = esimd::simd<bf16, 16>(pr);
              }
              esimd::slm_block_store<bf16, 128>(512u, p_bf16);
              esimd::slm_block_store<float, 8>(768u, alpha_v);
            }
            esimd::barrier();

            if (d_half == 1) {
              p_bf16 = esimd::slm_block_load<bf16, 128>(512u);
              alpha_v = esimd::slm_block_load<float, 8>(768u);
            }

#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const float av = alpha_v[r];
              if (av != 1.0f) {
                o0.select<16, 1>(r * 16) *= av;
                o1.select<16, 1>(r * 16) *= av;
                o2.select<16, 1>(r * 16) *= av;
                o3.select<16, 1>(r * 16) *= av;
              }
            }

            // 3. Each thread loads its 64-dim half of V (16 coalesced loads!) and runs 4 DPAS
            esimd::simd<bf16, 256> v0(bf16(0.0f)), v1(bf16(0.0f)), v2(bf16(0.0f)), v3(bf16(0.0f));
            for (int t = 0; t < t_cnt; ++t) {
              const size_t kv_idx = (slot_base + tok0 + t) * a.kv_heads + kh;
              esimd::simd<bf16, 64> vb = load_kv_64<KV_BYTES>(a.v_codes, a.v_scales, kv_idx, d_half);
              const int off = (t >> 1) * 32 + (t & 1);
              v0.select<16, 2>(off) = vb.select<16, 1>(0);
              v1.select<16, 2>(off) = vb.select<16, 1>(16);
              v2.select<16, 2>(off) = vb.select<16, 1>(32);
              v3.select<16, 2>(off) = vb.select<16, 1>(48);
            }
            o0 = xmx::dpas<8, 8, float, float, bf16, bf16>(o0, v0, p_bf16);
            o1 = xmx::dpas<8, 8, float, float, bf16, bf16>(o1, v1, p_bf16);
            o2 = xmx::dpas<8, 8, float, float, bf16, bf16>(o2, v2, p_bf16);
            o3 = xmx::dpas<8, 8, float, float, bf16, bf16>(o3, v3, p_bf16);
          }

          if (d_half == 0) {
            esimd::slm_block_store<float, 8>(800u, l_cur);
          }
          esimd::barrier();
          if (d_half == 1) {
            l_cur = esimd::slm_block_load<float, 8>(800u);
          }

          const int q_dim = a.q_heads * 128;
          for (int r = 0; r < r_valid; ++r) {
            const float lr = l_cur[r];
            const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
            bf16 *op = a.out_bf16 + static_cast<size_t>(r0 + r) * q_dim + static_cast<size_t>(qh) * 128 + d_base;
            esimd::block_store<bf16, 16>(op + 0, esimd::simd<bf16, 16>(o0.select<16, 1>(r * 16) * inv_l));
            esimd::block_store<bf16, 16>(op + 16, esimd::simd<bf16, 16>(o1.select<16, 1>(r * 16) * inv_l));
            esimd::block_store<bf16, 16>(op + 32, esimd::simd<bf16, 16>(o2.select<16, 1>(r * 16) * inv_l));
            esimd::block_store<bf16, 16>(op + 48, esimd::simd<bf16, 16>(o3.select<16, 1>(r * 16) * inv_l));
          }
        });
  });
}

// Scalar reference NoPE GQA (used for rows <= 4, single_dev verify with small rows, or XEN_DORY2_FAST_FA=0)
template <bool DEV_PTR>
sycl::event launch_nope_gqa_scalar(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                   const GpuKvLayer &kv, bf16 *out_bf16,
                                   int slot_val, int pos0_val,
                                   const int32_t *d_slot, const int32_t *d_pos0,
                                   int rows, int max_ctx,
                                   int q_heads, int kv_heads, int kv_bytes) {
  const int rep = q_heads / kv_heads;
  const int q_dim = q_heads * 128;
  const float scale = 1.0f / sycl::sqrt(128.0f);
  constexpr int kSgs = 4;
  constexpr int kWg = kSgs * 16;
  const size_t total_hq = static_cast<size_t>(rows) * static_cast<size_t>(q_heads);
  const size_t n_wgs = (total_hq + kSgs - 1) / kSgs;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const size_t idx = static_cast<size_t>(it.get_group(0)) * kSgs + sg_id;
          if (idx >= total_hq) return;
          const int r = static_cast<int>(idx / q_heads);
          const int qh = static_cast<int>(idx % q_heads);
          const int kh = qh / rep;
          const int slot = DEV_PTR ? d_slot[0] : slot_val;
          const int pos0 = DEV_PTR ? d_pos0[0] : pos0_val;
          const int seq_len = sycl::min(pos0 + r + 1, max_ctx);

          const bf16 *qp = qkv_in + static_cast<size_t>(r) * qkv_stride + static_cast<size_t>(qh) * 128;
          float qv[8], ov[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            qv[k] = static_cast<float>(qp[k * 16 + lane]) * scale;
            ov[k] = 0.0f;
          }
          float m_cur = -1e30f, l_cur = 0.0f;
          const size_t slot_base = static_cast<size_t>(slot) * max_ctx;

          for (int tok = 0; tok < seq_len; ++tok) {
            const size_t kv_idx = (slot_base + tok) * kv_heads + kh;
            float dot = 0.0f;
            float vv[8];
            if (kv_bytes == 1) {
              const uint8_t *kc = kv.k_codes + kv_idx * 64;
              const sycl::half *ks = kv.k_scales + kv_idx * 8;
              const uint8_t *vc = kv.v_codes + kv_idx * 64;
              const sycl::half *vs = kv.v_scales + kv_idx * 8;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int d = k * 16 + lane;
                const int g = d >> 5;
                const uint8_t kb = kc[d >> 1];
                const int kq = (d & 1) ? static_cast<int>(kb >> 4) : static_cast<int>(kb & 0x0Fu);
                dot += qv[k] * (static_cast<float>(kq) * static_cast<float>(ks[g * 2]) + static_cast<float>(ks[g * 2 + 1]));
                const uint8_t vb = vc[d >> 1];
                const int vq = (d & 1) ? static_cast<int>(vb >> 4) : static_cast<int>(vb & 0x0Fu);
                vv[k] = static_cast<float>(vq) * static_cast<float>(vs[g * 2]) + static_cast<float>(vs[g * 2 + 1]);
              }
            } else {
              const int8_t *kc = reinterpret_cast<const int8_t *>(kv.k_codes) + kv_idx * 128;
              const float ks = static_cast<float>(kv.k_scales[kv_idx]);
              const int8_t *vc = reinterpret_cast<const int8_t *>(kv.v_codes) + kv_idx * 128;
              const float vs = static_cast<float>(kv.v_scales[kv_idx]);
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int d = k * 16 + lane;
                dot += qv[k] * (static_cast<float>(kc[d]) * ks);
                vv[k] = static_cast<float>(vc[d]) * vs;
              }
            }
            const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float m_new = sycl::fmax(m_cur, sc_val);
            const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
            const float p = sycl::exp(sc_val - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = ov[k] * alpha + p * vv[k];
          }
          const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
          bf16 *op = out_bf16 + static_cast<size_t>(r) * q_dim + static_cast<size_t>(qh) * 128;
#pragma unroll
          for (int k = 0; k < 8; ++k) op[k * 16 + lane] = bf16(ov[k] * inv_l);
        });
  });
}

}  // namespace

// ---- Public Kernel Entrypoints ---------------------------------------------------------------------

sycl::event k_dory2_embed_lookup(sycl::queue &q, const GpuMat &embed, const int32_t *tokens_dev,
                                 bf16 *out_bf16, int rows) {
  const int H = embed.cols;
  const int V = embed.rows;
  const int ng = H / 32;
  const WeightFormat fmt = embed.fmt;
  const void *edata = embed.data;
  const bf16 *escale = embed.scale;
  constexpr int kWg = 256;
  const int wgs_per_row = (H + kWg - 1) / kWg;
  const size_t n_wgs = static_cast<size_t>(rows) * static_cast<size_t>(wgs_per_row);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int r = wg / wgs_per_row;
      const int c = (wg % wgs_per_row) * kWg + static_cast<int>(it.get_local_id(0));
      if (r >= rows || c >= H) return;
      int32_t tok = tokens_dev[r];
      if (tok < 0 || tok >= V) tok = 0;
      bf16 v = bf16(0.0f);
      if (fmt == WeightFormat::q8_0) {
        const int8_t qv = static_cast<const int8_t *>(edata)[static_cast<size_t>(tok) * H + c];
        const float sc = static_cast<float>(escale[static_cast<size_t>(tok) * ng + (c >> 5)]);
        v = bf16(static_cast<float>(qv) * sc);
      } else if (fmt == WeightFormat::w4_g32) {
        const uint8_t b = static_cast<const uint8_t *>(edata)[static_cast<size_t>(tok) * (H / 2) + (c >> 1)];
        const int qv = ((c & 1) ? static_cast<int>(b >> 4) : static_cast<int>(b & 0x0Fu)) - 8;
        const float sc = static_cast<float>(escale[static_cast<size_t>(tok) * ng + (c >> 5)]);
        v = bf16(static_cast<float>(qv) * sc);
      } else {
        v = static_cast<const bf16 *>(edata)[static_cast<size_t>(tok) * H + c];
      }
      out_bf16[static_cast<size_t>(r) * H + c] = v;
    });
  });
}

sycl::event k_dory2_linear_bf16(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                                const bf16 *x_bf16, bf16 *y_bf16, int rows,
                                LinearEpilogue epilogue, const bf16 *aux_vec,
                                const GpuPrefillScratch *pf_sc) {
  return launch_linear<bf16>(q, w, bias_f32, x_bf16, y_bf16, rows, epilogue, aux_vec, pf_sc);
}

sycl::event k_dory2_linear_f32(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                               const bf16 *x_bf16, float *y_f32, int rows) {
  return launch_linear<float>(q, w, bias_f32, x_bf16, y_f32, rows, LinearEpilogue::None, nullptr, nullptr);
}

sycl::event k_dory2_gdp_vkqz_ba_fused(sycl::queue &q, const GpuMat &w_vkqz, const GpuMat &w_ba,
                                      const bf16 *x_bf16, bf16 *y_vkqz, bf16 *y_ba, int rows) {
  if (rows <= 8 && w_vkqz.vnni && w_ba.vnni && w_vkqz.cols == w_ba.cols &&
      (w_vkqz.rows % 16 == 0) && (w_ba.rows % 16 == 0) && (w_vkqz.cols % 32 == 0) &&
      (w_vkqz.fmt == WeightFormat::q8_0 || w_vkqz.fmt == WeightFormat::w4_g32) &&
      w_ba.fmt == WeightFormat::q8_0) {
    DoryFusedVkqzBaArgs a{};
    a.w_vkqz = w_vkqz.data;
    a.s_vkqz = w_vkqz.scale;
    a.w_ba = w_ba.data;
    a.s_ba = w_ba.scale;
    a.x = x_bf16;
    a.y_vkqz = y_vkqz;
    a.y_ba = y_ba;
    a.rows = rows;
    a.N_vkqz = w_vkqz.rows;
    a.N_ba = w_ba.rows;
    a.K = w_vkqz.cols;
    a.nt_vkqz = w_vkqz.rows / 16;
    a.nt_ba = w_ba.rows / 16;
    a.ng = w_vkqz.cols / 32;
    const bool st = w_vkqz.stream_l2;
    auto dispatch_m = [&]<WeightFormat FV, bool ST>() -> sycl::event {
      if (rows == 1) return launch_gdp_vkqz_ba<FV, WeightFormat::q8_0, 1, 2, ST>(q, a);
      if (rows <= 2) return launch_gdp_vkqz_ba<FV, WeightFormat::q8_0, 2, 2, ST>(q, a);
      if (rows <= 4) return launch_gdp_vkqz_ba<FV, WeightFormat::q8_0, 4, 2, ST>(q, a);
      return launch_gdp_vkqz_ba<FV, WeightFormat::q8_0, 8, 2, ST>(q, a);
    };
    if (w_vkqz.fmt == WeightFormat::w4_g32) {
      return st ? dispatch_m.template operator()<WeightFormat::w4_g32, true>()
                : dispatch_m.template operator()<WeightFormat::w4_g32, false>();
    }
    return st ? dispatch_m.template operator()<WeightFormat::q8_0, true>()
              : dispatch_m.template operator()<WeightFormat::q8_0, false>();
  }
  k_dory2_linear_bf16(q, w_vkqz, nullptr, x_bf16, y_vkqz, rows);
  return k_dory2_linear_bf16(q, w_ba, nullptr, x_bf16, y_ba, rows);
}

sycl::event k_dory2_rms_cond_norm(sycl::queue &q, const bf16 *x, const bf16 *norm_w,
                                  const bf16 *scale, const bf16 *shift,
                                  bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(r) * hidden;
      bf16 *orow = out + static_cast<size_t>(r) * hidden;
      float ss = 0.0f;
      for (int i = tid; i < hidden; i += kWg) {
        const float v = static_cast<float>(xr[i]);
        ss += v * v;
      }
      sm[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int s = kWg / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
      for (int i = tid; i < hidden; i += kWg) {
        float y = static_cast<float>(bf16(static_cast<float>(xr[i]) * rstd * static_cast<float>(norm_w[i])));
        if (scale != nullptr) {
          y = static_cast<float>(scale[i]) * y + static_cast<float>(shift[i]);
        }
        orow[i] = bf16(y);
      }
    });
  });
}

sycl::event k_dory2_mul_vec_inplace(sycl::queue &q, bf16 *x, const bf16 *vec, int rows, int dim) {
  constexpr int kWg = 256;
  const int64_t total = static_cast<int64_t>(rows) * dim;
  const size_t n_wgs = static_cast<size_t>((total + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
      if (idx >= total) return;
      x[idx] = bf16(static_cast<float>(x[idx]) * static_cast<float>(vec[static_cast<int>(idx % dim)]));
    });
  });
}

sycl::event k_dory2_add_inplace(sycl::queue &q, bf16 *dst, const bf16 *src, int64_t n) {
  constexpr int kWg = 256;
  const size_t n_wgs = static_cast<size_t>((n + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
      if (idx >= n) return;
      dst[idx] = bf16(static_cast<float>(dst[idx]) + static_cast<float>(src[idx]));
    });
  });
}

sycl::event k_dory2_gated_resid(sycl::queue &q, bf16 *x, const bf16 *m, const bf16 *gate, int rows, int hidden) {
  constexpr int kWg = 256;
  const int64_t total = static_cast<int64_t>(rows) * hidden;
  const size_t n_wgs = static_cast<size_t>((total + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
      if (idx >= total) return;
      const float mv = static_cast<float>(m[idx]);
      const float g = gate ? static_cast<float>(gate[static_cast<int>(idx % hidden)]) : 1.0f;
      x[idx] = bf16(static_cast<float>(x[idx]) + static_cast<float>(bf16(mv * g)));
    });
  });
}

sycl::event k_dory2_relu2_inplace(sycl::queue &q, bf16 *x, int64_t n) {
  constexpr int kWg = 256;
  const size_t n_wgs = static_cast<size_t>((n + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
      if (idx >= n) return;
      const float v = static_cast<float>(x[idx]);
      const float r = v > 0.0f ? v : 0.0f;
      x[idx] = bf16(r * r);
    });
  });
}

sycl::event k_dory2_loop_entry(sycl::queue &q, bf16 *state, const bf16 *input_h,
                               const bf16 *entry_norm, const bf16 *entry_scale,
                               const bf16 *entry_shift, const bf16 *input_mix,
                               bf16 *loop_input, bf16 *x_out,
                               int rows, int hidden, int step, bool use_input_mix, float eps) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const size_t off = static_cast<size_t>(r) * hidden;
      float ss = 0.0f;
      for (int i = tid; i < hidden; i += kWg) {
        const bf16 ih = input_h[off + i];
        if (step == 0) {
          state[off + i] = ih;
          const bf16 li = bf16(static_cast<float>(ih) + static_cast<float>(ih));
          loop_input[off + i] = li;
          x_out[off + i] = li;
        } else {
          const bf16 li = bf16(static_cast<float>(state[off + i]) + static_cast<float>(ih));
          loop_input[off + i] = li;
          const float v = static_cast<float>(li);
          ss += v * v;
        }
      }
      if (step == 0) return;
      sm[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int s = kWg / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
      for (int i = tid; i < hidden; i += kWg) {
        const float en = static_cast<float>(bf16(static_cast<float>(loop_input[off + i]) * rstd * static_cast<float>(entry_norm[i])));
        float v = static_cast<float>(entry_scale[i]) * en + static_cast<float>(entry_shift[i]);
        if (use_input_mix && input_mix != nullptr) {
          v += static_cast<float>(input_mix[i]) * static_cast<float>(input_h[off + i]);
        }
        x_out[off + i] = bf16(v);
      }
    });
  });
}

sycl::event k_dory2_state_exit(sycl::queue &q, bf16 *state, const bf16 *x,
                               const bf16 *su_logits, const bf16 *base_alpha_raw,
                               const bf16 *exit_gate, int rows, int hidden) {
  constexpr int kWg = 256;
  const int64_t total = static_cast<int64_t>(rows) * hidden;
  const size_t n_wgs = static_cast<size_t>((total + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
      if (idx >= total) return;
      const int c = static_cast<int>(idx % hidden);
      const float s = static_cast<float>(state[idx]);
      const float xv = static_cast<float>(x[idx]);
      const float beta = d_sigmoid(static_cast<float>(su_logits[idx])) *
                         d_softplus(static_cast<float>(base_alpha_raw[c]));
      const float ns = static_cast<float>(bf16(s + beta * (xv - s)));
      state[idx] = bf16(s + static_cast<float>(exit_gate[c]) * (ns - s));
    });
  });
}

sycl::event k_dory2_conv1d_silu_prefill(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                        const bf16 *conv_w, bf16 *conv_state_slot,
                                        float *conv_out_f32, bf16 *spec_conv_log,
                                        int rows, int conv_dim, int conv_w_k) {
  if (conv_w_k != 4) throw std::invalid_argument("k_dory2_conv1d_silu_prefill requires conv_w_k == 4");
  constexpr int kWg = 256;
  const size_t n_wgs = static_cast<size_t>((conv_dim + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int c = static_cast<int>(it.get_global_linear_id());
      if (c >= conv_dim) return;
      const bf16 *w = conv_w + static_cast<size_t>(c) * 4;
      const float w0 = static_cast<float>(w[0]);
      const float w1 = static_cast<float>(w[1]);
      const float w2 = static_cast<float>(w[2]);
      const float w3 = static_cast<float>(w[3]);

      bf16 *st = conv_state_slot + static_cast<size_t>(c) * 3;
      float h0 = static_cast<float>(st[0]);
      float h1 = static_cast<float>(st[1]);
      float h2 = static_cast<float>(st[2]);

      for (int t = 0; t < rows; ++t) {
        const float xcur = static_cast<float>(vkqzba_in[static_cast<size_t>(t) * row_stride + c]);
        const float acc = h0 * w0 + h1 * w1 + h2 * w2 + xcur * w3;
        conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = xcur;
        if (spec_conv_log != nullptr) {
          bf16 *lg = spec_conv_log + (static_cast<size_t>(t) * conv_dim + c) * 3;
          lg[0] = bf16(h0);
          lg[1] = bf16(h1);
          lg[2] = bf16(h2);
        }
      }
      st[0] = bf16(h0);
      st[1] = bf16(h1);
      st[2] = bf16(h2);
    });
  });
}

sycl::event k_dory2_conv1d_silu_single_dev(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                           const bf16 *conv_w, bf16 *conv_state_all,
                                           const int32_t *d_slot, float *conv_out_f32,
                                           bf16 *spec_conv_log, const int32_t *d_log_idx,
                                           int rows, int conv_dim, int conv_w_k) {
  if (conv_w_k != 4) throw std::invalid_argument("k_dory2_conv1d_silu_single_dev requires conv_w_k == 4");
  constexpr int kWg = 256;
  const size_t n_wgs = static_cast<size_t>((conv_dim + kWg - 1) / kWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int c = static_cast<int>(it.get_global_linear_id());
      if (c >= conv_dim) return;
      const int slot = d_slot[0];
      const bf16 *w = conv_w + static_cast<size_t>(c) * 4;
      const float w0 = static_cast<float>(w[0]);
      const float w1 = static_cast<float>(w[1]);
      const float w2 = static_cast<float>(w[2]);
      const float w3 = static_cast<float>(w[3]);

      bf16 *st = conv_state_all + (static_cast<size_t>(slot) * conv_dim + c) * 3;
      float h0 = static_cast<float>(st[0]);
      float h1 = static_cast<float>(st[1]);
      float h2 = static_cast<float>(st[2]);

      for (int t = 0; t < rows; ++t) {
        const float xcur = static_cast<float>(vkqzba_in[static_cast<size_t>(t) * row_stride + c]);
        const float acc = h0 * w0 + h1 * w1 + h2 * w2 + xcur * w3;
        conv_out_f32[static_cast<size_t>(t) * conv_dim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = xcur;
        if (spec_conv_log != nullptr) {
          const int base_idx = (d_log_idx != nullptr) ? d_log_idx[0] : 0;
          if (base_idx >= 0) {
            const int log_row = base_idx + t;
            bf16 *lg = spec_conv_log + (static_cast<size_t>(log_row) * conv_dim + c) * 3;
            lg[0] = bf16(h0);
            lg[1] = bf16(h1);
            lg[2] = bf16(h2);
          }
        }
      }
      st[0] = bf16(h0);
      st[1] = bf16(h1);
      st[2] = bf16(h2);
    });
  });
}

sycl::event k_dory2_conv1d_silu_batch(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                      const bf16 *conv_w, bf16 *conv_state_all,
                                      const int32_t *slot_ids, float *conv_out_f32,
                                      int n_slots, int conv_dim, int conv_w_k) {
  if (conv_w_k != 4) throw std::invalid_argument("k_dory2_conv1d_silu_batch requires conv_w_k == 4");
  constexpr int kWg = 256;
  const int wgs_per_slot = (conv_dim + kWg - 1) / kWg;
  const size_t n_wgs = static_cast<size_t>(n_slots) * static_cast<size_t>(wgs_per_slot);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int bi = wg / wgs_per_slot;
      const int c = (wg % wgs_per_slot) * kWg + static_cast<int>(it.get_local_id(0));
      if (bi >= n_slots || c >= conv_dim) return;
      const int slot = slot_ids[bi];
      const bf16 *w = conv_w + static_cast<size_t>(c) * 4;
      bf16 *st = conv_state_all + (static_cast<size_t>(slot) * conv_dim + c) * 3;
      const float h0 = static_cast<float>(st[0]);
      const float h1 = static_cast<float>(st[1]);
      const float h2 = static_cast<float>(st[2]);
      const float xcur = static_cast<float>(vkqzba_in[static_cast<size_t>(bi) * row_stride + c]);
      const float acc = h0 * static_cast<float>(w[0]) + h1 * static_cast<float>(w[1]) +
                        h2 * static_cast<float>(w[2]) + xcur * static_cast<float>(w[3]);
      conv_out_f32[static_cast<size_t>(bi) * conv_dim + c] = d_silu(acc);
      st[0] = bf16(h1);
      st[1] = bf16(h2);
      st[2] = bf16(xcur);
    });
  });
}

sycl::event k_dory2_gdp_recurrence_prefill(sycl::queue &q, const float *conv_out_f32,
                                           const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                           const float *A_log, const float *dt_bias,
                                           float *ssm_state_slot, bf16 *out_bf16,
                                           float *spec_ssm_log,
                                           int rows, int M, int H, int HV, int K, int V,
                                           const GpuPrefillScratch *pf_sc) {
  if (K != 64 || V != 32) throw std::invalid_argument("k_dory2_gdp_recurrence requires K==64, V==32");
  static const bool use_wy = env_enabled("XEN_DORY2_GDP_WY", true);
  if (use_wy && rows >= 16 && spec_ssm_log == nullptr && pf_sc != nullptr &&
      M == 3 && HV == pf_sc->wy_hv && (rows / 8) <= pf_sc->max_chunks) {
    const int n_chunks = rows / 8;
    const int done = n_chunks * 8;
    sycl::event ev = launch_gdp_wy_chunk8(q, conv_out_f32, vkqzba_in, row_stride, b_off, a_off,
                                          A_log, dt_bias, ssm_state_slot, out_bf16, n_chunks, H, HV, *pf_sc);
    const int rem = rows - done;
    if (rem == 0) return ev;
    const int vdim = HV * V;
    const int kdim = H * K;
    const int conv_dim = M * vdim + (M + 1) * kdim;
    DoryGdpArgs a{};
    a.conv_out = conv_out_f32 + static_cast<size_t>(done) * conv_dim;
    a.ba_in = vkqzba_in + static_cast<size_t>(done) * row_stride;
    a.A_log = A_log;
    a.dt_bias = dt_bias;
    a.ssm_base = ssm_state_slot;
    a.out_bf16 = out_bf16 + static_cast<size_t>(done) * vdim;
    a.spec_ssm_log = nullptr;
    a.row_stride = row_stride;
    a.b_off = b_off;
    a.a_off = a_off;
    a.rows = rem;
    a.M = M;
    a.H = H;
    a.HV = HV;
    a.vdim = vdim;
    a.kdim = kdim;
    a.conv_dim = conv_dim;
    a.rep = HV / H;
    a.q_scale = 1.0f / std::sqrt(64.0f);
    return launch_gdp_esimd<0>(q, a, 1);
  }
  DoryGdpArgs a{};
  a.conv_out = conv_out_f32;
  a.ba_in = vkqzba_in;
  a.A_log = A_log;
  a.dt_bias = dt_bias;
  a.ssm_base = ssm_state_slot;
  a.out_bf16 = out_bf16;
  a.spec_ssm_log = spec_ssm_log;
  a.row_stride = row_stride;
  a.b_off = b_off;
  a.a_off = a_off;
  a.rows = rows;
  a.M = M;
  a.H = H;
  a.HV = HV;
  a.vdim = HV * V;
  a.kdim = H * K;
  a.conv_dim = M * a.vdim + (M + 1) * a.kdim;
  a.rep = HV / H;
  a.q_scale = 1.0f / std::sqrt(64.0f);
  return launch_gdp_esimd<0>(q, a, 1);
}

sycl::event k_dory2_gdp_recurrence_single_dev(sycl::queue &q, const float *conv_out_f32,
                                              const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                              const float *A_log, const float *dt_bias,
                                              float *ssm_state_all, const int32_t *d_slot,
                                              bf16 *out_bf16, float *spec_ssm_log, const int32_t *d_log_idx,
                                              int rows, int M, int H, int HV, int K, int V) {
  if (K != 64 || V != 32) throw std::invalid_argument("k_dory2_gdp_recurrence_single_dev requires K==64, V==32");
  DoryGdpArgs a{};
  a.conv_out = conv_out_f32;
  a.ba_in = vkqzba_in;
  a.A_log = A_log;
  a.dt_bias = dt_bias;
  a.ssm_base = ssm_state_all;
  a.out_bf16 = out_bf16;
  a.spec_ssm_log = spec_ssm_log;
  a.d_slot_ids = d_slot;
  a.d_log_idx = d_log_idx;
  a.row_stride = row_stride;
  a.b_off = b_off;
  a.a_off = a_off;
  a.rows = rows;
  a.M = M;
  a.H = H;
  a.HV = HV;
  a.vdim = HV * V;
  a.kdim = H * K;
  a.conv_dim = M * a.vdim + (M + 1) * a.kdim;
  a.rep = HV / H;
  a.q_scale = 1.0f / std::sqrt(64.0f);
  return launch_gdp_esimd<1>(q, a, 1);
}

sycl::event k_dory2_gdp_recurrence_batch(sycl::queue &q, const float *conv_out_f32,
                                         const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                         const float *A_log, const float *dt_bias,
                                         float *ssm_state_all, const int32_t *slot_ids,
                                         bf16 *out_bf16,
                                         int n_slots, int M, int H, int HV, int K, int V) {
  if (K != 64 || V != 32) throw std::invalid_argument("k_dory2_gdp_recurrence_batch requires K==64, V==32");
  DoryGdpArgs a{};
  a.conv_out = conv_out_f32;
  a.ba_in = vkqzba_in;
  a.A_log = A_log;
  a.dt_bias = dt_bias;
  a.ssm_base = ssm_state_all;
  a.out_bf16 = out_bf16;
  a.d_slot_ids = slot_ids;
  a.row_stride = row_stride;
  a.b_off = b_off;
  a.a_off = a_off;
  a.rows = 1;
  a.M = M;
  a.H = H;
  a.HV = HV;
  a.vdim = HV * V;
  a.kdim = H * K;
  a.conv_dim = M * a.vdim + (M + 1) * a.kdim;
  a.rep = HV / H;
  a.q_scale = 1.0f / std::sqrt(64.0f);
  return launch_gdp_esimd<2>(q, a, n_slots);
}

sycl::event k_dory2_gated_group_rms_norm(sycl::queue &q, const bf16 *x,
                                         const bf16 *vkqzba_in, int z_stride, int z_off,
                                         const bf16 *norm_w, bf16 *out,
                                         int rows, int dim, int group_size, float eps) {
  const int groups = dim / group_size;
  constexpr int kWg = 128;
  const size_t n_wgs = static_cast<size_t>(rows) * static_cast<size_t>(groups);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int r = wg / groups;
      const int g = wg % groups;
      const int tid = static_cast<int>(it.get_local_id(0));
      const int base = g * group_size;
      const bf16 *xr = x + static_cast<size_t>(r) * dim + base;
      const bf16 *zr = vkqzba_in + static_cast<size_t>(r) * z_stride + z_off + base;
      const bf16 *wr = norm_w + base;
      bf16 *orow = out + static_cast<size_t>(r) * dim + base;

      float ss = 0.0f;
      for (int i = tid; i < group_size; i += kWg) {
        const float y = static_cast<float>(xr[i]) * d_silu(static_cast<float>(zr[i]));
        ss += y * y;
      }
      sm[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int s = kWg / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(group_size) + eps);
      for (int i = tid; i < group_size; i += kWg) {
        const float y = static_cast<float>(xr[i]) * d_silu(static_cast<float>(zr[i]));
        orow[i] = bf16(y * rstd * static_cast<float>(wr[i]));
      }
    });
  });
}

sycl::event k_dory2_kv_write_prefill(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                     const GpuKvLayer &kv, int slot, int pos0, int rows,
                                     int max_ctx, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_kv_write_prefill requires head_dim == 128");
  const int kv_dim = kv_heads * 128;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const size_t code_stride = (kv_bytes == 1) ? 64u : 128u;
  const size_t scale_stride = (kv_bytes == 1) ? 8u : 1u;
  const size_t n_wgs = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(256), h);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(256), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * 128, 128), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int r = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int pos = pos0 + r;
      if (pos < 0 || pos >= max_ctx) return;
      const bf16 *row = qkv_in + static_cast<size_t>(r) * qkv_stride;
      const bf16 *k_src = row + q_dim + static_cast<size_t>(kh) * 128;
      const bf16 *v_src = row + q_dim + kv_dim + static_cast<size_t>(kh) * 128;
      const size_t kv_idx = (static_cast<size_t>(slot) * max_ctx + pos) * kv_heads + kh;
      quant_write_kv_128(k_src, v_src,
                         kv.k_codes + kv_idx * code_stride, kv.k_scales + kv_idx * scale_stride,
                         kv.v_codes + kv_idx * code_stride, kv.v_scales + kv_idx * scale_stride,
                         sm_k.get_multi_ptr<sycl::access::decorated::no>().get(),
                         sm_v.get_multi_ptr<sycl::access::decorated::no>().get(),
                         tid, kv_bytes, it.get_group());
    });
  });
}

sycl::event k_dory2_kv_write_single_dev(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                        const GpuKvLayer &kv, const int32_t *d_slot, const int32_t *d_pos0,
                                        int rows, int max_ctx, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_kv_write_single_dev requires head_dim == 128");
  const int kv_dim = kv_heads * 128;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const size_t code_stride = (kv_bytes == 1) ? 64u : 128u;
  const size_t scale_stride = (kv_bytes == 1) ? 8u : 1u;
  const size_t n_wgs = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(256), h);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(256), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * 128, 128), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int r = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int slot = d_slot[0];
      const int pos = d_pos0[0] + r;
      if (pos < 0 || pos >= max_ctx) return;
      const bf16 *row = qkv_in + static_cast<size_t>(r) * qkv_stride;
      const bf16 *k_src = row + q_dim + static_cast<size_t>(kh) * 128;
      const bf16 *v_src = row + q_dim + kv_dim + static_cast<size_t>(kh) * 128;
      const size_t kv_idx = (static_cast<size_t>(slot) * max_ctx + pos) * kv_heads + kh;
      quant_write_kv_128(k_src, v_src,
                         kv.k_codes + kv_idx * code_stride, kv.k_scales + kv_idx * scale_stride,
                         kv.v_codes + kv_idx * code_stride, kv.v_scales + kv_idx * scale_stride,
                         sm_k.get_multi_ptr<sycl::access::decorated::no>().get(),
                         sm_v.get_multi_ptr<sycl::access::decorated::no>().get(),
                         tid, kv_bytes, it.get_group());
    });
  });
}

sycl::event k_dory2_kv_write_batch(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                   const GpuKvLayer &kv, const int32_t *slot_ids, const int32_t *slot_pos,
                                   int n_slots, int max_ctx, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_kv_write_batch requires head_dim == 128");
  const int kv_dim = kv_heads * 128;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const size_t code_stride = (kv_bytes == 1) ? 64u : 128u;
  const size_t scale_stride = (kv_bytes == 1) ? 8u : 1u;
  const size_t n_wgs = static_cast<size_t>(n_slots) * static_cast<size_t>(kv_heads);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(256), h);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(256), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * 128, 128), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int bi = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int slot = slot_ids[bi];
      const int pos = slot_pos[bi];
      if (pos < 0 || pos >= max_ctx) return;
      const bf16 *row = qkv_in + static_cast<size_t>(bi) * qkv_stride;
      const bf16 *k_src = row + q_dim + static_cast<size_t>(kh) * 128;
      const bf16 *v_src = row + q_dim + kv_dim + static_cast<size_t>(kh) * 128;
      const size_t kv_idx = (static_cast<size_t>(slot) * max_ctx + pos) * kv_heads + kh;
      quant_write_kv_128(k_src, v_src,
                         kv.k_codes + kv_idx * code_stride, kv.k_scales + kv_idx * scale_stride,
                         kv.v_codes + kv_idx * code_stride, kv.v_scales + kv_idx * scale_stride,
                         sm_k.get_multi_ptr<sycl::access::decorated::no>().get(),
                         sm_v.get_multi_ptr<sycl::access::decorated::no>().get(),
                         tid, kv_bytes, it.get_group());
    });
  });
}

sycl::event k_dory2_nope_gqa_prefill(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                     const GpuKvLayer &kv, const GpuAttnScratch & /*sc*/, bf16 *out_bf16,
                                     int slot, int pos0, int rows, int max_ctx,
                                     int q_heads, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_nope_gqa_prefill requires head_dim == 128");
  static const bool fast_fa = env_enabled("XEN_DORY2_FAST_FA", true);
  if (fast_fa && rows >= 8) {
    DoryFaArgs a{};
    a.qkv_in = qkv_in;
    a.k_codes = kv.k_codes;
    a.k_scales = kv.k_scales;
    a.v_codes = kv.v_codes;
    a.v_scales = kv.v_scales;
    a.out_bf16 = out_bf16;
    a.qkv_stride = qkv_stride;
    a.slot_val = slot;
    a.pos0_val = pos0;
    a.rows = rows;
    a.max_ctx = max_ctx;
    a.q_heads = q_heads;
    a.kv_heads = kv_heads;
    a.rep = q_heads / kv_heads;
    a.n_qb = (rows + 7) / 8;
    a.scale = 1.0f / std::sqrt(128.0f);
    if (kv_bytes == 1) return launch_nope_fa2<1, false>(q, a);
    return launch_nope_fa2<0, false>(q, a);
  }
  return launch_nope_gqa_scalar<false>(q, qkv_in, qkv_stride, kv, out_bf16, slot, pos0,
                                       nullptr, nullptr, rows, max_ctx, q_heads, kv_heads, kv_bytes);
}

bool fast_dec_attn_ok(const GpuAttnScratch &sc, int rows, int q_heads, int kv_heads);
sycl::event launch_fast_dec_attn(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                 const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                 const int32_t *slot_ids, const int32_t *slot_pos, bool one_seq,
                                 int n_slots, int max_seq_hint, int max_ctx, int q_heads, int kv_heads, int kv_bytes);

sycl::event k_dory2_nope_gqa_single_dev(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                        const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                        const int32_t *d_slot, const int32_t *d_pos0, int rows,
                                        int max_seq_hint, int max_ctx,
                                        int q_heads, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_nope_gqa_single_dev requires head_dim == 128");
  if (rows == 1) {
    return k_dory2_nope_gqa_batch(q, qkv_in, qkv_stride, kv, sc, out_bf16, d_slot, d_pos0,
                                  1, max_seq_hint, max_ctx, q_heads, kv_heads, head_dim, kv_bytes);
  }
  // A long context: the Split-K kernel puts 64 threads on every row and KV head, where the FA2 kernel below walks the whole
  // context in one thread pair per Q-head (48 threads in all for a verify's 8 rows). XEN_DORY2_VERIFY_SPLIT: 0 = FA2 always.
  static const bool verify_split = env_enabled("XEN_DORY2_VERIFY_SPLIT", true);
  if (verify_split && max_seq_hint >= 1024 && fast_dec_attn_ok(sc, rows, q_heads, kv_heads))
    return launch_fast_dec_attn(q, qkv_in, qkv_stride, kv, sc, out_bf16, d_slot, d_pos0, /*one_seq=*/true,
                                rows, max_seq_hint, max_ctx, q_heads, kv_heads, kv_bytes);
  static const bool fast_fa = env_enabled("XEN_DORY2_FAST_FA", true);
  if (fast_fa && rows >= 4 && max_seq_hint >= 64) {
    DoryFaArgs a{};
    a.qkv_in = qkv_in;
    a.k_codes = kv.k_codes;
    a.k_scales = kv.k_scales;
    a.v_codes = kv.v_codes;
    a.v_scales = kv.v_scales;
    a.out_bf16 = out_bf16;
    a.d_slot = d_slot;
    a.d_pos0 = d_pos0;
    a.qkv_stride = qkv_stride;
    a.rows = rows;
    a.max_ctx = max_ctx;
    a.q_heads = q_heads;
    a.kv_heads = kv_heads;
    a.rep = q_heads / kv_heads;
    a.n_qb = (rows + 7) / 8;
    a.scale = 1.0f / std::sqrt(128.0f);
    if (kv_bytes == 1) return launch_nope_fa2<1, true>(q, a);
    return launch_nope_fa2<0, true>(q, a);
  }
  return launch_nope_gqa_scalar<true>(q, qkv_in, qkv_stride, kv, out_bf16, 0, 0,
                                      d_slot, d_pos0, rows, max_ctx, q_heads, kv_heads, kv_bytes);
}

// ---- GQA-Reuse ESIMD Split-K Decode Attention (D=128, rep=3 or 4: one KV read serves all Q-heads of the group) ----

template <int KV_BYTES>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 64> load_kv_64_f32(const uint8_t *codes, const sycl::half *scales,
                                                                 size_t kv_idx, int d_half) {
  if constexpr (KV_BYTES == 1) {
    esimd::simd<uint8_t, 32> b = esimd::block_load<uint8_t, 32>(codes + kv_idx * 64 + d_half * 32);
    const esimd::simd<float, 4> sc = esimd::block_load<sycl::half, 4>(scales + kv_idx * 8 + d_half * 4);
    const float s0 = sc[0], m0 = sc[1], s1 = sc[2], m1 = sc[3];
    esimd::simd<uint8_t, 32> q0, q1;
    q0.select<16, 2>(0) = b.select<16, 1>(0) & uint8_t(0x0Fu);
    q0.select<16, 2>(1) = b.select<16, 1>(0) >> 4;
    q1.select<16, 2>(0) = b.select<16, 1>(16) & uint8_t(0x0Fu);
    q1.select<16, 2>(1) = b.select<16, 1>(16) >> 4;
    esimd::simd<float, 64> out;
    out.select<32, 1>(0) = esimd::simd<float, 32>(q0) * s0 + m0;
    out.select<32, 1>(32) = esimd::simd<float, 32>(q1) * s1 + m1;
    return out;
  } else {
    const float sc = static_cast<float>(scales[kv_idx]);
    const esimd::simd<int8_t, 64> c =
        esimd::block_load<int8_t, 64>(reinterpret_cast<const int8_t *>(codes) + kv_idx * 128 + d_half * 64);
    return esimd::simd<float, 64>(c) * sc;
  }
}

struct DoryDecAttnArgs {
  const bf16 *qkv_in;
  const uint8_t *k_codes;
  const sycl::half *k_scales;
  const uint8_t *v_codes;
  const sycl::half *v_scales;
  const int32_t *slot_ids;
  const int32_t *slot_pos;
  bf16 *out_bf16;
  float *part_o;
  float *part_m;
  float *part_l;
  int qkv_stride;
  int n_slots;
  int max_ctx;
  int q_heads;
  int kv_heads;
  int n_splits;
  int max_splits;
  float scale;
  bool one_seq;  // the n_slots rows are consecutive positions of ONE sequence: slot_ids[0], slot_pos[0] + row (verify)
};

template <int KV_BYTES, bool SPLIT, int REP>
class DoryNopeGqaDecEsimdK;

// REP = the Q-heads that share one KV head, computed by one thread: 3 (Dory 2.0's 24Q/8KV) or 4.
template <int KV_BYTES, bool SPLIT, int REP>
sycl::event launch_nope_gqa_dec_esimd(sycl::queue &q, const DoryDecAttnArgs &a) {
  static_assert(REP == 3 || REP == 4);
  const size_t total_tasks = static_cast<size_t>(a.n_slots) * static_cast<size_t>(a.kv_heads) * static_cast<size_t>(a.n_splits);
  constexpr size_t kWg = 8;
  const size_t gsz = ((total_tasks + kWg - 1) / kWg) * kWg;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DoryNopeGqaDecEsimdK<KV_BYTES, SPLIT, REP>>(
        sycl::nd_range<1>(gsz, kWg),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const size_t task = it.get_global_linear_id();
          if (task >= total_tasks) return;
          const int sp = SPLIT ? static_cast<int>(task % a.n_splits) : 0;
          const size_t hkv = SPLIT ? (task / a.n_splits) : task;
          const int bi = static_cast<int>(hkv / a.kv_heads);
          const int kh = static_cast<int>(hkv % a.kv_heads);
          const int qh0 = kh * REP;
          const int slot = a.slot_ids[a.one_seq ? 0 : bi];
          const int pos = a.one_seq ? (a.slot_pos[0] + bi) : a.slot_pos[bi];
          const int seq_len = ((pos + 1) < a.max_ctx) ? (pos + 1) : a.max_ctx;

          int t0 = 0, t1 = seq_len;
          if constexpr (SPLIT) {
            const int chunk = (seq_len + a.n_splits - 1) / a.n_splits;
            t0 = sp * chunk;
            t1 = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;
          }

          // Load all REP Q-heads sharing KV head kh ONCE (8 GRFs each)! With REP == 3 a 4th would read past the Q part of the row.
          const bf16 *qb = a.qkv_in + static_cast<size_t>(bi) * a.qkv_stride + static_cast<size_t>(qh0) * 128;
          const esimd::simd<float, 64> q0_0 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 0 * 128 + 0)) * a.scale;
          const esimd::simd<float, 64> q0_1 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 0 * 128 + 64)) * a.scale;
          const esimd::simd<float, 64> q1_0 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 1 * 128 + 0)) * a.scale;
          const esimd::simd<float, 64> q1_1 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 1 * 128 + 64)) * a.scale;
          const esimd::simd<float, 64> q2_0 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 2 * 128 + 0)) * a.scale;
          const esimd::simd<float, 64> q2_1 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 2 * 128 + 64)) * a.scale;
          esimd::simd<float, 64> q3_0(0.0f), q3_1(0.0f);
          if constexpr (REP == 4) {
            q3_0 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 3 * 128 + 0)) * a.scale;
            q3_1 = esimd::simd<float, 64>(esimd::block_load<bf16, 64>(qb + 3 * 128 + 64)) * a.scale;
          }

          esimd::simd<float, 64> o0_0(0.0f), o0_1(0.0f), o1_0(0.0f), o1_1(0.0f);
          esimd::simd<float, 64> o2_0(0.0f), o2_1(0.0f), o3_0(0.0f), o3_1(0.0f);
          float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
          float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

          const size_t slot_base = static_cast<size_t>(slot) * a.max_ctx;
          for (int tok = t0; tok < t1; ++tok) {
            const size_t kv_idx = (slot_base + tok) * a.kv_heads + kh;
            const esimd::simd<float, 64> k0 = load_kv_64_f32<KV_BYTES>(a.k_codes, a.k_scales, kv_idx, 0);
            const esimd::simd<float, 64> k1 = load_kv_64_f32<KV_BYTES>(a.k_codes, a.k_scales, kv_idx, 1);

            const float s0 = esimd::reduce<float>(q0_0 * k0 + q0_1 * k1, std::plus<>());
            const float s1 = esimd::reduce<float>(q1_0 * k0 + q1_1 * k1, std::plus<>());
            const float s2 = esimd::reduce<float>(q2_0 * k0 + q2_1 * k1, std::plus<>());

            const esimd::simd<float, 64> v0 = load_kv_64_f32<KV_BYTES>(a.v_codes, a.v_scales, kv_idx, 0);
            const esimd::simd<float, 64> v1 = load_kv_64_f32<KV_BYTES>(a.v_codes, a.v_scales, kv_idx, 1);

            auto upd = [&](float sc, float &mc, float &lc, esimd::simd<float, 64> &oa, esimd::simd<float, 64> &ob) SYCL_ESIMD_FUNCTION {
              const float mn = (mc > sc) ? mc : sc;
              const float al = (mc > -1e29f) ? esimd_exp1(mc - mn) : 0.0f;
              const float p = esimd_exp1(sc - mn);
              lc = lc * al + p;
              mc = mn;
              oa = oa * al + v0 * p;
              ob = ob * al + v1 * p;
            };
            upd(s0, m0, l0, o0_0, o0_1);
            upd(s1, m1, l1, o1_0, o1_1);
            upd(s2, m2, l2, o2_0, o2_1);
            if constexpr (REP == 4) upd(esimd::reduce<float>(q3_0 * k0 + q3_1 * k1, std::plus<>()), m3, l3, o3_0, o3_1);
          }

          if constexpr (!SPLIT) {
            const int q_dim = a.q_heads * 128;
            auto store_h = [&](int h_off, float lc, esimd::simd<float, 64> &oa, esimd::simd<float, 64> &ob) SYCL_ESIMD_FUNCTION {
              const float inv = (lc > 0.0f) ? (1.0f / lc) : 0.0f;
              bf16 *op = a.out_bf16 + static_cast<size_t>(bi) * q_dim + static_cast<size_t>(qh0 + h_off) * 128;
              esimd::block_store<bf16, 64>(op + 0, esimd::simd<bf16, 64>(oa * inv));
              esimd::block_store<bf16, 64>(op + 64, esimd::simd<bf16, 64>(ob * inv));
            };
            store_h(0, l0, o0_0, o0_1);
            store_h(1, l1, o1_0, o1_1);
            store_h(2, l2, o2_0, o2_1);
            if constexpr (REP == 4) store_h(3, l3, o3_0, o3_1);
          } else {
            auto store_p = [&](int h_off, float mc, float lc, esimd::simd<float, 64> &oa, esimd::simd<float, 64> &ob) SYCL_ESIMD_FUNCTION {
              const size_t pidx = (static_cast<size_t>(bi) * a.q_heads + (qh0 + h_off)) * a.max_splits + sp;
              a.part_m[pidx] = mc;
              a.part_l[pidx] = lc;
              esimd::block_store<float, 64>(a.part_o + pidx * 128 + 0, oa);
              esimd::block_store<float, 64>(a.part_o + pidx * 128 + 64, ob);
            };
            store_p(0, m0, l0, o0_0, o0_1);
            store_p(1, m1, l1, o1_0, o1_1);
            store_p(2, m2, l2, o2_0, o2_1);
            if constexpr (REP == 4) store_p(3, m3, l3, o3_0, o3_1);
          }
        });
  });
}

bool fast_dec_attn_ok(const GpuAttnScratch &sc, int rows, int q_heads, int kv_heads) {
  static const bool on = env_enabled("XEN_DORY2_FAST_DEC_ATTN", true);
  const int rep = q_heads / kv_heads;
  return on && (rep == 3 || rep == 4) && q_heads == rep * kv_heads && sc.max_splits >= 64 && rows <= sc.max_rows;
}

// n_slots rows, one per slot, or (one_seq) consecutive positions of one sequence.
sycl::event launch_fast_dec_attn(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                 const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                 const int32_t *slot_ids, const int32_t *slot_pos, bool one_seq,
                                 int n_slots, int max_seq_hint, int max_ctx, int q_heads, int kv_heads, int kv_bytes) {
  const int rep = q_heads / kv_heads;
  const int q_dim = q_heads * 128;
  int n_splits = 1;
  if (max_seq_hint >= 4096) n_splits = 64;
  else if (max_seq_hint >= 1024) n_splits = 32;
  else if (max_seq_hint >= 256) n_splits = 16;
  else if (max_seq_hint >= 64) n_splits = 8;

  DoryDecAttnArgs da{};
  da.qkv_in = qkv_in;
  da.k_codes = kv.k_codes;
  da.k_scales = kv.k_scales;
  da.v_codes = kv.v_codes;
  da.v_scales = kv.v_scales;
  da.slot_ids = slot_ids;
  da.slot_pos = slot_pos;
  da.out_bf16 = out_bf16;
  da.part_o = sc.part_o;
  da.part_m = sc.part_m;
  da.part_l = sc.part_l;
  da.qkv_stride = qkv_stride;
  da.n_slots = n_slots;
  da.max_ctx = max_ctx;
  da.q_heads = q_heads;
  da.kv_heads = kv_heads;
  da.n_splits = n_splits;
  da.max_splits = sc.max_splits;
  da.scale = 1.0f / sycl::sqrt(128.0f);
  da.one_seq = one_seq;

  auto launch = [&]<bool SPLIT>() -> sycl::event {
    if (kv_bytes == 1) return rep == 3 ? launch_nope_gqa_dec_esimd<1, SPLIT, 3>(q, da) : launch_nope_gqa_dec_esimd<1, SPLIT, 4>(q, da);
    return rep == 3 ? launch_nope_gqa_dec_esimd<0, SPLIT, 3>(q, da) : launch_nope_gqa_dec_esimd<0, SPLIT, 4>(q, da);
  };
  if (n_splits == 1) return launch.template operator()<false>();
  sycl::event ev_sp = launch.template operator()<true>();
  const size_t total_hq = static_cast<size_t>(n_slots) * q_heads;
  const int max_sp = sc.max_splits;
  float *part_o = sc.part_o;
  float *part_m = sc.part_m;
  float *part_l = sc.part_l;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_sp);
    h.parallel_for(sycl::nd_range<1>(total_hq * 128, 128), [=](sycl::nd_item<1> it) {
      const size_t hq = it.get_group(0);
      const int d = static_cast<int>(it.get_local_id(0));
      const int bi = static_cast<int>(hq / q_heads);
      const int qh = static_cast<int>(hq % q_heads);
      const size_t base = (static_cast<size_t>(bi) * q_heads + qh) * max_sp;
      float m_max = -1e30f;
      for (int sp = 0; sp < n_splits; ++sp) m_max = sycl::fmax(m_max, part_m[base + sp]);
      float l_tot = 0.0f, o_tot = 0.0f;
      for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = part_l[base + sp];
        if (ls > 0.0f) {
          const float w = sycl::exp(part_m[base + sp] - m_max);
          l_tot += ls * w;
          o_tot += part_o[(base + sp) * 128 + d] * w;
        }
      }
      const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      out_bf16[static_cast<size_t>(bi) * q_dim + static_cast<size_t>(qh) * 128 + d] = bf16(o_tot * inv);
    });
  });
}

sycl::event k_dory2_nope_gqa_batch(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                   const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                   const int32_t *slot_ids, const int32_t *slot_pos,
                                   int n_slots, int max_seq_hint, int max_ctx,
                                   int q_heads, int kv_heads, int head_dim, int kv_bytes) {
  if (head_dim != 128) throw std::invalid_argument("k_dory2_nope_gqa_batch requires head_dim == 128");
  const int rep = q_heads / kv_heads;
  const int q_dim = q_heads * 128;
  const float scale = 1.0f / sycl::sqrt(128.0f);

  if (fast_dec_attn_ok(sc, n_slots, q_heads, kv_heads))
    return launch_fast_dec_attn(q, qkv_in, qkv_stride, kv, sc, out_bf16, slot_ids, slot_pos, /*one_seq=*/false,
                                n_slots, max_seq_hint, max_ctx, q_heads, kv_heads, kv_bytes);

  int n_splits = 1;
  if (max_seq_hint >= 1024 && sc.max_splits >= 4) {
    n_splits = std::min(sc.max_splits, std::max(1, (max_seq_hint + 511) / 512));
    int p2 = 1;
    while (p2 * 2 <= n_splits) p2 *= 2;
    n_splits = p2;
  }

  if (n_splits == 1) {
    constexpr int kSgs = 4;
    constexpr int kWg = kSgs * 16;
    const size_t total_hq = static_cast<size_t>(n_slots) * static_cast<size_t>(q_heads);
    const size_t n_wgs = (total_hq + kSgs - 1) / kSgs;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(n_wgs * kWg, kWg),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const size_t idx = static_cast<size_t>(it.get_group(0)) * kSgs + sg_id;
            if (idx >= total_hq) return;
            const int bi = static_cast<int>(idx / q_heads);
            const int qh = static_cast<int>(idx % q_heads);
            const int kh = qh / rep;
            const int slot = slot_ids[bi];
            const int seq_len = sycl::min(slot_pos[bi] + 1, max_ctx);

            const bf16 *qp = qkv_in + static_cast<size_t>(bi) * qkv_stride + static_cast<size_t>(qh) * 128;
            float qv[8], ov[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              qv[k] = static_cast<float>(qp[k * 16 + lane]) * scale;
              ov[k] = 0.0f;
            }
            float m_cur = -1e30f, l_cur = 0.0f;
            const size_t slot_base = static_cast<size_t>(slot) * max_ctx;

            for (int tok = 0; tok < seq_len; ++tok) {
              const size_t kv_idx = (slot_base + tok) * kv_heads + kh;
              float dot = 0.0f;
              float vv[8];
              if (kv_bytes == 1) {
                const uint8_t *kc = kv.k_codes + kv_idx * 64;
                const sycl::half *ks = kv.k_scales + kv_idx * 8;
                const uint8_t *vc = kv.v_codes + kv_idx * 64;
                const sycl::half *vs = kv.v_scales + kv_idx * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                  const int d = k * 16 + lane;
                  const int g = d >> 5;
                  const uint8_t kb = kc[d >> 1];
                  const int kq = (d & 1) ? static_cast<int>(kb >> 4) : static_cast<int>(kb & 0x0Fu);
                  dot += qv[k] * (static_cast<float>(kq) * static_cast<float>(ks[g * 2]) + static_cast<float>(ks[g * 2 + 1]));
                  const uint8_t vb = vc[d >> 1];
                  const int vq = (d & 1) ? static_cast<int>(vb >> 4) : static_cast<int>(vb & 0x0Fu);
                  vv[k] = static_cast<float>(vq) * static_cast<float>(vs[g * 2]) + static_cast<float>(vs[g * 2 + 1]);
                }
              } else {
                const int8_t *kc = reinterpret_cast<const int8_t *>(kv.k_codes) + kv_idx * 128;
                const float ks = static_cast<float>(kv.k_scales[kv_idx]);
                const int8_t *vc = reinterpret_cast<const int8_t *>(kv.v_codes) + kv_idx * 128;
                const float vs = static_cast<float>(kv.v_scales[kv_idx]);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                  const int d = k * 16 + lane;
                  dot += qv[k] * (static_cast<float>(kc[d]) * ks);
                  vv[k] = static_cast<float>(vc[d]) * vs;
                }
              }
              const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              const float m_new = sycl::fmax(m_cur, sc_val);
              const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
              const float p = sycl::exp(sc_val - m_new);
              l_cur = l_cur * alpha + p;
              m_cur = m_new;
#pragma unroll
              for (int k = 0; k < 8; ++k) ov[k] = ov[k] * alpha + p * vv[k];
            }
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            bf16 *op = out_bf16 + static_cast<size_t>(bi) * q_dim + static_cast<size_t>(qh) * 128;
#pragma unroll
            for (int k = 0; k < 8; ++k) op[k * 16 + lane] = bf16(ov[k] * inv_l);
          });
    });
  }

  const size_t total_tasks = static_cast<size_t>(n_slots) * q_heads * n_splits;
  const int max_sp = sc.max_splits;
  float *part_o = sc.part_o;
  float *part_m = sc.part_m;
  float *part_l = sc.part_l;
  sycl::event ev_sp = q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(total_tasks * 16, 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const size_t task = it.get_group(0);
          const int sp = static_cast<int>(task % n_splits);
          const size_t hq = task / n_splits;
          const int bi = static_cast<int>(hq / q_heads);
          const int qh = static_cast<int>(hq % q_heads);
          const int kh = qh / rep;
          const int slot = slot_ids[bi];
          const int seq_len = sycl::min(slot_pos[bi] + 1, max_ctx);
          const int chunk = (seq_len + n_splits - 1) / n_splits;
          const int t0 = sp * chunk;
          const int t1 = sycl::min(seq_len, t0 + chunk);

          const bf16 *qp = qkv_in + static_cast<size_t>(bi) * qkv_stride + static_cast<size_t>(qh) * 128;
          float qv[8], ov[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            qv[k] = static_cast<float>(qp[k * 16 + lane]) * scale;
            ov[k] = 0.0f;
          }
          float m_cur = -1e30f, l_cur = 0.0f;
          const size_t slot_base = static_cast<size_t>(slot) * max_ctx;
          for (int tok = t0; tok < t1; ++tok) {
            const size_t kv_idx = (slot_base + tok) * kv_heads + kh;
            float dot = 0.0f;
            float vv[8];
            if (kv_bytes == 1) {
              const uint8_t *kc = kv.k_codes + kv_idx * 64;
              const sycl::half *ks = kv.k_scales + kv_idx * 8;
              const uint8_t *vc = kv.v_codes + kv_idx * 64;
              const sycl::half *vs = kv.v_scales + kv_idx * 8;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int d = k * 16 + lane;
                const int g = d >> 5;
                const uint8_t kb = kc[d >> 1];
                const int kq = (d & 1) ? static_cast<int>(kb >> 4) : static_cast<int>(kb & 0x0Fu);
                dot += qv[k] * (static_cast<float>(kq) * static_cast<float>(ks[g * 2]) + static_cast<float>(ks[g * 2 + 1]));
                const uint8_t vb = vc[d >> 1];
                const int vq = (d & 1) ? static_cast<int>(vb >> 4) : static_cast<int>(vb & 0x0Fu);
                vv[k] = static_cast<float>(vq) * static_cast<float>(vs[g * 2]) + static_cast<float>(vs[g * 2 + 1]);
              }
            } else {
              const int8_t *kc = reinterpret_cast<const int8_t *>(kv.k_codes) + kv_idx * 128;
              const float ks = static_cast<float>(kv.k_scales[kv_idx]);
              const int8_t *vc = reinterpret_cast<const int8_t *>(kv.v_codes) + kv_idx * 128;
              const float vs = static_cast<float>(kv.v_scales[kv_idx]);
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int d = k * 16 + lane;
                dot += qv[k] * (static_cast<float>(kc[d]) * ks);
                vv[k] = static_cast<float>(vc[d]) * vs;
              }
            }
            const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float m_new = sycl::fmax(m_cur, sc_val);
            const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
            const float p = sycl::exp(sc_val - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = ov[k] * alpha + p * vv[k];
          }
          const size_t p_idx = (static_cast<size_t>(bi) * q_heads + qh) * max_sp + sp;
          if (lane == 0) {
            part_m[p_idx] = m_cur;
            part_l[p_idx] = l_cur;
          }
          float *po = part_o + p_idx * 128;
#pragma unroll
          for (int k = 0; k < 8; ++k) po[k * 16 + lane] = ov[k];
        });
  });

  const size_t total_hq = static_cast<size_t>(n_slots) * q_heads;
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_sp);
    h.parallel_for(sycl::nd_range<1>(total_hq * 128, 128), [=](sycl::nd_item<1> it) {
      const size_t hq = it.get_group(0);
      const int d = static_cast<int>(it.get_local_id(0));
      const int bi = static_cast<int>(hq / q_heads);
      const int qh = static_cast<int>(hq % q_heads);
      const size_t base = (static_cast<size_t>(bi) * q_heads + qh) * max_sp;
      float m_max = -1e30f;
      for (int sp = 0; sp < n_splits; ++sp) m_max = sycl::fmax(m_max, part_m[base + sp]);
      float l_tot = 0.0f, o_tot = 0.0f;
      for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = part_l[base + sp];
        if (ls > 0.0f) {
          const float w = sycl::exp(part_m[base + sp] - m_max);
          l_tot += ls * w;
          o_tot += part_o[(base + sp) * 128 + d] * w;
        }
      }
      const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      out_bf16[static_cast<size_t>(bi) * q_dim + static_cast<size_t>(qh) * 128 + d] = bf16(o_tot * inv);
    });
  });
}

sycl::event k_dory2_copy_gdp_states_batched(sycl::queue &q,
                                            bf16 *const *d_dst_conv_ptrs, const bf16 *const *d_src_conv_ptrs,
                                            float *const *d_dst_ssm_ptrs, const float *const *d_src_ssm_ptrs,
                                            int n_states, size_t conv_slot_elems, size_t ssm_slot_elems,
                                            int dst_idx, int src_idx) {
  constexpr int kWg = 256;
  constexpr int kWgsPerState = 16;
  const size_t n_wgs = static_cast<size_t>(n_states) * kWgsPerState;
  const bool use_vec4 = ((ssm_slot_elems & 3u) == 0u);
  const size_t ssm_vec4 = ssm_slot_elems / 4;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int st = wg / kWgsPerState;
      const int sub_wg = wg % kWgsPerState;
      const int tid = static_cast<int>(it.get_local_id(0));
      const int local_tid = sub_wg * kWg + tid;
      constexpr int kThreadsPerState = kWgsPerState * kWg;

      if (d_dst_conv_ptrs != nullptr && d_src_conv_ptrs != nullptr) {
        bf16 *dc = d_dst_conv_ptrs[st] + static_cast<size_t>(dst_idx) * conv_slot_elems;
        const bf16 *sc = d_src_conv_ptrs[st] + static_cast<size_t>(src_idx) * conv_slot_elems;
        for (size_t i = static_cast<size_t>(local_tid); i < conv_slot_elems; i += kThreadsPerState) {
          dc[i] = sc[i];
        }
      }
      if (d_dst_ssm_ptrs != nullptr && d_src_ssm_ptrs != nullptr) {
        float *ds_raw = d_dst_ssm_ptrs[st] + static_cast<size_t>(dst_idx) * ssm_slot_elems;
        const float *ss_raw = d_src_ssm_ptrs[st] + static_cast<size_t>(src_idx) * ssm_slot_elems;
        if (use_vec4 && ((reinterpret_cast<uintptr_t>(ds_raw) | reinterpret_cast<uintptr_t>(ss_raw)) & 15u) == 0u) {
          sycl::float4 *ds = reinterpret_cast<sycl::float4 *>(ds_raw);
          const sycl::float4 *ss = reinterpret_cast<const sycl::float4 *>(ss_raw);
          for (size_t i = static_cast<size_t>(local_tid); i < ssm_vec4; i += kThreadsPerState) {
            ds[i] = ss[i];
          }
        } else {
          for (size_t i = static_cast<size_t>(local_tid); i < ssm_slot_elems; i += kThreadsPerState) {
            ds_raw[i] = ss_raw[i];
          }
        }
      }
    });
  });
}

sycl::event k_dory2_gumbel_argmax(sycl::queue &q, const float *logits, int vocab,
                                  uint64_t key, uint64_t pos, float inv_t,
                                  float *part_val, int32_t *part_idx, int32_t *out_tok_dev) {
  constexpr int kPartWGs = 64;
  constexpr int kWg = 256;
  const int chunk = (vocab + kPartWGs - 1) / kPartWGs;

  sycl::event ev1 = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(kWg), h);
    sycl::local_accessor<int32_t, 1> sm_i(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(kPartWGs * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int lo = wg * chunk;
      const int hi = sycl::min(vocab, lo + chunk);
      float best_v = -std::numeric_limits<float>::infinity();
      int32_t best_i = std::numeric_limits<int32_t>::max();
      for (int c = lo + tid; c < hi; c += kWg) {
        float v = logits[c];
        if (inv_t > 0.0f) {
          const uint64_t hv = util::mix64(key ^ util::mix64(pos * 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(static_cast<uint32_t>(c))));
          const float u = sycl::fmin((static_cast<float>(static_cast<uint32_t>(hv >> 40)) + 0.5f) * (1.0f / 16777216.0f), 0x1.fffffep-1f);
          v = v * inv_t - sycl::log(-sycl::log(u));
        }
        if (v > best_v || (v == best_v && c < best_i)) {
          best_v = v;
          best_i = c;
        }
      }
      sm_v[tid] = best_v;
      sm_i[tid] = best_i;
      sycl::group_barrier(it.get_group());
      for (int s = kWg / 2; s > 0; s >>= 1) {
        if (tid < s) {
          const float ov = sm_v[tid + s];
          const int32_t oi = sm_i[tid + s];
          if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
            sm_v[tid] = ov;
            sm_i[tid] = oi;
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) {
        part_val[wg] = sm_v[0];
        part_idx[wg] = sm_i[0];
      }
    });
  });

  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev1);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(kPartWGs), h);
    sycl::local_accessor<int32_t, 1> sm_i(sycl::range<1>(kPartWGs), h);
    h.parallel_for(sycl::nd_range<1>(kPartWGs, kPartWGs), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      sm_v[tid] = part_val[tid];
      sm_i[tid] = part_idx[tid];
      sycl::group_barrier(it.get_group());
      for (int s = kPartWGs / 2; s > 0; s >>= 1) {
        if (tid < s) {
          const float ov = sm_v[tid + s];
          const int32_t oi = sm_i[tid + s];
          if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
            sm_v[tid] = ov;
            sm_i[tid] = oi;
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) out_tok_dev[0] = (sm_i[0] < vocab) ? sm_i[0] : 0;
    });
  });
}

}  // namespace xenithium::arch::dory2
