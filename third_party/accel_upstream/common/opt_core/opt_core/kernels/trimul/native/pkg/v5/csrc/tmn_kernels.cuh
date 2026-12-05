















#pragma once


#ifndef TMN_K1_START_OFFSET
#define TMN_K1_START_OFFSET 2   
#endif                          
#ifndef TMN_K1_BULK_STORE
#define TMN_K1_BULK_STORE 1     
#endif                          
#ifndef TMN_K3_BULK_STORE
#define TMN_K3_BULK_STORE 1     
#endif                          
                                
#ifndef TMN_K3_REGS_24_240
#define TMN_K3_REGS_24_240 1    
#endif
#include "tmn_ptx.cuh"
#include "common/tmn_math.cuh"   

namespace tmn {

constexpr int NTHREADS = 384;          
constexpr int BM = 128;                
constexpr int SMEM_LIMIT = 232448;     




struct K1Params {
  CUtensorMap tm_z;      
  CUtensorMap tm_w;      
  CUtensorMap tm_ab;     
  const float* mask;     
  const float* gamma;    
  const float* beta;     
  __nv_bfloat16* ab;     
  float* stats;          
  __nv_bfloat16* xz;     
                         
  int N, Np, tiles_j, num_tiles, vec, ms_i, ms_j;
  float eps;
  int xs_i, xs_j, pad0, pad1;   
};

struct K3Params {
  CUtensorMap tm_z;      
  CUtensorMap tm_x;      
  CUtensorMap tm_wg;     
  CUtensorMap tm_wo;     
  CUtensorMap tm_out;    
  const float* gamma_in; const float* beta_in; const float* gamma_out; const float* beta_out;   
  const void* zres;      
  void* out;             
  unsigned long long* prof;   
  int N, Np, tiles_j, num_tiles, residual, pad0;
  float eps; int pad1;
};







template <int CZ_, int CH_, bool ZF32_, int BI_, int BJ_, int NSLOT_, int SKCH_, int SCHED_ = -1>
struct K1Cfg {
  static constexpr int CZ = CZ_, CH = CH_, BI = BI_, BJ = BJ_, NSLOT = NSLOT_, SKCH = SKCH_;
  static constexpr bool ZF32 = ZF32_;
  static constexpr int ESZ = ZF32 ? 4 : 2;
  
  
  
  static constexpr int BMT = BI * BJ;                   
  static constexpr int NCWG = BMT / 64;                 
  static constexpr int NTHR = 128 * (NCWG + 1);         
  static constexpr int MINB = NCWG == 1 ? 2 : 1;        
  static constexpr int PROD_REGS = 40;
  static constexpr int LAUNCH_REGS = (65536 / (NTHR * MINB)) / 8 * 8;
  static constexpr int CONS_REGS_ = ((LAUNCH_REGS * NTHR - 128 * PROD_REGS) / (128 * NCWG)) / 8 * 8;
  static constexpr int CONS_REGS = CONS_REGS_ > 232 ? 232 : CONS_REGS_;
  static constexpr int CHUNK_CH = 128 / ESZ;           
  static constexpr int CHUNK_BYTES = BMT * 128;
  static constexpr int NKCA = CZ / CHUNK_CH;            
  static constexpr int KS = CZ / 16;                    
  static constexpr int NKC = CZ / 64;                   
  static constexpr int SLOT_BYTES = SKCH * 8192;        
  static constexpr int SPB = NKC / SKCH;                
  static constexpr int NBLK = CH / 16;                  
  static constexpr bool W_RESIDENT = NSLOT >= NBLK * SPB;   
  static constexpr int SCHED = SCHED_ >= 0 ? SCHED_ : ((W_RESIDENT || NSLOT >= 3 * SPB) ? 0 : 1);
  static_assert(SCHED == 0 || SCHED == 1, "K1 schedules: 0 (two blocks in flight) | 1 (one block, per-slot waits)");
  static constexpr int SMEM_A = NKCA * CHUNK_BYTES;
  static constexpr int SMEM_W = NSLOT * SLOT_BYTES;
  static constexpr int SMEM_STAGE = NCWG * 8192;        
  static constexpr int SMEM_GB = 2 * CZ * 4;            
  static constexpr int NBAR = 2 + 2 * NSLOT;
  static constexpr int SMEM_BAR = ((NBAR * 8 + 127) / 128) * 128;
  static constexpr int SMEM = SMEM_A + SMEM_W + SMEM_STAGE + SMEM_GB + SMEM_BAR;
  static_assert(BMT % 64 == 0 && NCWG >= 1 && NCWG <= 4, "tile = 64, 128, 192 or 256 tokens (1..4 consumer warpgroups)");
  static_assert(BI <= 256 && BJ <= 256, "TMA box extents");
  static_assert(CONS_REGS >= 96, "consumer register share");
  static_assert(BJ >= 8 && BJ % 8 == 0, "an 8-token store granule must stay inside one pair row");
  static_assert(CZ % 64 == 0 && CH % 32 == 0, "C_Z multiple of 64, C_H multiple of 32");
  static_assert(NKC % SKCH == 0, "SKCH must divide C_Z / 64");
  static_assert(NBLK % 2 == 0, "two weight blocks in flight");
  static_assert(W_RESIDENT || NSLOT >= 2 * SPB, "ring must hold two weight blocks");
  static_assert(SMEM * MINB <= SMEM_LIMIT, "shared memory over the sm_90 limit (MINB CTAs per SM)");
};






template <int CZ_, int CH_, int MODE_, int BI_, int BJ_, int NSLOT_, int NACC_ = 1>
struct K3Cfg {
  static constexpr int CZ = CZ_, CH = CH_, BI = BI_, BJ = BJ_, NSLOT = NSLOT_, NACC = NACC_, MODE = MODE_;
  static constexpr bool ZF32 = MODE_ == 1 || MODE_ == 4;   
  static constexpr bool OUT32 = MODE_ >= 1 && MODE_ <= 3;  
  static constexpr bool STG32 = MODE_ == 1;             
  static constexpr bool PRENORM = MODE_ == 2;           
  static constexpr bool RESG = MODE_ == 2 || MODE_ == 3;   
  static constexpr bool NORES = MODE_ == 4;             
  static_assert(MODE_ >= 0 && MODE_ <= 4, "MODE");
  static constexpr int BMT = BI * BJ;                   
  static constexpr bool SPLITN = BMT == 64;             
  static constexpr int NSUB = BMT / 64;                 
  static constexpr int ESZ = ZF32 ? 4 : 2;
  static constexpr int CHUNK_CH = 128 / ESZ;
  static constexpr int CHUNK_BYTES = BMT * 128;         
  static constexpr int NKCZ = CZ / CHUNK_CH;            
  static constexpr int KSG = CZ / 16, KSP = CH / 16;    
  static constexpr int BN = 32;                         
  static constexpr int NB = CZ / BN;                    
  static constexpr int NBW = SPLITN ? NB / 2 : NB;      
  static constexpr int NKG = CZ / 64, NKP = CH / 64;    
  static constexpr int SLOTG = CZ * 64, SLOTP = CH * 64;
  static constexpr int SLOT_BYTES = SLOTG > SLOTP ? SLOTG : SLOTP;   
  static constexpr bool W_RESIDENT = NSLOT >= 2 * NB;   
  static constexpr int W_CONSUMERS = 8;                 
                                                        
  static constexpr int NKCX = CH / 64;                  
  static constexpr int OB = 16 * 2 * BN * ESZ;          
  static constexpr int SMEM_X = NSUB * CH * 128;
  static constexpr int SMEM_Z = NKCZ * CHUNK_BYTES;
  static constexpr int SMEM_W = NSLOT * SLOT_BYTES;
  static constexpr int SMEM_OUT = 8 * OB;
  static constexpr int SMEM_GB = (2 * CZ + 2 * CH) * 4;
  static constexpr int NBAR = 2 * NKCZ + 2 + 2 * NSLOT;
  static constexpr int SMEM_BAR = ((NBAR * 8 + 127) / 128) * 128;
  static constexpr int SMEM = SMEM_X + SMEM_Z + SMEM_W + SMEM_OUT + SMEM_GB + SMEM_BAR;
  static_assert((BMT == 128 || BMT == 64) && BJ >= 64 && BJ % 64 == 0, "a consumer warpgroup serves 64 consecutive tokens of one pair row");
  static_assert(CZ % 64 == 0 && CH % 64 == 0, "C_Z, C_H multiples of 64");
  static_assert(NACC == 1 || (NACC == 2 && !SPLITN), "one or two accumulator sets (two: full-width tiles only)");
  static_assert(NBW % 2 == 0, "output blocks are finished in pairs (128-byte row segments)");
  static_assert(W_RESIDENT || NSLOT >= 4, "streamed ring: two blocks (gate + projection each) in flight");
  static_assert(SMEM <= SMEM_LIMIT, "shared memory over the sm_90 limit");
};



TMN_DEVI uint32_t swz128(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
TMN_DEVI float quad_sum(float v) {                     
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
TMN_DEVI float sigmoidf_(float g) { return math::sigmoid(g); }   


struct LnStats { float mA, rA, mB, rB; };








template <int KS, bool SERIAL = false, int CLS = math::REF>
TMN_DEVI LnStats ln_fragment(uint32_t (&fa)[KS][4], const float* sGamma, const float* sBeta, int lane, float eps) {
  constexpr float invC = 1.f / (16 * KS);
  float meanA, meanB;
  if (CLS == math::TX) {
    float sA_ = 0.f, sB_ = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      sA_ += bf16lo(fa[ks][0]) + bf16hi(fa[ks][0]) + bf16lo(fa[ks][2]) + bf16hi(fa[ks][2]);
      sB_ += bf16lo(fa[ks][1]) + bf16hi(fa[ks][1]) + bf16lo(fa[ks][3]) + bf16hi(fa[ks][3]);
    }
    meanA = quad_sum(sA_) * invC; meanB = quad_sum(sB_) * invC;
  } else {                                              
    float gA[KS], gB[KS];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      gA[ks] = __fadd_rn(__fadd_rn(bf16lo(fa[ks][0]), bf16hi(fa[ks][0])), __fadd_rn(bf16lo(fa[ks][2]), bf16hi(fa[ks][2])));
      gB[ks] = __fadd_rn(__fadd_rn(bf16lo(fa[ks][1]), bf16hi(fa[ks][1])), __fadd_rn(bf16lo(fa[ks][3]), bf16hi(fa[ks][3])));
    }
    meanA = math::ln_mean(quad_sum(math::tree_sum(gA)), invC); meanB = math::ln_mean(quad_sum(math::tree_sum(gB)), invC);
  }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);   
  float rA, rB;
  if (CLS == math::TX) {
    float vA = 0.f, vB = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float d;
      d = bf16lo(fa[ks][0]) - meanA; vA += d * d; d = bf16hi(fa[ks][0]) - meanA; vA += d * d;
      d = bf16lo(fa[ks][2]) - meanA; vA += d * d; d = bf16hi(fa[ks][2]) - meanA; vA += d * d;
      d = bf16lo(fa[ks][1]) - meanB; vB += d * d; d = bf16hi(fa[ks][1]) - meanB; vB += d * d;
      d = bf16lo(fa[ks][3]) - meanB; vB += d * d; d = bf16hi(fa[ks][3]) - meanB; vB += d * d;
    }
    rA = rsqrtf(quad_sum(vA) * invC + eps); rB = rsqrtf(quad_sum(vB) * invC + eps);
  } else {
    float gA[KS], gB[KS];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      gA[ks] = __fadd_rn(math::ln_sq_acc(math::ln_sq(bf16lo(fa[ks][0]), meanA), bf16hi(fa[ks][0]), meanA), math::ln_sq_acc(math::ln_sq(bf16lo(fa[ks][2]), meanA), bf16hi(fa[ks][2]), meanA));
      gB[ks] = __fadd_rn(math::ln_sq_acc(math::ln_sq(bf16lo(fa[ks][1]), meanB), bf16hi(fa[ks][1]), meanB), math::ln_sq_acc(math::ln_sq(bf16lo(fa[ks][3]), meanB), bf16hi(fa[ks][3]), meanB));
    }
    rA = math::ln_rstd(quad_sum(math::tree_sum(gA)), invC, eps); rB = math::ln_rstd(quad_sum(math::tree_sum(gB)), invC, eps);
  }
  const float mrA = meanA * rA, mrB = meanB * rB; (void)mrA; (void)mrB;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  uint32_t chain[2] = {0u, 0u};                        
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t k0 = (uint32_t)(16 * ks + 2 * (lane & 3)) + (SERIAL ? zero_dep(chain[ks & 1]) : 0u);
    const float2 g0 = lds64f(smem_u32(sGamma) + 4u * k0), b0 = lds64f(smem_u32(sBeta) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sGamma) + 4u * k0 + 32u), b1 = lds64f(smem_u32(sBeta) + 4u * k0 + 32u);
    if (CLS == math::TX) {                             
      fa[ks][0] = pack_bf16(fmaf(bf16lo(fa[ks][0]), rA * g0.x, fmaf(-mrA, g0.x, b0.x)), fmaf(bf16hi(fa[ks][0]), rA * g0.y, fmaf(-mrA, g0.y, b0.y)));
      fa[ks][1] = pack_bf16(fmaf(bf16lo(fa[ks][1]), rB * g0.x, fmaf(-mrB, g0.x, b0.x)), fmaf(bf16hi(fa[ks][1]), rB * g0.y, fmaf(-mrB, g0.y, b0.y)));
      fa[ks][2] = pack_bf16(fmaf(bf16lo(fa[ks][2]), rA * g1.x, fmaf(-mrA, g1.x, b1.x)), fmaf(bf16hi(fa[ks][2]), rA * g1.y, fmaf(-mrA, g1.y, b1.y)));
      fa[ks][3] = pack_bf16(fmaf(bf16lo(fa[ks][3]), rB * g1.x, fmaf(-mrB, g1.x, b1.x)), fmaf(bf16hi(fa[ks][3]), rB * g1.y, fmaf(-mrB, g1.y, b1.y)));
    } else {                                             
      fa[ks][0] = pack_bf16(math::ln_affine(bf16lo(fa[ks][0]), meanA, rA, g0.x, b0.x), math::ln_affine(bf16hi(fa[ks][0]), meanA, rA, g0.y, b0.y));
      fa[ks][1] = pack_bf16(math::ln_affine(bf16lo(fa[ks][1]), meanB, rB, g0.x, b0.x), math::ln_affine(bf16hi(fa[ks][1]), meanB, rB, g0.y, b0.y));
      fa[ks][2] = pack_bf16(math::ln_affine(bf16lo(fa[ks][2]), meanA, rA, g1.x, b1.x), math::ln_affine(bf16hi(fa[ks][2]), meanA, rA, g1.y, b1.y));
      fa[ks][3] = pack_bf16(math::ln_affine(bf16lo(fa[ks][3]), meanB, rB, g1.x, b1.x), math::ln_affine(bf16hi(fa[ks][3]), meanB, rB, g1.y, b1.y));
    }
    chain[ks & 1] = fa[ks][0] ^ fa[ks][3];
  }
  return LnStats{meanA, rA, meanB, rB};
}



template <int KS, int CHUNK_BYTES = 16384>
TMN_DEVI LnStats ln_rows_f32(uint32_t (&fa)[KS][4], uint32_t sA_u, int rowA, int rowB, const float* sGamma, const float* sBeta, int lane, float eps) {
  constexpr float invC = 1.f / (16 * KS);
  const int q = lane & 3;
  auto addr = [&](int row, int ks, int hi8) -> uint32_t {          
    return sA_u + (uint32_t)(ks >> 1) * (uint32_t)CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 1) * 16 + 2 * q + 8 * hi8) * 4));
  };
  float gA[KS], gB[KS];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    gA[ks] = __fadd_rn(__fadd_rn(a0.x, a0.y), __fadd_rn(a1.x, a1.y)); gB[ks] = __fadd_rn(__fadd_rn(b0.x, b0.y), __fadd_rn(b1.x, b1.y));
  }
  const float meanA = math::ln_mean(quad_sum(math::tree_sum(gA)), invC), meanB = math::ln_mean(quad_sum(math::tree_sum(gB)), invC);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    gA[ks] = __fadd_rn(math::ln_sq_acc(math::ln_sq(a0.x, meanA), a0.y, meanA), math::ln_sq_acc(math::ln_sq(a1.x, meanA), a1.y, meanA));
    gB[ks] = __fadd_rn(math::ln_sq_acc(math::ln_sq(b0.x, meanB), b0.y, meanB), math::ln_sq_acc(math::ln_sq(b1.x, meanB), b1.y, meanB));
  }
  const float rA = math::ln_rstd(quad_sum(math::tree_sum(gA)), invC, eps), rB = math::ln_rstd(quad_sum(math::tree_sum(gB)), invC, eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sGamma) + 4u * k0), c0 = lds64f(smem_u32(sBeta) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sGamma) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sBeta) + 4u * k0 + 32u);
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    fa[ks][0] = pack_bf16(math::ln_affine(a0.x, meanA, rA, g0.x, c0.x), math::ln_affine(a0.y, meanA, rA, g0.y, c0.y));
    fa[ks][1] = pack_bf16(math::ln_affine(b0.x, meanB, rB, g0.x, c0.x), math::ln_affine(b0.y, meanB, rB, g0.y, c0.y));
    fa[ks][2] = pack_bf16(math::ln_affine(a1.x, meanA, rA, g1.x, c1.x), math::ln_affine(a1.y, meanA, rA, g1.y, c1.y));
    fa[ks][3] = pack_bf16(math::ln_affine(b1.x, meanB, rB, g1.x, c1.x), math::ln_affine(b1.y, meanB, rB, g1.y, c1.y));
  }
  return LnStats{meanA, rA, meanB, rB};
}
















template <int ROW, int KS>   
TMN_DEVI float frag_val(const uint32_t (&fa)[KS][4], int ks, int m) {
  const uint32_t r = fa[ks][ROW + (m >> 1) * 2];
  return (m & 1) ? bf16hi(r) : bf16lo(r);
}
template <int TREE, int ROW, int PASS, int KS>
TMN_DEVI float stock_row_sum(const uint32_t (&fa)[KS][4], float mean, int lane) {
  constexpr int NCH = KS / 4;                            
  float A[4][4];
#pragma unroll
  for (int ks4 = 0; ks4 < 4; ++ks4) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (PASS == 0) {
        float acc = frag_val<ROW>(fa, ks4, m);
#pragma unroll
        for (int c = 1; c < NCH; ++c) acc = __fadd_rn(acc, frag_val<ROW>(fa, ks4 + 4 * c, m));
        A[ks4][m] = acc;
      } else {
        float d = __fsub_rn(frag_val<ROW>(fa, ks4, m), mean); float acc = __fmul_rn(d, d);
#pragma unroll
        for (int c = 1; c < NCH; ++c) { d = __fsub_rn(frag_val<ROW>(fa, ks4 + 4 * c, m), mean); acc = __fmaf_rn(d, d, acc); }
        A[ks4][m] = acc;
      }
    }
  }
  const int q = lane & 3;
  if (TREE == 0) {
    float sr[4][2];
#pragma unroll
    for (int ks4 = 0; ks4 < 4; ++ks4) {
#pragma unroll
      for (int h = 0; h < 2; ++h) sr[ks4][h] = __fadd_rn(A[ks4][2 * h], A[ks4][2 * h + 1]);
    }
#pragma unroll
    for (int step = 1; step < 4; ++step) {
#pragma unroll
      for (int ks4 = 0; ks4 < 4; ++ks4) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float in = __shfl_sync(0xffffffffu, sr[ks4][h], (lane - 1) & 31);
          const float nxt = __fadd_rn(__fadd_rn(in, A[ks4][2 * h]), A[ks4][2 * h + 1]);
          sr[ks4][h] = (q == step) ? nxt : sr[ks4][h];
        }
      }
    }
    const float S = __fadd_rn(__fadd_rn(__fadd_rn(sr[0][0], sr[2][0]), __fadd_rn(sr[1][0], sr[3][0])),
                              __fadd_rn(__fadd_rn(sr[0][1], sr[2][1]), __fadd_rn(sr[1][1], sr[3][1])));
    return __shfl_sync(0xffffffffu, S, lane | 3);
  } else if (TREE == 1) {
    float u[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float t = __fadd_rn(A[k2][m], A[k2 + 2][m]);
        u[k2][m] = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, 1));
      }
    }
    const float v00 = __fadd_rn(u[0][0], u[0][1]), v01 = __fadd_rn(u[0][2], u[0][3]);
    const float v10 = __fadd_rn(u[1][0], u[1][1]), v11 = __fadd_rn(u[1][2], u[1][3]);
    const float w0 = __fadd_rn(v00, v10), w1 = __fadd_rn(v01, v11);
    const float zz = __fadd_rn(w0, w1);
    return __fadd_rn(zz, __shfl_xor_sync(0xffffffffu, zz, 2));
  } else {
    const int half = q >> 1;
    float sa = A[0][0], sb = A[0][1];
#pragma unroll
    for (int j = 1; j < 16; ++j) {
      const int ks4 = j >> 2, m0 = (j & 2) ? 2 : 0;
      const float va = __shfl_xor_sync(0xffffffffu, sa, 2), vb = __shfl_xor_sync(0xffffffffu, sb, 2);
      const float na = __fadd_rn(va, A[ks4][m0]), nb = __fadd_rn(vb, A[ks4][m0 + 1]);
      const bool mine = half == (j & 1);
      sa = mine ? na : sa; sb = mine ? nb : sb;
    }
    const float ua = __fadd_rn(sa, __shfl_xor_sync(0xffffffffu, sa, 1)), ub = __fadd_rn(sb, __shfl_xor_sync(0xffffffffu, sb, 1));
    const float S = __fadd_rn(ua, ub);
    return __shfl_sync(0xffffffffu, S, lane | 2);
  }
}
template <int TREE, bool SERIAL = false, int KS>   
TMN_DEVI LnStats ln_stock(uint32_t (&fa)[KS][4], const float* sGamma, const float* sBeta, int lane, float eps) {
  constexpr float invC = 1.f / (16 * KS);
  const float meanA = __fmul_rn(stock_row_sum<TREE, 0, 0>(fa, 0.f, lane), invC);
  const float meanB = __fmul_rn(stock_row_sum<TREE, 1, 0>(fa, 0.f, lane), invC);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  
  
  const float rA = rsqrt_approx_ftz(__fmaf_rn(stock_row_sum<TREE, 0, 1>(fa, meanA, lane), invC, eps));
  const float rB = rsqrt_approx_ftz(__fmaf_rn(stock_row_sum<TREE, 1, 1>(fa, meanB, lane), invC, eps));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  uint32_t chain[2] = {0u, 0u};                        
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t k0 = (uint32_t)(16 * ks + 2 * (lane & 3)) + (SERIAL ? zero_dep(chain[ks & 1]) : 0u);
    const float2 g0 = lds64f(smem_u32(sGamma) + 4u * k0), b0 = lds64f(smem_u32(sBeta) + 4u * k0);          
    const float2 g1 = lds64f(smem_u32(sGamma) + 4u * k0 + 32u), b1 = lds64f(smem_u32(sBeta) + 4u * k0 + 32u);  
#define TMN_LNY(x, mean, r, g, b) __fmaf_rn(__fmul_rn(__fsub_rn((x), (mean)), (r)), (g), (b))
    fa[ks][0] = pack_bf16(TMN_LNY(bf16lo(fa[ks][0]), meanA, rA, g0.x, b0.x), TMN_LNY(bf16hi(fa[ks][0]), meanA, rA, g0.y, b0.y));
    fa[ks][1] = pack_bf16(TMN_LNY(bf16lo(fa[ks][1]), meanB, rB, g0.x, b0.x), TMN_LNY(bf16hi(fa[ks][1]), meanB, rB, g0.y, b0.y));
    fa[ks][2] = pack_bf16(TMN_LNY(bf16lo(fa[ks][2]), meanA, rA, g1.x, b1.x), TMN_LNY(bf16hi(fa[ks][2]), meanA, rA, g1.y, b1.y));
    fa[ks][3] = pack_bf16(TMN_LNY(bf16lo(fa[ks][3]), meanB, rB, g1.x, b1.x), TMN_LNY(bf16hi(fa[ks][3]), meanB, rB, g1.y, b1.y));
#undef TMN_LNY
    if (SERIAL) chain[ks & 1] = fa[ks][0] ^ fa[ks][3];
  }
  return LnStats{meanA, rA, meanB, rB};
}


template <int KS, int CHUNK_BYTES = 16384>
TMN_DEVI void load_frag_bf16(uint32_t (&f)[KS][4], uint32_t base_u, int rho0, int lane) {
  const int mat = lane >> 3, r8 = lane & 7;
  const int row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int kc = ks >> 2, kin = (ks & 3) * 16 + ((mat & 2) ? 8 : 0);
    ldsm_x4(f[ks], base_u + kc * CHUNK_BYTES + swz128(row, kin * 2));
  }
}

namespace sm90 {





template <class G, bool HAS_MASK, int LNM, bool SAVE, bool EMITX = false>
TMN_DEVI void k1_body(const K1Params& p) {
  constexpr int CZ = G::CZ, KS = G::KS, NSLOT = G::NSLOT, SPB = G::SPB, NBLK = G::NBLK, SKCH = G::SKCH, SLOT_BYTES = G::SLOT_BYTES, BI = G::BI, BJ = G::BJ;
  static_assert(!(G::ZF32 && LNM == 2), "the reference-order LayerNorm is defined on bf16 inputs");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = smem + G::SMEM_A;
  uint8_t* sStage = sW + G::SMEM_W;
  float* sGamma = reinterpret_cast<float*>(sStage + G::SMEM_STAGE);
  float* sBeta = sGamma + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sGamma) + G::SMEM_GB);
  uint64_t* barA_full = bars + 0;
  uint64_t* barA_empty = bars + 1;
  uint64_t* barW_full = bars + 2;               
  uint64_t* barW_empty = bars + 2 + NSLOT;       
  uint64_t* barGo = bars + G::NBAR;              
  static_assert((G::NBAR + 1) * 8 <= G::SMEM_BAR, "barrier area");
  
  
  constexpr int K1OFF = TMN_K1_START_OFFSET <= 0 ? 0 : (G::W_RESIDENT || TMN_K1_START_OFFSET <= G::NSLOT / G::SPB - 1) ? TMN_K1_START_OFFSET : (G::NSLOT / G::SPB - 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);   
                                                            
  if (tid == 0 && dyn_smem_size() < (uint32_t)G::SMEM) __trap();
  const int n_iter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;     
  for (int i = tid; i < CZ; i += G::NTHR) { sGamma[i] = p.gamma[i]; sBeta[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(barA_full, 1); mbar_init(barA_empty, 4 * G::NCWG);           
    for (int s = 0; s < NSLOT; ++s) { mbar_init(barW_full + s, 1); mbar_init(barW_empty + s, 4 * G::NCWG); }
    if (K1OFF > 0) mbar_init(barGo, 1);
    fence_barrier_init();
    tma_prefetch_desc(&p.tm_z); tma_prefetch_desc(&p.tm_w);
    if (TMN_K1_BULK_STORE) tma_prefetch_desc(&p.tm_ab);
  }
  __syncthreads();

  if (wg == 0) {
    
    setmaxnreg_dec<G::PROD_REGS>();
    if (warp == 0 && lane == 0) {                       
      for (int it = 0; it < n_iter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(barA_empty, (it - 1) & 1);
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_arrive_expect_tx(barA_full, G::SMEM_A);
#pragma unroll
        for (int kc = 0; kc < G::NKCA; ++kc) tma_load_3d(sA + kc * G::CHUNK_BYTES, &p.tm_z, barA_full, kc * G::CHUNK_CH, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {                
      const uint32_t per_tile = (uint32_t)(NBLK * SPB);
      const uint32_t n_w = G::W_RESIDENT ? (n_iter > 0 ? per_tile : 0u) : (uint32_t)n_iter * per_tile;
      for (uint32_t w_iter = 0; w_iter < n_w; ++w_iter) {
        const int s = w_iter % NSLOT; const uint32_t u = w_iter / NSLOT;
        if (u > 0) mbar_wait(barW_empty + s, (u - 1) & 1);
        mbar_arrive_expect_tx(barW_full + s, SLOT_BYTES);
        const int hb = w_iter % per_tile, b = hb / SPB, h = hb % SPB;
#pragma unroll
        for (int kk = 0; kk < SKCH; ++kk) tma_load_2d(sW + s * SLOT_BYTES + kk * 8192, &p.tm_w, barW_full + s, (h * SKCH + kk) * 64, 64 * b);
      }
    }
    __syncwarp();
    return;
  }

  
  setmaxnreg_inc<G::CONS_REGS>();
  const int cw = wg - 1;                 
  const int wiw = warp & 3;              
  const uint32_t sA_u = smem_u32(sA), sW_u = smem_u32(sW);
  const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * 8192);   
  const size_t plane = (size_t)p.Np * (size_t)p.Np;
  const int rho0 = 64 * cw + 16 * wiw;                  
  const int rowA = rho0 + (lane >> 2), rowB = rowA + 8;  
  
  const int idx = lane >> 3, rr = lane & 7;
  const int chq = 8 * (idx >> 1) + rr;
  const uint32_t sts_off0 = (uint32_t)chq * 128 + (uint32_t)(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts_off1 = sts_off0 + 16 * 128;
  
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const uint32_t ld_off0 = (uint32_t)st_ch0 * 128 + (uint32_t)((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = (uint32_t)(st_ch0 + 4) * 128 + (uint32_t)((st_g ^ ((st_ch0 + 4) & 7)) * 16);
  const int bar_id = 1 + cw;                            
  uint32_t w_iter = 0;
  
  
  
  constexpr bool TMAST = (TMN_K1_BULK_STORE != 0) && (BJ % 64 == 0);
  const bool st_elect = (wiw == 0) && (lane == 0);

  if (K1OFF > 0 && cw == 1 && n_iter > 0) mbar_wait(barGo, 0);   
  for (int t_local = 0; t_local < n_iter; ++t_local) {
    const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    
    const int iA = i0 + rowA / BJ, jA = j0 + rowA % BJ, iB = i0 + rowB / BJ, jB = j0 + rowB % BJ;
    const bool vA = (iA < p.N) && (jA < p.N), vB = (iB < p.N) && (jB < p.N);
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (size_t)iA * p.ms_i + (size_t)jA * p.ms_j);
      if (vB) mB = __ldg(p.mask + (size_t)iB * p.ms_i + (size_t)jB * p.ms_j);
    }
    const int rho_g = 64 * cw + 8 * st_g;                                  
    const int is_ = i0 + rho_g / BJ, js_ = j0 + rho_g % BJ;
    const bool st_ok = (is_ < p.Np) && (js_ < p.Np);
    const int st_n = min(8, p.Np - js_);                                   
    __nv_bfloat16* gp0 = p.ab + (size_t)st_ch0 * plane + (size_t)is_ * p.Np + js_;   
    const size_t blk_stride = 32 * plane, e_stride = 4 * plane;
    const int iw = i0 + (64 * cw) / BJ, jw = j0 + (64 * cw) % BJ;              

    
    mbar_wait(barA_full, t_local & 1);
    uint32_t fa[KS][4];
    LnStats st;
    if (G::ZF32) {
      st = ln_rows_f32<KS, G::CHUNK_BYTES>(fa, sA_u, rowA, rowB, sGamma, sBeta, lane, p.eps);
    } else {
      load_frag_bf16<KS, G::CHUNK_BYTES>(fa, sA_u, rho0, lane);
    }
    
    
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(barA_empty);              
    if (!G::ZF32) {
      constexpr bool LNSER = KS >= 24;                   
      if (LNM == 1) st = ln_fragment<KS, LNSER>(fa, sGamma, sBeta, lane, p.eps);
      else if (LNM == 4) st = ln_fragment<KS, false, math::TX>(fa, sGamma, sBeta, lane, p.eps);
      else if (LNM == 2) st = ln_stock<0, LNSER>(fa, sGamma, sBeta, lane, p.eps);
      else st = LnStats{0.f, 1.f, 0.f, 1.f};
    }
    if (EMITX) {                                          
      const int q = lane & 3;
      __nv_bfloat16* xa = p.xz + ((size_t)iA * (size_t)p.xs_i + (size_t)jA * (size_t)p.xs_j) + 2 * q;
      __nv_bfloat16* xb = p.xz + ((size_t)iB * (size_t)p.xs_i + (size_t)jB * (size_t)p.xs_j) + 2 * q;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if (vA) { stg32(xa + 16 * ks, fa[ks][0]); stg32(xa + 16 * ks + 8, fa[ks][2]); }
        if (vB) { stg32(xb + 16 * ks, fa[ks][1]); stg32(xb + 16 * ks + 8, fa[ks][3]); }
      }
    }
    if (SAVE) {                                           
      if (p.stats != nullptr && (lane & 3) == 0) {
        if (vA) { p.stats[2 * ((size_t)iA * p.N + jA)] = st.mA; p.stats[2 * ((size_t)iA * p.N + jA) + 1] = st.rA; }
        if (vB) { p.stats[2 * ((size_t)iB * p.N + jB)] = st.mB; p.stats[2 * ((size_t)iB * p.N + jB) + 1] = st.rB; }
      }
    }

    
    float acc0[32], acc1[32];
    auto slot_of = [&](uint32_t wi) -> int { return G::W_RESIDENT ? (int)(wi % (uint32_t)(NBLK * SPB)) : (int)(wi % NSLOT); };
    auto phase_of = [&](uint32_t wi) -> uint32_t { return G::W_RESIDENT ? 0u : ((wi / NSLOT) & 1u); };
    auto issue_block = [&](float (&ac)[32], uint32_t wi) {
      uint32_t dlo[SPB], dhi[SPB];
#pragma unroll
      for (int j = 0; j < SPB; ++j) {
        const int s = slot_of(wi + j);
        mbar_wait(barW_full + s, phase_of(wi + j));
        const uint64_t d = smem_desc(sW_u + s * SLOT_BYTES, 16, 1024, 1);
        dlo[j] = (uint32_t)d; dhi[j] = (uint32_t)(d >> 32);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) ac[i] = 0.f;
      fence_regs(ac);
      wgmma_fence();
      mma_chain<SKCH>(ac, fa, dlo, dhi);
      wgmma_commit();
    };
    auto epilogue = [&](float (&ac)[32], int b, uint32_t wi, bool release) {   
      fence_regs(ac);
      __syncwarp();
      if (K1OFF > 0 && cw == 0 && t_local == 0 && b == K1OFF - 1 && wiw == 0 && lane == 0) mbar_arrive(barGo);   
      if (release && !G::W_RESIDENT) {
        if (lane == 0) {
#pragma unroll
          for (int j = 0; j < SPB; ++j) mbar_arrive(barW_empty + slot_of(wi + j));
        }
      }
      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float vA0 = math::gate(ac[4 * q + 0], ac[4 * (q + 4) + 0], mA), vA1 = math::gate(ac[4 * q + 1], ac[4 * (q + 4) + 1], mA);   
        float vB0 = math::gate(ac[4 * q + 2], ac[4 * (q + 4) + 2], mB), vB1 = math::gate(ac[4 * q + 3], ac[4 * (q + 4) + 3], mB);
        if (!vA) { vA0 = 0.f; vA1 = 0.f; }
        if (!vB) { vB0 = 0.f; vB1 = 0.f; }
        pk[q][0] = pack_bf16(vA0, vA1); pk[q][1] = pack_bf16(vB0, vB1);
      }
      const uint32_t sbuf = stage_u + (uint32_t)((b & 1) * 4096);            
      stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);      
      stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);      
      if (TMAST && p.vec) {
        fence_proxy_async();                                                 
        if (st_elect) tma_store_wait_read<0>();                              
        named_bar_sync(bar_id, 128);
        if (st_elect) { tma_store_3d(&p.tm_ab, sStage + cw * 8192 + (b & 1) * 4096, jw, iw, 32 * b); tma_store_commit(); }
      } else {
        named_bar_sync(bar_id, 128);
        const uint4 v0 = lds128(sbuf + ld_off0), v1 = lds128(sbuf + ld_off1);
        const size_t bo = (size_t)b * blk_stride;
        if (st_ok) {
          if (p.vec) { stg128(gp0 + bo, v0); stg128(gp0 + bo + e_stride, v1); }
          else { stg_ragged(gp0 + bo, v0, st_n); stg_ragged(gp0 + bo + e_stride, v1, st_n); }   
        }
      }
    };

    if constexpr (G::SCHED == 1) {
      
      (void)acc1; (void)issue_block;
#pragma unroll 1
      for (int b = 0; b < NBLK; ++b, w_iter += SPB) {
        static_for<SPB>([&](auto Jc) {
          constexpr int J = decltype(Jc)::value;
          const int s = slot_of(w_iter + J);
          mbar_wait(barW_full + s, phase_of(w_iter + J));
          const uint64_t d = smem_desc(sW_u + s * SLOT_BYTES, 16, 1024, 1);
          if (J == 0) {
#pragma unroll
            for (int i = 0; i < 32; ++i) acc0[i] = 0.f;
            fence_regs(acc0);
          }
          wgmma_fence();
          mma_group<SKCH, KS, J>(acc0, fa, (uint32_t)d, (uint32_t)(d >> 32));
          wgmma_commit();                                
        });
        wgmma_wait<0>();
        if (!G::W_RESIDENT) {                            
#pragma unroll                                           
          for (int j = 0; j < SPB; ++j) { __syncwarp(); if (lane == 0) mbar_arrive(barW_empty + slot_of(w_iter + j)); }
        }
        epilogue(acc0, b, w_iter, false);
      }
    } else {
    issue_block(acc0, w_iter);
#pragma unroll 1
    for (int b = 0; b < NBLK; b += 2, w_iter += 2 * SPB) {
      issue_block(acc1, w_iter + SPB);
      wgmma_wait<1>();
      epilogue(acc0, b, w_iter, true);
      if (b + 2 < NBLK) { issue_block(acc0, w_iter + 2 * SPB); wgmma_wait<1>(); }
      else { wgmma_wait<0>(); }
      epilogue(acc1, b + 1, w_iter + SPB, true);
    }
    }
    
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }
  if (TMAST && st_elect) tma_store_wait_all();           
}









template <class G, int LNM, bool UPD = false>
TMN_DEVI void k3_body(const K3Params& p) {
  constexpr int CZ = G::CZ, CH = G::CH, KSG = G::KSG, KSP = G::KSP, NKG = G::NKG, NKP = G::NKP, NB = G::NB, NBW = G::NBW, BN = G::BN, NSLOT = G::NSLOT;
  constexpr int NKCZ = G::NKCZ, BI = G::BI, BJ = G::BJ, OB = G::OB, SLOT_BYTES = G::SLOT_BYTES, CHB = G::CHUNK_BYTES, ESZ = G::ESZ;
  constexpr bool SPLITN = G::SPLITN, ZF32 = G::ZF32, OUT32 = G::OUT32, STG32 = G::STG32, PRENORM = G::PRENORM, RESG = G::RESG, NORES = G::NORES;
  constexpr int OSZ = OUT32 ? 4 : 2;                     
  static_assert(!(ZF32 && (LNM == 2 || LNM == 3)), "the reference-order LayerNorm is defined on bf16 inputs");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sZ = sX + G::SMEM_X;
  uint8_t* sW = sZ + G::SMEM_Z;
  uint8_t* sOut = sW + G::SMEM_W;
  float* sGin = reinterpret_cast<float*>(sOut + G::SMEM_OUT);
  float* sBin = sGin + CZ; float* sGout = sBin + CZ; float* sBout = sGout + CH;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sGin) + G::SMEM_GB);
  uint64_t* barZ_full = bars;                 
  uint64_t* barX_full = bars + NKCZ;
  uint64_t* barX_empty = barX_full + 1;       
  uint64_t* barZ_empty = barX_empty + 1;      
  uint64_t* barW_full = barZ_empty + NKCZ;    
  uint64_t* barW_empty = barW_full + NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);   
                                                            
  if (tid == 0 && dyn_smem_size() < (uint32_t)G::SMEM) __trap();
  const int n_iter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHREADS) { sGin[i] = p.gamma_in[i]; sBin[i] = p.beta_in[i]; }
  for (int i = tid; i < CH; i += NTHREADS) { sGout[i] = p.gamma_out[i]; sBout[i] = p.beta_out[i]; }
  
  constexpr bool R240 = (TMN_K3_REGS_24_240 != 0) && !G::ZF32 && !G::OUT32 && !G::RESG && !G::PRENORM;
  if (tid == 0) {
    for (int kc = 0; kc < NKCZ; ++kc) mbar_init(barZ_full + kc, 1);
    mbar_init(barX_full, 1); mbar_init(barX_empty, 8);
    for (int kc = 0; kc < NKCZ; ++kc) mbar_init(barZ_empty + kc, 8);
    for (int s = 0; s < NSLOT; ++s) { mbar_init(barW_full + s, 1); mbar_init(barW_empty + s, G::W_CONSUMERS); }
    fence_barrier_init();
    tma_prefetch_desc(&p.tm_z); tma_prefetch_desc(&p.tm_x); tma_prefetch_desc(&p.tm_wg); tma_prefetch_desc(&p.tm_wo);
    if ((TMN_K3_BULK_STORE != 0) && !G::ZF32 && !G::OUT32 && !G::RESG && !G::PRENORM) tma_prefetch_desc(&p.tm_out);
  }
  __syncthreads();

  if (wg == 0) {
    
    setmaxnreg_dec<(R240 ? 24 : 40)>();
    if (warp == 0 && lane == 0) {
      for (int t_local = 0; t_local < n_iter; ++t_local) {
        const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        if (t_local > 0) mbar_wait(barX_empty, (t_local - 1) & 1);
        mbar_arrive_expect_tx(barX_full, G::SMEM_X);
#pragma unroll
        for (int h = 0; h < G::NSUB; ++h) {              
          const int ih = i0 + (64 * h) / BJ, jh = j0 + (64 * h) % BJ;
#pragma unroll
          for (int kx = 0; kx < G::NKCX; ++kx) tma_load_3d(sX + h * (CH * 128) + kx * 8192, &p.tm_x, barX_full, jh, ih, kx * 64);
        }
#pragma unroll 1
        for (int kc = 0; kc < NKCZ; ++kc) {
          if (t_local > 0) mbar_wait(barZ_empty + kc, (t_local - 1) & 1);
          mbar_arrive_expect_tx(barZ_full + kc, CHB);
          tma_load_3d(sZ + kc * CHB, &p.tm_z, barZ_full + kc, kc * G::CHUNK_CH, j0, i0);
        }
      }
    } else if (warp == 1 && lane == 0) {
      const uint32_t per_tile = 2u * NB;
      const uint32_t n_w = G::W_RESIDENT ? (n_iter > 0 ? per_tile : 0u) : (uint32_t)n_iter * per_tile;
      for (uint32_t seq = 0; seq < n_w; ++seq) {         
        const int s = seq % NSLOT; const uint32_t u = seq / NSLOT;
        if (u > 0) mbar_wait(barW_empty + s, (u - 1) & 1);
        const int b = (int)((seq % per_tile) >> 1), which = (int)(seq & 1u);
        if (which == 0) {
          mbar_arrive_expect_tx(barW_full + s, G::SLOTP);
#pragma unroll
          for (int kc = 0; kc < NKP; ++kc) tma_load_2d(sW + s * SLOT_BYTES + kc * 4096, &p.tm_wo, barW_full + s, kc * 64, BN * b);
        } else {
          mbar_arrive_expect_tx(barW_full + s, G::SLOTG);
#pragma unroll
          for (int kc = 0; kc < NKG; ++kc) tma_load_2d(sW + s * SLOT_BYTES + kc * 4096, &p.tm_wg, barW_full + s, kc * 64, BN * b);
        }
      }
    }
    __syncwarp();
    return;
  }

  
  setmaxnreg_inc<(R240 ? 240 : 232)>();
#ifdef TMN_DEV_PROF
  unsigned long long pf[12] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
  long long pt0 = clock64();
#define PF(i) do { long long t1_ = clock64(); pf[i] += (unsigned long long)(t1_ - pt0); pt0 = t1_; } while (0)
#else
#define PF(i) do { } while (0)
#endif
  const int cw = wg - 1, wiw = warp & 3, mat = lane >> 3, r8 = lane & 7;
  const int tok0 = SPLITN ? 0 : 64 * cw;                 
  const uint32_t sZ_u = smem_u32(sZ), sX_u = smem_u32(sX) + (uint32_t)((tok0 / 64) * (CH * 128)), sW_u = smem_u32(sW);
  const uint32_t stg_u = smem_u32(sOut) + (uint32_t)((4 * cw + wiw) * OB);   
  const int rho0 = tok0 + 16 * wiw;                      
  const int rowA = rho0 + (lane >> 2), rowB = rowA + 8;   
  const int gq = lane >> 2, q2 = 2 * (lane & 3);         
  
  
  
  
  const int lrow = r8 + 8 * (mat & 1);
  constexpr int NGR = STG32 ? 8 : 4;                     
  
  
  
  constexpr bool K3ST = (TMN_K3_BULK_STORE != 0) && !ZF32 && !OUT32 && !RESG && !PRENORM;
  uint32_t zdep = 0;
  for (int t_local = 0; t_local < n_iter; ++t_local) {
    const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int iw = i0 + tok0 / BJ, jw = j0 + tok0 % BJ;               

    
    
    uint32_t fx[KSP][4];
    PF(0);                                               
    mbar_wait(barX_full, t_local & 1);
    PF(1);                                               
    {
      const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KSP; ++ks) {
        const int krow = 16 * ks + r8 + ((mat & 2) ? 8 : 0);
        ldsm_x4_t(fx[ks], sX_u + swz128(krow, tokc * 2));
      }
      uint32_t dep = 0;                                  
#pragma unroll                                           
      for (int ks = 0; ks < KSP; ++ks) dep ^= fx[ks][0];
      dep = zero_dep(__reduce_or_sync(0xffffffffu, dep));
      fence_proxy_async();
      if (lane == 0) mbar_arrive_dep(barX_empty, dep);
    }
    PF(2);                                               
#ifndef TMN_DEV_NOLN
    if (LNM == 2) ln_stock<1>(fx, sGout, sBout, lane, p.eps); else if (LNM == 3) ln_stock<2>(fx, sGout, sBout, lane, p.eps);
    else if (LNM == 4) ln_fragment<KSP, true, math::TX>(fx, sGout, sBout, lane, p.eps); else ln_fragment<KSP, true>(fx, sGout, sBout, lane, p.eps);
#endif
    PF(3);                                               
    
    uint32_t fz[KSG][4];
    for (int kc = 0; kc < NKCZ; ++kc) mbar_wait(barZ_full + kc, t_local & 1);
    PF(4);                                               
    if (ZF32) ln_rows_f32<KSG, CHB>(fz, sZ_u, rowA, rowB, sGin, sBin, lane, p.eps);   
    else load_frag_bf16<KSG, CHB>(fz, sZ_u, rho0, lane);
    {   
      uint32_t dep = 0;
#pragma unroll
      for (int ks = 0; ks < KSG; ++ks) dep ^= fz[ks][0] ^ fz[ks][3];
      dep = zero_dep(__reduce_or_sync(0xffffffffu, dep));
      fence_proxy_async();
      if (lane == 0) {
#pragma unroll
        for (int kc = 0; kc < NKCZ; ++kc) {
          const int pair_b0 = (kc * G::CHUNK_CH) / (2 * BN) * 2;                        
          const bool mine = SPLITN ? (((pair_b0 >> 1) & 1) == cw) : true;             
          const bool now = !(p.residual && mine && !RESG && !NORES);                                
          if (now) mbar_arrive_dep(barZ_empty + kc, dep);   
        }
      }
    }
    PF(5);                                               
#ifndef TMN_DEV_NOLN
    if (!ZF32 && !PRENORM) { if (LNM == 2 || LNM == 3) ln_stock<0>(fz, sGin, sBin, lane, p.eps); else if (LNM == 4) ln_fragment<KSG, true, math::TX>(fz, sGin, sBin, lane, p.eps); else ln_fragment<KSG, true>(fz, sGin, sBin, lane, p.eps); }
#endif
    PF(6);                                               

    
    float accP0[16], accG0[16], accP1[16], accG1[16];
    auto blk_of = [&](int qb) -> int { return SPLITN ? 4 * (qb >> 1) + 2 * cw + (qb & 1) : qb; };   
    auto slot_of = [&](uint32_t seq) -> int { return G::W_RESIDENT ? (int)(seq % (2u * NB)) : (int)(seq % NSLOT); };
    auto phase_of = [&](uint32_t seq) -> uint32_t { return G::W_RESIDENT ? 0u : ((seq / NSLOT) & 1u); };
    auto issue = [&](float (&accP)[16], float (&accG)[16], int qb) {
      const uint32_t seqP = ((uint32_t)t_local * NB + (uint32_t)blk_of(qb)) * 2u, seqG = seqP + 1u;
      {
        const int s = slot_of(seqP); mbar_wait(barW_full + s, phase_of(seqP));
        PF(7);                                           
        const uint64_t d = smem_desc(sW_u + s * SLOT_BYTES, 16, 1024, 1);
#pragma unroll
        for (int i = 0; i < 16; ++i) accP[i] = 0.f;
        fence_regs(accP);
        wgmma_fence();
        mma_chain32<KSP>(accP, fx, (uint32_t)d, (uint32_t)(d >> 32));
        wgmma_commit();
      }
      {
        PF(8);                                           
        const int s = slot_of(seqG); mbar_wait(barW_full + s, phase_of(seqG));
        PF(7);                                           
        const uint64_t d = smem_desc(sW_u + s * SLOT_BYTES, 16, 1024, 1);
#pragma unroll
        for (int i = 0; i < 16; ++i) accG[i] = 0.f;
        fence_regs(accG);
        wgmma_fence();
        mma_chain32<KSG>(accG, fz, (uint32_t)d, (uint32_t)(d >> 32));
        wgmma_commit();
        PF(8);                                           
      }
    };
    
    
    constexpr int RSTEP = STG32 ? 2 : 4;                 
    constexpr int OGB = RESG ? 32 : 16;                  
    const int rl = 16 * wiw + (STG32 ? (lane >> 4) : (lane >> 3)), cgl = STG32 ? (lane & 15) : (lane & 7);   
    const int jl = jw + rl;
    const size_t orow_off = (((size_t)iw * p.N + jl) * CZ) * OSZ + (size_t)OGB * cgl;
    uint8_t* orow = reinterpret_cast<uint8_t*>(p.out) + orow_off;
    const uint8_t* zrow = reinterpret_cast<const uint8_t*>(p.zres) + orow_off;          
    const int nvalid = iw < p.N ? (p.N - jl + RSTEP - 1) / RSTEP : 0;                     
    constexpr size_t GSTRIDE = (size_t)RSTEP * CZ * OSZ;                                 
    auto release = [&](int qb) {                         
      __syncwarp();
      if (!G::W_RESIDENT && lane == 0) {
        const uint32_t seqP = ((uint32_t)t_local * NB + (uint32_t)blk_of(qb)) * 2u;
        mbar_arrive(barW_empty + slot_of(seqP)); mbar_arrive(barW_empty + slot_of(seqP + 1u));
      }
    };
    
    auto stage = [&](float (&accP)[16], float (&accG)[16], int h, int b0) {
      fence_regs(accP); fence_regs(accG);
      if (!STG32) {
        uint32_t fr[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {                    
          fr[j >> 1][2 * (j & 1)] = pack_bf16(math::gate(accG[4 * j + 0], accP[4 * j + 0]), math::gate(accG[4 * j + 1], accP[4 * j + 1]));
          fr[j >> 1][2 * (j & 1) + 1] = pack_bf16(math::gate(accG[4 * j + 2], accP[4 * j + 2]), math::gate(accG[4 * j + 3], accP[4 * j + 3]));
        }
        if (K3ST && !UPD && p.residual) {                
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            uint32_t rz[4];
            ldsm_x4(rz, sZ_u + (uint32_t)(b0 >> 1) * (uint32_t)CHB + swz128((uint32_t)(rho0 + lrow), (uint32_t)(((2 * h + kb) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
            zdep ^= rz[0] ^ rz[3];
#pragma unroll
            for (int r = 0; r < 4; ++r) fr[kb][r] = math::residual_bf16x2(rz[r], fr[kb][r]);
          }
        }
        stsm_x4(stg_u + swz128((uint32_t)lrow, (uint32_t)((4 * h + (mat >> 1)) * 16)), fr[0][0], fr[0][1], fr[0][2], fr[0][3]);
        stsm_x4(stg_u + swz128((uint32_t)lrow, (uint32_t)((4 * h + 2 + (mat >> 1)) * 16)), fr[1][0], fr[1][1], fr[1][2], fr[1][3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float oA0 = math::round_bf16(math::gate(accG[4 * j + 0], accP[4 * j + 0])), oA1 = math::round_bf16(math::gate(accG[4 * j + 1], accP[4 * j + 1]));
          const float oB0 = math::round_bf16(math::gate(accG[4 * j + 2], accP[4 * j + 2])), oB1 = math::round_bf16(math::gate(accG[4 * j + 3], accP[4 * j + 3]));
          const uint32_t gi = (uint32_t)(8 * h + 2 * j + (q2 >> 2)), cb = (uint32_t)((q2 & 3) * 4);
          sts64f(stg_u + (uint32_t)gq * 256u + ((gi ^ ((uint32_t)gq & 7u)) * 16u) + cb, oA0, oA1);
          sts64f(stg_u + (uint32_t)(gq + 8) * 256u + ((gi ^ ((uint32_t)(gq + 8) & 7u)) * 16u) + cb, oB0, oB1);
        }
      }
    };
    
    
    auto vector_pass = [&](int b0) {
      __syncwarp();
#ifdef TMN_DEV_NOVEC
      if (lane == 99 && b0 == 12345) sts32(stg_u, 0u);
      return;
#endif
      uint32_t dep = 0;
#pragma unroll
      for (int it = 0; it < NGR; ++it) {
        const int row = (STG32 ? (lane >> 4) : (lane >> 3)) + RSTEP * it, cg = cgl;   
        const uint4 ov = STG32 ? lds128(stg_u + (uint32_t)row * 256u + (((uint32_t)cg ^ ((uint32_t)row & 7u)) * 16u)) : lds128(stg_u + swz128((uint32_t)row, (uint32_t)(16 * cg)));
        if (RESG) {                                      
          if (it < nvalid) {
            const size_t boff = it * GSTRIDE + (size_t)(BN * b0 * OSZ);
            uint4 z0 = make_uint4(0u, 0u, 0u, 0u), z1 = z0;
            if (!UPD && p.residual) { z0 = ldg128(zrow + boff); z1 = ldg128(zrow + boff + 16); }
            uint4 w0, w1;
            w0.x = __float_as_uint(math::residual_f32(__uint_as_float(z0.x), bf16lo(ov.x))); w0.y = __float_as_uint(math::residual_f32(__uint_as_float(z0.y), bf16hi(ov.x)));
            w0.z = __float_as_uint(math::residual_f32(__uint_as_float(z0.z), bf16lo(ov.y))); w0.w = __float_as_uint(math::residual_f32(__uint_as_float(z0.w), bf16hi(ov.y)));
            w1.x = __float_as_uint(math::residual_f32(__uint_as_float(z1.x), bf16lo(ov.z))); w1.y = __float_as_uint(math::residual_f32(__uint_as_float(z1.y), bf16hi(ov.z)));
            w1.z = __float_as_uint(math::residual_f32(__uint_as_float(z1.z), bf16lo(ov.w))); w1.w = __float_as_uint(math::residual_f32(__uint_as_float(z1.w), bf16hi(ov.w)));
            stg128(orow + boff, w0); stg128(orow + boff + 16, w1);
          }
          continue;
        }
        uint4 zr = make_uint4(0u, 0u, 0u, 0u);
        if (!UPD && !NORES && p.residual) {                        
          const uint32_t trow = (uint32_t)(tok0 + rl + RSTEP * it);
          zr = ZF32 ? lds128(sZ_u + (uint32_t)(b0 + (cg >> 3)) * (uint32_t)CHB + swz128(trow, (uint32_t)(16 * (cg & 7))))
                    : lds128(sZ_u + (uint32_t)(b0 >> 1) * (uint32_t)CHB + swz128(trow, (uint32_t)(16 * cg)));
          dep ^= zr.x ^ zr.w;
        }
        if (it < nvalid) {
          uint4 w4;
          if (!STG32) {                                   
            w4.x = math::residual_bf16x2(zr.x, ov.x); w4.y = math::residual_bf16x2(zr.y, ov.y);
            w4.z = math::residual_bf16x2(zr.z, ov.z); w4.w = math::residual_bf16x2(zr.w, ov.w);
          } else {                                        
            w4.x = __float_as_uint(math::residual_f32(__uint_as_float(zr.x), __uint_as_float(ov.x)));
            w4.y = __float_as_uint(math::residual_f32(__uint_as_float(zr.y), __uint_as_float(ov.y)));
            w4.z = __float_as_uint(math::residual_f32(__uint_as_float(zr.z), __uint_as_float(ov.z)));
            w4.w = __float_as_uint(math::residual_f32(__uint_as_float(zr.w), __uint_as_float(ov.w)));
          }
          stg128(orow + it * GSTRIDE + (size_t)(BN * b0 * OSZ), w4);
        }
      }
      if (!NORES && p.residual && !RESG) {                         
        dep = zero_dep(__reduce_or_sync(0xffffffffu, dep));
        fence_proxy_async();
        if (lane == 0) {
          if (ZF32) { mbar_arrive_dep(barZ_empty + b0, dep); mbar_arrive_dep(barZ_empty + b0 + 1, dep); }
          else mbar_arrive_dep(barZ_empty + (b0 >> 1), dep);
        }
      }
      __syncwarp();                                      
    };
    
    
    auto store_pass = [&](int b0) {
      const uint32_t d = zero_dep(__reduce_or_sync(0xffffffffu, zdep));
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) {
        tma_store_3d(&p.tm_out, sOut + (4 * cw + wiw) * OB, BN * b0, jw + 16 * wiw, iw);
        tma_store_commit();
        if (p.residual) mbar_arrive_dep(barZ_empty + (b0 >> 1), d);
      }
      zdep = 0;
    };
    auto out_pass = [&](int b0) { if (K3ST) store_pass(b0); else vector_pass(b0); };
    auto slice_ready = [&]() { if (K3ST) { if (lane == 0) tma_store_wait_read<0>(); __syncwarp(); } };   
    if (G::NACC == 1) {
#pragma unroll 1
      for (int P = 0; P < NB / 2; ++P) {                 
        const int pq = SPLITN ? (P >> 1) * 2 : 2 * P;    
        if (SPLITN && (P & 1) != cw) {
          if (!G::W_RESIDENT) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {                
              const uint32_t sq = ((uint32_t)t_local * NB + (uint32_t)(2 * P + (u >> 1))) * 2u + (uint32_t)(u & 1);
              mbar_wait(barW_full + slot_of(sq), phase_of(sq));
            }
            __syncwarp();
            if (lane == 0) {
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                const uint32_t sq = ((uint32_t)t_local * NB + (uint32_t)(2 * P + (u >> 1))) * 2u + (uint32_t)(u & 1);
                mbar_arrive(barW_empty + slot_of(sq));
              }
            }
          }
          continue;
        }
        PF(9);
        const int b0c = blk_of(pq);
        issue(accP0, accG0, pq); wgmma_wait<0>(); PF(10); release(pq); slice_ready(); stage(accP0, accG0, 0, b0c); PF(11);   
        issue(accP0, accG0, pq + 1); wgmma_wait<0>(); PF(10); release(pq + 1); stage(accP0, accG0, 1, b0c); PF(11);
        out_pass(b0c); PF(9);                          
      }
      (void)accP1; (void)accG1;
    } else {                                             
      issue(accP0, accG0, 0); PF(9);
#pragma unroll 1
      for (int pq = 0; pq < NBW; pq += 2) {
        const int b0c = blk_of(pq);
        issue(accP1, accG1, pq + 1);
        wgmma_wait<2>(); PF(10); release(pq); slice_ready(); stage(accP0, accG0, 0, b0c); PF(11);
        if (pq + 2 < NBW) { issue(accP0, accG0, pq + 2); wgmma_wait<2>(); } else { wgmma_wait<0>(); }
        PF(10); release(pq + 1); stage(accP1, accG1, 1, b0c); PF(11);
        out_pass(b0c); PF(9);
      }
    }
  }
  if (K3ST && lane == 0) tma_store_wait_all();          
#ifdef TMN_DEV_PROF
  if (lane == 0 && p.prof) { for (int i = 0; i < 12; ++i) atomicAdd(p.prof + i, pf[i]); atomicAdd(p.prof + 12, 1ull); }
#endif
}

}  
}  
