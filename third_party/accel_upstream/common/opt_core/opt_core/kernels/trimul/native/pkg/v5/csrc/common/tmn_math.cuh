



















#pragma once
#include <cuda_bf16.h>
#include <cstdint>

#ifndef TMN_MATH_DEVI
#define TMN_MATH_DEVI __device__ __forceinline__
#endif

namespace tmn {
namespace math {

enum Cls : int { REF = 0, TX = 1 };


TMN_MATH_DEVI uint32_t pack_bf16_rn(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TMN_MATH_DEVI float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
TMN_MATH_DEVI float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TMN_MATH_DEVI float round_bf16(float v) { return bf16_lo(pack_bf16_rn(v, 0.f)); }


TMN_MATH_DEVI float ex2_approx_ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TMN_MATH_DEVI float rcp_approx_ftz(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TMN_MATH_DEVI float rsqrt_approx_ftz(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TMN_MATH_DEVI float ex2_approx(float x) { float y; asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
TMN_MATH_DEVI float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b)); return y; }




template <int LO, int LEN> struct TreeSum {
  template <int N_> static TMN_MATH_DEVI float run(const float (&v)[N_]) { return __fadd_rn(TreeSum<LO, LEN / 2>::run(v), TreeSum<LO + LEN / 2, LEN - LEN / 2>::run(v)); }
};
template <int LO> struct TreeSum<LO, 1> {
  template <int N_> static TMN_MATH_DEVI float run(const float (&v)[N_]) { return v[LO]; }
};
template <int N_>
TMN_MATH_DEVI float tree_sum(const float (&v)[N_]) { return TreeSum<0, N_>::run(v); }   



TMN_MATH_DEVI float ln_mean(float row_sum, float inv_c) { return __fmul_rn(row_sum, inv_c); }
template <int CLS = REF>
TMN_MATH_DEVI float ln_rstd(float centred_sq_sum, float inv_c, float eps) {
  const float v = __fadd_rn(__fmul_rn(centred_sq_sum, inv_c), eps);
  return CLS == TX ? rsqrtf(v) : rsqrt_approx_ftz(v);
}

TMN_MATH_DEVI float ln_sq(float x, float mean) { const float d = __fsub_rn(x, mean); return __fmul_rn(d, d); }
TMN_MATH_DEVI float ln_sq_acc(float acc, float x, float mean) { const float d = __fsub_rn(x, mean); return __fmaf_rn(d, d, acc); }

TMN_MATH_DEVI float ln_affine(float x, float mean, float rstd, float gamma, float beta) {
  return __fmaf_rn(__fmul_rn(__fsub_rn(x, mean), rstd), gamma, beta);
}

TMN_MATH_DEVI float ln_affine_tx(float x, float rstd, float mean_rstd, float gamma, float beta) {
  return fmaf(x, rstd * gamma, fmaf(-mean_rstd, gamma, beta));
}


TMN_MATH_DEVI float sigmoid(float g) { return rcp_approx_ftz(__fadd_rn(1.f, ex2_approx_ftz(__fmul_rn(-1.4426950408889634f, g)))); }
TMN_MATH_DEVI float sigmoid_div(float g) { return div_full(1.f, __fadd_rn(1.f, ex2_approx(__fmul_rn(-g, 1.4426950408889634f)))); }

TMN_MATH_DEVI float gate(float g, float p) { return __fmul_rn(sigmoid(g), p); }
TMN_MATH_DEVI float gate(float g, float p, float m) { return __fmul_rn(__fmul_rn(sigmoid(g), p), m); }



TMN_MATH_DEVI uint32_t residual_bf16x2(uint32_t z2, uint32_t o2) {
  return pack_bf16_rn(__fadd_rn(bf16_lo(z2), bf16_lo(o2)), __fadd_rn(bf16_hi(z2), bf16_hi(o2)));
}

TMN_MATH_DEVI float residual_f32(float z, float o_rounded) { return __fadd_rn(z, o_rounded); }

}  
}  
