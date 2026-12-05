








#pragma once
#include "tmn_k3_wide.cuh"   


#define TMN_K1_LB(BI, BJ) __launch_bounds__(128 * ((BI) * (BJ) / 64 + 1), ((BI) * (BJ) == 64 ? 2 : 1))
#define TMN_K1(CZ, CH, ZF, ZC, BI, BJ, NS, SK, M, L, V)                                                                              \
  extern "C" __global__ void TMN_K1_LB(BI, BJ)                                                                                   \
  tmn_k1_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##k##SK##_m##M##_l##L##_v##V(const __grid_constant__ tmn::K1Params p) {     \
    tmn::sm90::k1_body<tmn::K1Cfg<CZ, CH, ZF, BI, BJ, NS, SK>, (M) != 0, L, (V) != 0>(p);                                        \
  }

#define TMN_K1X(CZ, CH, BI, BJ, NS, SK, M)                                                                                           \
  extern "C" __global__ void TMN_K1_LB(BI, BJ)                                                                                   \
  tmn_k1_z##CZ##_h##CH##_f_t##BI##x##BJ##_s##NS##k##SK##_m##M##_l1_v0_x1(const __grid_constant__ tmn::K1Params p) {            \
    tmn::sm90::k1_body<tmn::K1Cfg<CZ, CH, true, BI, BJ, NS, SK>, (M) != 0, 1, false, true>(p);                                    \
  }
#define TMN_MODE_b 0
#define TMN_MODE_f 1
#define TMN_MODE_p 2
#define TMN_MODE_c 3
#define TMN_MODE_g 4
#define TMN_K3(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L)                                                                                    \
  extern "C" __global__ void __launch_bounds__(tmn::NTHREADS, 1)                                                                 \
  tmn_k3_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##a##NA##_l##L(const __grid_constant__ tmn::K3Params p) {                    \
    tmn::sm90::k3_body<tmn::K3Cfg<CZ, CH, TMN_MODE_##ZC, BI, BJ, NS, NA>, L>(p);                                                   \
  }


#define TMN_K3U(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L)                                                                                   \
  extern "C" __global__ void __launch_bounds__(tmn::NTHREADS, 1)                                                                 \
  tmn_k3_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##a##NA##_l##L##_u(const __grid_constant__ tmn::K3Params p) {                \
    tmn::sm90::k3_body<tmn::K3Cfg<CZ, CH, TMN_MODE_##ZC, BI, BJ, NS, NA>, L, true>(p);                                             \
  }

#define TMN_K3W(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L)                                                                                   \
  extern "C" __global__ void __launch_bounds__(tmn::NTHREADS, 1)                                                                 \
  tmn_k3w_z##CZ##_h##CH##_##ZC##_t##BI##x##BJ##_s##NS##a##NA##_l##L(const __grid_constant__ tmn::K3Params p) {                   \
    tmn::sm90::k3w_body<tmn::K3WCfg<CZ, CH, ZF, BI, BJ, NS, NA>, L>(p);                                                            \
  }
#define TMN_K3W_SET_BF16(CZ, CH, BI, BJ, NS, NA)  \
  TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 1) TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 2) TMN_K3W(CZ, CH, false, b, BI, BJ, NS, NA, 3)


#define TMN_K1_SET_BF16(CZ, CH, BI, BJ, NS, SK)  \
  TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 0, 1, 0) TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 1, 1, 0) \
  TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 0, 2, 0) TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 1, 2, 0) \
  TMN_K1(CZ, CH, false, b, BI, BJ, NS, SK, 1, 1, 1)
#define TMN_K1_SET_F32(CZ, CH, BI, BJ, NS, SK)  \
  TMN_K1(CZ, CH, true, f, BI, BJ, NS, SK, 0, 1, 0) TMN_K1(CZ, CH, true, f, BI, BJ, NS, SK, 1, 1, 0)

#define TMN_K3_SET_BF16(CZ, CH, BI, BJ, NS, NA)  \
  TMN_K3(CZ, CH, false, b, BI, BJ, NS, NA, 1) TMN_K3U(CZ, CH, false, b, BI, BJ, NS, NA, 1) TMN_K3(CZ, CH, false, b, BI, BJ, NS, NA, 2) TMN_K3(CZ, CH, false, b, BI, BJ, NS, NA, 3)

#define TMN_K3_SET_F32(CZ, CH, BI, BJ, NS, NA) TMN_K3(CZ, CH, true, f, BI, BJ, NS, NA, 1) TMN_K3(CZ, CH, true, g, BI, BJ, NS, NA, 1)

#define TMN_K3_X(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L) TMN_K3(CZ, CH, ZF, ZC, BI, BJ, NS, NA, L)   
#if defined(TMN_DEV_K3ONLY)
TMN_K3_X(TMN_CZ, TMN_CH, false, b, 2, 64, 4, 1, 1) 
TMN_K3_X(TMN_CZ, TMN_CH, false, b, 2, 64, 4, 2, 1)
#elif TMN_CZ == 256 && TMN_CH == 256
TMN_K1_SET_BF16(256, 256, 2, 64, 8, 2)          
TMN_K1(256, 256, false, b, 2, 64, 8, 2, 0, 4, 0) TMN_K1(256, 256, false, b, 2, 64, 8, 2, 1, 4, 0)   
TMN_K1_SET_BF16(256, 256, 1, 128, 8, 2)
TMN_K1_SET_BF16(256, 256, 2, 64, 4, 4)          
TMN_K1_SET_F32(256, 256, 2, 64, 4, 2)           
TMN_K1X(256, 256, 2, 64, 4, 2, 0) TMN_K1X(256, 256, 2, 64, 4, 2, 1)   
TMN_K3_SET_BF16(256, 256, 2, 64, 4, 1)          
TMN_K3(256, 256, false, b, 2, 64, 4, 1, 4)         
TMN_K3_SET_BF16(256, 256, 1, 128, 4, 1)
TMN_K3_SET_BF16(256, 256, 1, 64, 4, 1)          
TMN_K3_SET_F32(256, 256, 1, 64, 4, 1)           
TMN_K3(256, 256, false, p, 2, 64, 4, 1, 1)         
TMN_K3(256, 256, false, c, 2, 64, 4, 1, 1) TMN_K3(256, 256, false, c, 2, 64, 4, 1, 2)   
#elif TMN_CZ == 128 && TMN_CH == 128
TMN_K1_SET_BF16(128, 128, 2, 64, 8, 2)          
TMN_K1_SET_BF16(128, 128, 1, 128, 8, 2)
TMN_K1_SET_BF16(128, 128, 2, 64, 4, 2)          
TMN_K1(128, 128, false, b, 3, 64, 8, 2, 0, 2, 0) TMN_K1(128, 128, false, b, 3, 64, 8, 2, 1, 2, 0)   
TMN_K1(128, 128, false, b, 6, 32, 8, 2, 0, 2, 0) TMN_K1(128, 128, false, b, 6, 32, 8, 2, 1, 2, 0)
TMN_K1_SET_F32(128, 128, 2, 64, 8, 2)
TMN_K3_SET_BF16(128, 128, 2, 64, 8, 1)          
TMN_K3_SET_BF16(128, 128, 2, 64, 8, 2)          
TMN_K3_SET_BF16(128, 128, 1, 128, 8, 1)
TMN_K3_SET_BF16(128, 128, 2, 64, 4, 1)          
TMN_K3_SET_BF16(128, 128, 1, 64, 8, 1)          
TMN_K3_SET_F32(128, 128, 2, 64, 8, 1)
TMN_K3_SET_F32(128, 128, 1, 64, 8, 1)
#elif TMN_CZ == 64 && TMN_CH == 256
TMN_K1_SET_BF16(64, 256, 2, 64, 16, 1)          
TMN_K1_SET_F32(64, 256, 2, 64, 16, 1)
TMN_K3_SET_BF16(64, 256, 2, 64, 4, 1)
TMN_K3_SET_F32(64, 256, 2, 64, 4, 1)
#elif TMN_CZ == 128 && TMN_CH == 64
TMN_K1_SET_BF16(128, 64, 2, 64, 4, 2)           
TMN_K1_SET_F32(128, 64, 2, 64, 4, 2)
TMN_K3_SET_BF16(128, 64, 2, 64, 4, 1)
TMN_K3(128, 64, false, b, 2, 64, 8, 2, 1)          
TMN_K3_SET_F32(128, 64, 2, 64, 8, 1)
#elif TMN_CZ == 128 && TMN_CH == 256
TMN_K1_SET_BF16(128, 256, 2, 64, 8, 2)
TMN_K1_SET_F32(128, 256, 2, 64, 8, 2)
TMN_K3_SET_BF16(128, 256, 2, 64, 4, 1)
TMN_K3_SET_F32(128, 256, 1, 64, 4, 1)           
#elif TMN_CZ == 256 && TMN_CH == 64
TMN_K1_SET_BF16(256, 64, 2, 64, 8, 2)
TMN_K1_SET_F32(256, 64, 2, 64, 4, 2)
TMN_K3_SET_BF16(256, 64, 2, 64, 4, 1)
TMN_K3(256, 64, false, b, 2, 64, 6, 1, 1)          
TMN_K3_SET_F32(256, 64, 1, 64, 4, 1)
#elif TMN_CZ == 256 && TMN_CH == 128
TMN_K1_SET_BF16(256, 128, 2, 64, 8, 2)
TMN_K1_SET_F32(256, 128, 2, 64, 4, 2)
TMN_K3_SET_BF16(256, 128, 2, 64, 4, 1)
TMN_K3_SET_F32(256, 128, 1, 64, 4, 1)
#elif TMN_CZ == 64 && TMN_CH == 64
TMN_K1_SET_BF16(64, 64, 3, 64, 4, 1)            
TMN_K1_SET_BF16(64, 64, 2, 64, 4, 1)
TMN_K1_SET_BF16(64, 64, 1, 128, 4, 1)
TMN_K1(64, 64, false, b, 1, 192, 4, 1, 0, 2, 0) TMN_K1(64, 64, false, b, 1, 192, 4, 1, 1, 2, 0)   
TMN_K1(64, 64, false, b, 6, 32, 4, 1, 0, 2, 0) TMN_K1(64, 64, false, b, 6, 32, 4, 1, 1, 2, 0)     
TMN_K1_SET_F32(64, 64, 3, 64, 4, 1)
TMN_K1_SET_F32(64, 64, 2, 64, 4, 1)
TMN_K3_SET_BF16(64, 64, 2, 64, 4, 1)            
TMN_K3_SET_BF16(64, 64, 1, 128, 4, 1)
TMN_K3_SET_F32(64, 64, 2, 64, 4, 1)
TMN_K1(64, 64, false, b, 4, 32, 4, 1, 0, 2, 0) TMN_K1(64, 64, false, b, 4, 32, 4, 1, 1, 2, 0)   
TMN_K3(64, 64, false, b, 2, 64, 4, 2, 1) TMN_K3U(64, 64, false, b, 2, 64, 4, 2, 1)          
#elif TMN_CZ == 64 && TMN_CH == 128
TMN_K1_SET_BF16(64, 128, 3, 64, 8, 1)           
TMN_K1_SET_BF16(64, 128, 2, 64, 8, 1)
TMN_K1_SET_BF16(64, 128, 1, 128, 8, 1)
TMN_K1(64, 128, false, b, 1, 192, 8, 1, 0, 2, 0) TMN_K1(64, 128, false, b, 1, 192, 8, 1, 1, 2, 0)   
TMN_K1(64, 128, false, b, 6, 32, 8, 1, 0, 2, 0) TMN_K1(64, 128, false, b, 6, 32, 8, 1, 1, 2, 0)     
TMN_K1_SET_F32(64, 128, 3, 64, 8, 1)
TMN_K1_SET_F32(64, 128, 2, 64, 8, 1)
TMN_K3_SET_BF16(64, 128, 2, 64, 4, 1)           
TMN_K3_SET_BF16(64, 128, 1, 128, 4, 1)
TMN_K3_SET_F32(64, 128, 2, 64, 4, 1)
TMN_K1(64, 128, false, b, 4, 32, 8, 1, 0, 2, 0) TMN_K1(64, 128, false, b, 4, 32, 8, 1, 1, 2, 0)   
TMN_K3(64, 128, false, b, 2, 64, 4, 2, 1) TMN_K3U(64, 128, false, b, 2, 64, 4, 2, 1)         
#elif TMN_CZ == 384 && TMN_CH == 384
TMN_K1_SET_BF16(384, 384, 2, 64, 6, 2)          
TMN_K3W_SET_BF16(384, 384, 1, 64, 4, 1)         
                                                
#elif TMN_CZ == 128 && TMN_CH == 384
TMN_K1_SET_BF16(128, 384, 2, 64, 8, 2)          
TMN_K3W_SET_BF16(128, 384, 2, 64, 4, 1)         
TMN_K3W(128, 384, false, b, 2, 64, 4, 2, 1)
#elif TMN_CZ == 384 && TMN_CH == 128
TMN_K1_SET_BF16(384, 128, 2, 64, 6, 2)
TMN_K3W_SET_BF16(384, 128, 2, 64, 4, 1)         
#elif TMN_CZ == 256 && TMN_CH == 384
TMN_K1_SET_BF16(256, 384, 2, 64, 8, 2)
TMN_K3W_SET_BF16(256, 384, 1, 64, 4, 1)         
#elif TMN_CZ == 384 && TMN_CH == 256
TMN_K1_SET_BF16(384, 256, 2, 64, 6, 2)
TMN_K3W_SET_BF16(384, 256, 1, 64, 4, 1)         
#elif TMN_CZ == 64 && TMN_CH == 384
TMN_K1_SET_BF16(64, 384, 2, 64, 8, 1)           
TMN_K3W_SET_BF16(64, 384, 2, 64, 4, 2)          
TMN_K3W(64, 384, false, b, 2, 64, 4, 1, 1)
#elif TMN_CZ == 384 && TMN_CH == 64
TMN_K1_SET_BF16(384, 64, 2, 64, 6, 2)
TMN_K3W_SET_BF16(384, 64, 2, 64, 4, 1)          
#else
#error "no instantiation list for this (TMN_CZ, TMN_CH)"
#endif


extern "C" __global__ void tmn_info(int* out) {
  if (threadIdx.x != 0) return;
  out[0] = (int)sizeof(tmn::K1Params); out[1] = (int)offsetof(tmn::K1Params, tm_w); out[2] = (int)offsetof(tmn::K1Params, mask); out[3] = (int)offsetof(tmn::K1Params, N); out[4] = (int)offsetof(tmn::K1Params, eps);
  out[5] = (int)sizeof(tmn::K3Params); out[6] = (int)offsetof(tmn::K3Params, zres); out[7] = (int)offsetof(tmn::K3Params, gamma_in); out[8] = (int)offsetof(tmn::K3Params, N); out[9] = (int)offsetof(tmn::K3Params, eps);
}
