










































namespace exactln {

struct WD { float mean, sigma2, count; };

__device__ __forceinline__ WD wd_empty() { WD w; w.mean = 0.f; w.sigma2 = 0.f; w.count = 0.f; return w; }


__device__ __forceinline__ WD online(WD w, float val) {
  const float new_count = __fadd_rn(w.count, 1.0f);
  const float delta = __fsub_rn(val, w.mean);
  const float coef = __frcp_rn(new_count);
  const float new_mean = __fmaf_rn(delta, coef, w.mean);
  const float diff = __fsub_rn(val, new_mean);
  WD r;
  r.mean = new_mean;
  r.sigma2 = __fmaf_rn(delta, diff, w.sigma2);
  r.count = new_count;
  return r;
}


__device__ __forceinline__ WD combine(WD b, WD a) {
  WD r;
  const float count = __fadd_rn(a.count, b.count);
  r.count = count;
  if (count > 0.f) {
    const float delta = __fsub_rn(b.mean, a.mean);
    const float coef = __frcp_rn(count);
    const float nB = __fmul_rn(coef, b.count);
    const float nA = __fmul_rn(a.count, coef);
    r.mean = __fmaf_rn(a.mean, nA, __fmul_rn(nB, b.mean));
    const float d2 = __fmul_rn(delta, delta);
    const float t = __fmul_rn(a.count, d2);
    r.sigma2 = __fmaf_rn(nB, t, __fadd_rn(a.sigma2, b.sigma2));
  } else {
    r.mean = 0.f;
    r.sigma2 = 0.f;
  }
  return r;
}

template <int WIDTH>
__device__ __forceinline__ WD shfl_down_wd(WD w, int offset) {
  WD o;
  o.mean = __shfl_down_sync(0xffffffffu, w.mean, offset, WIDTH);
  o.sigma2 = __shfl_down_sync(0xffffffffu, w.sigma2, offset, WIDTH);
  o.count = __shfl_down_sync(0xffffffffu, w.count, offset, WIDTH);
  return o;
}


struct bf16_t { unsigned short u; };
template <typename T> struct Vec4;
template <> struct alignas(16) Vec4<float> { float v[4]; };
template <> struct alignas(8) Vec4<bf16_t> { bf16_t v[4]; };

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(bf16_t x) { return __uint_as_float(((unsigned int)x.u) << 16); }
template <typename T> __device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ bf16_t from_f32<bf16_t>(float x) {
  
  unsigned int u = __float_as_uint(x);
  bf16_t r;
  if ((u & 0x7fffffffu) > 0x7f800000u) { r.u = (unsigned short)((u >> 16) | 0x0040u); return r; }
  const unsigned int lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  r.u = (unsigned short)(u >> 16);
  return r;
}




template <int C, int ROWS_PER_WARP>
struct Geo {
  static_assert(C % 4 == 0 && C >= 4 && C <= 1024, "C must be a multiple of 4 in [4, 1024]");
  static_assert(ROWS_PER_WARP == 1 || (ROWS_PER_WARP == 2 && C <= 64), "two rows per warp only for C <= 64");
  static constexpr int NVEC = C / 4;                 
  static constexpr int LANES = 32 / ROWS_PER_WARP;   
  static constexpr int KMAX = (NVEC + 127) / 128;    
  __device__ static __forceinline__ bool has(int w, int k, int vl) { return (32 * w < NVEC) && (ROWS_PER_WARP == 1 || w == 0) && (128 * k + 32 * w + vl < NVEC); }
};


template <typename TPAR, int C, int AFFINE, int RPW>
__device__ __forceinline__ void load_params(const TPAR* __restrict__ G, const TPAR* __restrict__ Bt, int vl,
                                            float (&g)[4][Geo<C, RPW>::KMAX][4], float (&bt)[4][Geo<C, RPW>::KMAX][4]) {
  using GE = Geo<C, RPW>;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
#pragma unroll
    for (int k = 0; k < GE::KMAX; ++k) {
      const int v = 128 * k + 32 * w + vl;
#pragma unroll
      for (int j = 0; j < 4; ++j) { g[w][k][j] = 1.f; bt[w][k][j] = 0.f; }
      if (GE::has(w, k, vl)) {
        if (AFFINE & 1) { Vec4<TPAR> gv = reinterpret_cast<const Vec4<TPAR>*>(G)[v];
#pragma unroll
          for (int j = 0; j < 4; ++j) g[w][k][j] = to_f32(gv.v[j]); }
        if (AFFINE & 2) { Vec4<TPAR> bv = reinterpret_cast<const Vec4<TPAR>*>(Bt)[v];
#pragma unroll
          for (int j = 0; j < 4; ++j) bt[w][k][j] = to_f32(bv.v[j]); }
      }
    }
  }
}


template <typename TIN, int C, int RPW>
__device__ __forceinline__ void load_row(const TIN* __restrict__ xrow, int vl, float (&x)[4][Geo<C, RPW>::KMAX][4]) {
  using GE = Geo<C, RPW>;
  const Vec4<TIN>* xv = reinterpret_cast<const Vec4<TIN>*>(xrow);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
#pragma unroll
    for (int k = 0; k < GE::KMAX; ++k) {
      const int v = 128 * k + 32 * w + vl;
      if (GE::has(w, k, vl)) {
        Vec4<TIN> d = xv[v];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[w][k][j] = to_f32(d.v[j]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) x[w][k][j] = 0.f;
      }
    }
  }
}



template <typename TOUT, int C, int AFFINE, int RPW>
__device__ __forceinline__ void ln_row(const float (&x)[4][Geo<C, RPW>::KMAX][4], const float (&g)[4][Geo<C, RPW>::KMAX][4],
                                       const float (&bt)[4][Geo<C, RPW>::KMAX][4], int vl, int sub, float eps, bool live, TOUT* __restrict__ yrow) {
  using GE = Geo<C, RPW>;
  WD part[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    part[w] = wd_empty();
#pragma unroll
    for (int k = 0; k < GE::KMAX; ++k) {
      if (GE::has(w, k, vl)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) part[w] = online(part[w], x[w][k][j]);
      }
    }
  }
  
  WD R[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (32 * w < GE::NVEC && (RPW == 1 || w == 0)) {
      WD wd = part[w];
      if (RPW == 1) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wd = combine(wd, shfl_down_wd<32>(wd, off));
      } else {
        
        wd = combine(wd, wd_empty());
#pragma unroll
        for (int off = GE::LANES / 2; off > 0; off >>= 1) wd = combine(wd, shfl_down_wd<GE::LANES>(wd, off));
      }
      R[w] = wd;
    } else {
      R[w] = wd_empty();
    }
  }
  
  WD W0 = combine(R[0], R[2]);
  WD W1 = combine(R[1], R[3]);
  W0 = combine(W0, W1);
  
  const int src = (RPW == 1) ? 0 : (sub * GE::LANES);
  const float mean = __shfl_sync(0xffffffffu, W0.mean, src);
  const float sigma2 = __shfl_sync(0xffffffffu, W0.sigma2, src);
  const float var = __fdiv_rn(sigma2, static_cast<float>(C));
  const float rstd = rsqrtf(__fadd_rn(var, eps));
  if (!live) return;
  Vec4<TOUT>* yv = reinterpret_cast<Vec4<TOUT>*>(yrow);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
#pragma unroll
    for (int k = 0; k < GE::KMAX; ++k) {
      const int v = 128 * k + 32 * w + vl;
      if (GE::has(w, k, vl)) {
        Vec4<TOUT> out;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float u = __fmul_rn(rstd, __fsub_rn(x[w][k][j], mean));
          float y;
          if (AFFINE == 3)      y = __fmaf_rn(u, g[w][k][j], bt[w][k][j]);
          else if (AFFINE == 1) y = __fmul_rn(u, g[w][k][j]);
          else if (AFFINE == 2) {
            
            
            if (j == 0) y = __fadd_rn(u, bt[w][k][j]);
            else        y = __fmaf_rn(rstd, __fsub_rn(x[w][k][j], mean), bt[w][k][j]);
          }
          else                  y = u;
          out.v[j] = from_f32<TOUT>(y);
        }
        yv[v] = out;
      }
    }
  }
}


__device__ __forceinline__ long long row_off(long long r, int inner, long long stride_outer, long long stride_inner) {
  const long long o = r / inner, i = r - o * inner;
  return o * stride_outer + i * stride_inner;
}




template <typename TIN, typename TPAR, typename TOUT, int C, int AFFINE, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256) exactln_fwd(const TIN* __restrict__ X, const TPAR* __restrict__ G, const TPAR* __restrict__ Bt,
                                                   TOUT* __restrict__ Y, int rows, int inner, long long stride_outer, long long stride_inner,
                                                   double eps_d, int row_step) {
  using GE = Geo<C, ROWS_PER_WARP>;
  const float eps = static_cast<float>(eps_d);
  const int lane = threadIdx.x & 31;
  const int vl = (ROWS_PER_WARP == 1) ? lane : (lane & (GE::LANES - 1));   
  const int sub = (ROWS_PER_WARP == 1) ? 0 : (lane / GE::LANES);           
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const long long first = ((long long)blockIdx.x * warps_per_block + warp_in_block) * ROWS_PER_WARP + sub;

  float g[4][GE::KMAX][4], bt[4][GE::KMAX][4];
  load_params<TPAR, C, AFFINE, ROWS_PER_WARP>(G, Bt, vl, g, bt);

  
  const long long warp_first = first - sub;                      
  for (long long rw = warp_first; rw < rows; rw += row_step) {
    const long long r_raw = rw + sub;
    const bool live = r_raw < rows;
    const long long r = live ? r_raw : (rows - 1);
    float x[4][GE::KMAX][4];
    load_row<TIN, C, ROWS_PER_WARP>(X + row_off(r, inner, stride_outer, stride_inner), vl, x);
    ln_row<TOUT, C, AFFINE, ROWS_PER_WARP>(x, g, bt, vl, sub, eps, live, Y + r * (long long)C);
  }
}







template <typename TU, typename TLN, int C, int AFFINE, int ROWS_PER_WARP>
__global__ void __launch_bounds__(256) exactln_resid_fwd(const float* __restrict__ Z, const TU* __restrict__ U, const float* __restrict__ G,
                                                         const float* __restrict__ Bt, float* __restrict__ Znew, TLN* __restrict__ L, int rows,
                                                         int u_inner, long long u_so, long long u_si, int l_inner, long long l_so, long long l_si,
                                                         double eps_d, int row_step) {
  using GE = Geo<C, ROWS_PER_WARP>;
  const float eps = static_cast<float>(eps_d);
  const int lane = threadIdx.x & 31;
  const int vl = (ROWS_PER_WARP == 1) ? lane : (lane & (GE::LANES - 1));
  const int sub = (ROWS_PER_WARP == 1) ? 0 : (lane / GE::LANES);
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const long long first = ((long long)blockIdx.x * warps_per_block + warp_in_block) * ROWS_PER_WARP + sub;

  float g[4][GE::KMAX][4], bt[4][GE::KMAX][4];
  load_params<float, C, AFFINE, ROWS_PER_WARP>(G, Bt, vl, g, bt);

  const long long warp_first = first - sub;
  for (long long rw = warp_first; rw < rows; rw += row_step) {
    const long long r_raw = rw + sub;
    const bool live = r_raw < rows;
    const long long r = live ? r_raw : (rows - 1);
    float x[4][GE::KMAX][4], uu[4][GE::KMAX][4];
    load_row<float, C, ROWS_PER_WARP>(Z + r * (long long)C, vl, x);
    load_row<TU, C, ROWS_PER_WARP>(U + row_off(r, u_inner, u_so, u_si), vl, uu);
    Vec4<float>* zv = reinterpret_cast<Vec4<float>*>(Znew + r * (long long)C);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int k = 0; k < GE::KMAX; ++k) {
        if (GE::has(w, k, vl)) {
          Vec4<float> out;
#pragma unroll
          for (int j = 0; j < 4; ++j) { x[w][k][j] = __fadd_rn(x[w][k][j], uu[w][k][j]); out.v[j] = x[w][k][j]; }
          if (live) zv[128 * k + 32 * w + vl] = out;
        }
      }
    }
    ln_row<TLN, C, AFFINE, ROWS_PER_WARP>(x, g, bt, vl, sub, eps, live, L + row_off(r, l_inner, l_so, l_si));
  }
}

}  
