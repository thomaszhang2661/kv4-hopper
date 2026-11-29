// 11-23: per-instruction throughput / latency on the GPU, and read-only vs copy bandwidth (user review of v2:
// "split the issue budget by pipe"; "a device copy is not a ceiling for a read-only kernel").
// Standalone (no PyTorch): nvcc -O3 -arch=sm_90a -o pipe_microbench bench/pipe_microbench.cu
// Output: CSV lines on stdout, prefixed "RESULT,".
//   RESULT,tput,<op>,<thread instr per SM per ns>,<per SM per clock at the measured SM clock>
//   RESULT,lat,<op>,<cycles per dependent instruction>
//   RESULT,bw,<kind>,<GB/s>,<fraction of 4.8 TB/s>
// Check the SASS (cuobjdump -sass) that each kernel's loop is the intended opcode: the job script greps it.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

constexpr int ITERS = 4096;   // loop trips
constexpr int UNR = 16;       // instructions per chain per trip
constexpr int CH = 4;         // independent chains per thread (throughput kernels)

// One step of each op on register x (b32), with helpers a, b.
#define OP_LOP3(x, a, b)  asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(x) : "r"(a), "r"(b))
#define OP_PRMT(x, a, b)  asm volatile("prmt.b32 %0, %0, %1, 0x5140;" : "+r"(x) : "r"(a))
#define OP_IADD(x, a, b)  asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(a))
#define OP_SHF(x, a, b)   asm volatile("shf.l.wrap.b32 %0, %0, %1, %2;" : "+r"(x) : "r"(a), "r"(b))
#define OP_IMAD(x, a, b)  asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x) : "r"(a), "r"(b))
// float ops: typed temporaries (PTX does not take .u32 registers for .f32 / .f16x2 instructions); the movs are free
#define OP_FFMA(x, a, b)  asm volatile("{ .reg .f32 t, u, v; mov.b32 t, %0; mov.b32 u, %1; mov.b32 v, %2; fma.rn.f32 t, t, u, v; mov.b32 %0, t; }" : "+r"(x) : "r"(a), "r"(b))
#define OP_HMUL2(x, a, b) asm volatile("{ .reg .b32 t, u; mov.b32 t, %0; mov.b32 u, %1; mul.rn.f16x2 t, t, u; mov.b32 %0, t; }" : "+r"(x) : "r"(a))
// E4M3 pair -> f16x2 (the decode's F2FP.F16.E4M3.UNPACK_B); the next input is the low half of the result.
#define OP_F2FP(x, a, b)  asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %0; cvt.rn.f16x2.e4m3x2 %0, lo; }" : "+r"(x))
#define OP_EX2(x, a, b)   asm volatile("{ .reg .f32 t; mov.b32 t, %0; ex2.approx.f32 t, t; mov.b32 %0, t; }" : "+r"(x))

#define TPUT_KERNEL(NAME, OP)                                                                  \
  __global__ void tput_##NAME(uint32_t* out, uint32_t a, uint32_t b, uint32_t seed) {          \
    uint32_t r[CH];                                                                            \
    _Pragma("unroll") for (int c = 0; c < CH; ++c) r[c] = seed ^ (threadIdx.x * 2654435761u + c); \
    for (int i = 0; i < ITERS; ++i) {                                                          \
      _Pragma("unroll") for (int u = 0; u < UNR; ++u) {                                        \
        _Pragma("unroll") for (int c = 0; c < CH; ++c) OP(r[c], a, b);                         \
      }                                                                                        \
    }                                                                                          \
    uint32_t s = 0;                                                                            \
    _Pragma("unroll") for (int c = 0; c < CH; ++c) s ^= r[c];                                  \
    if (s == 0x12345678u) out[blockIdx.x * blockDim.x + threadIdx.x] = s;                      \
  }                                                                                            \
  __global__ void lat_##NAME(uint32_t* out, long long* cyc, uint32_t a, uint32_t b, uint32_t seed) { \
    uint32_t x = seed ^ threadIdx.x;                                                           \
    long long t0 = clock64();                                                                  \
    for (int i = 0; i < ITERS; ++i) {                                                          \
      _Pragma("unroll") for (int u = 0; u < UNR; ++u) OP(x, a, b);                             \
    }                                                                                          \
    long long t1 = clock64();                                                                  \
    if (threadIdx.x == 0) cyc[0] = t1 - t0;                                                    \
    if (x == 0x12345678u) out[threadIdx.x] = x;                                                \
  }

TPUT_KERNEL(lop3, OP_LOP3)
TPUT_KERNEL(prmt, OP_PRMT)
TPUT_KERNEL(iadd, OP_IADD)
TPUT_KERNEL(shf, OP_SHF)
TPUT_KERNEL(imad, OP_IMAD)
TPUT_KERNEL(ffma, OP_FFMA)
TPUT_KERNEL(hmul2, OP_HMUL2)
TPUT_KERNEL(f2fp, OP_F2FP)
TPUT_KERNEL(ex2, OP_EX2)

// Read-only bandwidth: 128-bit loads, grid-stride, XOR-reduce so the loads cannot be removed.
__global__ void read_only(const uint4* __restrict__ p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = __ldg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;
}

typedef void (*TK)(uint32_t*, uint32_t, uint32_t, uint32_t);
typedef void (*LK)(uint32_t*, long long*, uint32_t, uint32_t, uint32_t);

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int sms = prop.multiProcessorCount;
  int clk_khz = 0;
  CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  printf("device %s, %d SMs, max SM clock %.3f GHz\n", prop.name, sms, clk_khz / 1e6);
  uint32_t* out; long long* cyc;
  CK(cudaMalloc(&out, 1 << 26)); CK(cudaMalloc(&cyc, 64));
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  const uint32_t A = 0x3c003c01u, B = 0x00010003u;  // f16x2 ~1.0 pairs / small ints

  const char* names[] = {"LOP3", "PRMT", "IADD3", "SHF", "IMAD", "FFMA", "HMUL2", "F2FP_E4M3", "MUFU_EX2"};
  TK tk[] = {tput_lop3, tput_prmt, tput_iadd, tput_shf, tput_imad, tput_ffma, tput_hmul2, tput_f2fp, tput_ex2};
  LK lk[] = {lat_lop3, lat_prmt, lat_iadd, lat_shf, lat_imad, lat_ffma, lat_hmul2, lat_f2fp, lat_ex2};
  const int threads = 256, blocks = sms * 8;  // 2048 threads per SM (full occupancy)
  for (int k = 0; k < 9; ++k) {
    tk[k]<<<blocks, threads>>>(out, A, B, 1u);  // warm-up
    CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int rep = 0; rep < 7; ++rep) {
      cudaEventRecord(e0);
      tk[k]<<<blocks, threads>>>(out, A, B, (uint32_t)rep + 2);
      cudaEventRecord(e1);
      CK(cudaEventSynchronize(e1));
      float t; cudaEventElapsedTime(&t, e0, e1); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    double t = ms[ms.size() / 2] * 1e-3;  // s
    double instr = (double)blocks * threads * ITERS * UNR * CH;  // thread instructions of the op (loop body)
    double per_sm_ns = instr / sms / (t * 1e9);
    // cycles: one warp's dependent chain gives cycles per instruction (latency)
    lk[k]<<<1, 32>>>(out, cyc, A, B, 3u);
    CK(cudaDeviceSynchronize());
    long long c; CK(cudaMemcpy(&c, cyc, sizeof(c), cudaMemcpyDeviceToHost));
    double lat = (double)c / ((double)ITERS * UNR);
    printf("RESULT,tput,%s,%.2f,%.1f\n", names[k], per_sm_ns, per_sm_ns / (clk_khz / 1e6));
    printf("RESULT,lat,%s,%.2f\n", names[k], lat);
  }

  // Bandwidth: 8 GB read-only (>> 60 MB L2), and a 4 GB device-to-device copy.
  size_t bytes = (size_t)8 << 30;
  uint4* p; CK(cudaMalloc(&p, bytes)); CK(cudaMemset(p, 1, bytes));
  size_t n = bytes / sizeof(uint4);
  for (int g : {sms * 4, sms * 8, sms * 16, sms * 32}) {
    read_only<<<g, 512>>>(p, n, out); CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int rep = 0; rep < 9; ++rep) {
      cudaEventRecord(e0); read_only<<<g, 512>>>(p, n, out); cudaEventRecord(e1);
      CK(cudaEventSynchronize(e1)); float t; cudaEventElapsedTime(&t, e0, e1); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    double gbs = bytes / (ms[ms.size() / 2] * 1e-3) / 1e9;
    printf("RESULT,bw,read_only_grid%d,%.0f,%.3f\n", g, gbs, gbs / 4800.0);
  }
  {
    size_t half = bytes / 2;
    char* src = (char*)p; char* dst = (char*)p + half;
    CK(cudaMemcpy(dst, src, half, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int rep = 0; rep < 9; ++rep) {
      cudaEventRecord(e0); cudaMemcpyAsync(dst, src, half, cudaMemcpyDeviceToDevice); cudaEventRecord(e1);
      CK(cudaEventSynchronize(e1)); float t; cudaEventElapsedTime(&t, e0, e1); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    double s = ms[ms.size() / 2] * 1e-3;
    printf("RESULT,bw,copy_read_bytes,%.0f,%.3f\n", half / s / 1e9, half / s / 1e9 / 4800.0);
    printf("RESULT,bw,copy_read_plus_write,%.0f,%.3f\n", 2 * half / s / 1e9, 2 * half / s / 1e9 / 4800.0);
  }
  return 0;
}
