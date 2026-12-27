// HQQ axis 1 packs ten groups vertically into each int32. The last
// plane can be padded. Decode only the language projection being used.
typedef unsigned short Half;
__device__ __forceinline__ float read_half(Half bits) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(bits));
    return v;
}
__device__ __forceinline__ Half to_half(float v) {
    Half h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
__device__ __forceinline__ Half weight(const int* q, const Half* zero, const Half* scale,
                                      int i, int plane) {
    int slice = i / plane;
    int code = (q[i - slice*plane] >> (27 - 3*slice)) & 7;
    float centered = read_half(to_half(code - read_half(zero[i/64])));
    return to_half(centered * read_half(scale[i/64]));
}
extern "C" __global__ void unpack(const int* q, const Half* zero, const Half* scale,
                                  Half* out, int count, int plane) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = weight(q,zero,scale,i,plane);
}
// During token generation, fuse unpacking with the matrix-vector product.
// One warp per output row, FP32 accumulation and FP16 output.
extern "C" __global__ void project(const int* q, const Half* zero, const Half* scale,
                                   Half* out, int width, int plane, const Half* x) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    float sum = 0.f;
    for (int j=lane; j<width; j+=32) {
        sum = fmaf(read_half(weight(q,zero,scale,row*width+j,plane)), read_half(x[j]), sum);
    }
    for (int offset=16; offset; offset/=2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) out[row] = to_half(sum);
}
