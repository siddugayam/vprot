#pragma once
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Canonical vProt Metal Math & PRNG Device Primitives
// Shared prelude included by common_ops.metal and vProt engine shaders via
// csrc/metal/common/embed_msl.py (pure inline helpers, zero kernel symbols).
// ============================================================================

constant float kVprotTwoPi = 6.28318530717958647692f;
constant float kVprotInvSqrt2 = 0.70710678118654752440f;
constant float kVprotInvSqrt2Pi = 0.39894228040143267794f;
constant float kVprotU32Scale = 2.3283064365386963e-10f;  // 1.0f / 4294967296.0f

// High-precision FP32 erf(x) (<= 1 ULP / 1.19e-7 max abs error across [-inf, +inf])
inline float vprot_erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float y;
    if (ax <= 1.0f) {
        float u = ax * ax;
        float poly = (((((7.882497106e-05f * u - 8.018854991e-04f) * u + 5.189311942e-03f) * u
                         - 2.685432880e-02f) * u + 1.128359746e-01f) * u - 3.761262690e-01f) * u
                     + 1.128379166e+00f;
        y = ax * poly;
    } else if (ax < 4.0f) {
        float t = 1.0f / (1.0f + 0.5f * ax);
        float poly = (((((((1.293291829e-02f * t + 6.853043571e-02f) * t - 3.846460646e-01f) * t
                           + 4.798163199e-01f) * t - 5.379354347e-02f) * t + 3.289463005e-01f) * t
                         + 2.641076755e-01f) * t + 2.843257808e-01f) * t - 1.204025488e-04f;
        y = 1.0f - poly * exp(-ax * ax);
    } else {
        y = 1.0f;
    }
    return sign * y;
}

// Matches torch.nn.GELU(approximate='none')
inline float vprot_gelu_exact(float x) {
    return 0.5f * x * (1.0f + vprot_erf_exact(x * kVprotInvSqrt2));
}

// Exact derivative d/dx GELU(x) = Phi(x) + x * phi(x)
inline float vprot_gelu_exact_grad(float x) {
    float cdf = 0.5f * (1.0f + vprot_erf_exact(x * kVprotInvSqrt2));
    float pdf = kVprotInvSqrt2Pi * exp(-0.5f * x * x);
    return cdf + x * pdf;
}

inline float vprot_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float vprot_sigmoid_safe(float x) {
    return (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exp(-x)));
}

inline float vprot_silu(float x) {
    return (x < -88.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

// Canonical 10-round Philox-4x32-10 stateless GPU PRNG (Salmon et al., SC11)
inline uint4 vprot_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = mulhi(kM0, ctr.x);
        uint32_t lo0 = kM0 * ctr.x;
        uint32_t hi1 = mulhi(kM1, ctr.z);
        uint32_t lo1 = kM1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Canonical Box-Muller transform from two uniform uint32 values -> N(0, 1)^2
inline float2 vprot_box_muller(uint32_t u0, uint32_t u1, float min_u = 1e-38f) {
    float a = (float(u0) + 0.5f) * kVprotU32Scale;
    float b = (float(u1) + 0.5f) * kVprotU32Scale;
    float r = sqrt(-2.0f * log(max(a, min_u)));
    float c;
    float s = sincos(kVprotTwoPi * b, c);
    return float2(r * c, r * s);
}

// Canonical SplitMix64 bit-mixer
inline uint64_t vprot_splitmix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
