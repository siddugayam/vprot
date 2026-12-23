// Native AMD ROCm / HIP port of omm-relax GPU force-field evaluation.
// Wavefront-size-agnostic (CDNA wave64 gfx908/90a/942 & RDNA wave32 gfx1100),
// zero NVIDIA PTX, zero warpSize == 32 assumptions.
#pragma once

#include "hip_compat.hpp"
#include "relax.h"

#include <cstdlib>
#include <cstring>

namespace omm_relax {

#define RCK(x)                                                                 \
    do {                                                                       \
        hipError_t e_ = (x);                                                   \
        if (e_ != hipSuccess)                                                  \
            fail(std::string("HIP: ") + hipGetErrorString(e_) + " at " #x);    \
    } while (0)

constexpr int EXW = 128;        // exclusion mask window: bit d-1 for pair (i, i+d), d=1..128
constexpr int kTileAtoms = 32;  // nonbonded pair tile width (32x32 atoms; sub-wave on wave64, full wave on wave32)

// Prepare per-32-atom-block origins, relative float4 positions, and bounding spheres.
__global__ void rxPrep(int n, const double* __restrict__ x, float4* xf, double* org, float4* box) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int tile_idx = i / kTileAtoms;
    const int o = tile_idx * kTileAtoms;
    float v[3] = {0.f, 0.f, 0.f};
    const bool live = i < n;
    if (live) {
        for (int m = 0; m < 3; m++) v[m] = static_cast<float>(x[3 * i + m] - x[3 * o + m]);
        xf[i] = make_float4(v[0], v[1], v[2], 0.f);
    }
    if (live && i == o) {
        for (int m = 0; m < 3; m++) org[3 * tile_idx + m] = x[3 * i + m];
    }
    float lo[3], hi[3];
    for (int m = 0; m < 3; m++) lo[m] = hi[m] = live ? v[m] : 0.f;
    for (int k = kTileAtoms >> 1; k > 0; k >>= 1) {
        for (int m = 0; m < 3; m++) {
            lo[m] = fminf(lo[m], __shfl_xor(lo[m], k, kTileAtoms));
            hi[m] = fmaxf(hi[m], __shfl_xor(hi[m], k, kTileAtoms));
        }
    }
    if (live && i == o) {
        box[tile_idx] = make_float4(
            0.5f * (lo[0] + hi[0]),
            0.5f * (lo[1] + hi[1]),
            0.5f * (lo[2] + hi[2]),
            0.5f * sqrtf((hi[0] - lo[0]) * (hi[0] - lo[0]) +
                         (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                         (hi[2] - lo[2]) * (hi[2] - lo[2])));
    }
}

template <class P, bool NEAR, bool FULL>
__device__ __forceinline__ void rxTileLoop(
    const P& p, const typename P::I& pi, const float4& xi,
    const float4 (&sx)[kTileAtoms], const typename P::J (&sj)[kTileAtoms],
    int i, int jb, int n, bool diag,
    float ox, float oy, float oz, int atom_l,
    float& fx, float& fy, float& fz,
    float& ax, float& ay, float& az, double& e) {
    const bool live = i < n;
    float et = 0.f;
    const float4 xo = make_float4(xi.x + ox, xi.y + oy, xi.z + oz, 0.f);
    const int next_l = (atom_l + 1) % kTileAtoms;
    #pragma unroll 4
    for (int s = 0; s < kTileAtoms; s++) {
        const int k = (atom_l + s) % kTileAtoms;
        const int j = jb + k;
        if (FULL || (live && j < n && (!diag || j > i))) {
            const float4 xj = sx[k];
            const float dx = xo.x - xj.x;
            const float dy = xo.y - xj.y;
            const float dz = xo.z - xj.z;
            float ee, g;
            if (p.template pair<NEAR>(pi, sj[k], i, j, dx * dx + dy * dy + dz * dz, ee, g)) {
                et += ee;
                fx = fmaf(g, dx, fx);
                fy = fmaf(g, dy, fy);
                fz = fmaf(g, dz, fz);
                ax = fmaf(-g, dx, ax);
                ay = fmaf(-g, dy, ay);
                az = fmaf(-g, dz, az);
            }
        }
        ax = __shfl(ax, next_l, kTileAtoms);
        ay = __shfl(ay, next_l, kTileAtoms);
        az = __shfl(az, next_l, kTileAtoms);
    }
    e += static_cast<double>(et);
}

template <class P>
__global__ void __launch_bounds__(128) rxTiles(
    int n, int nt, const int4* __restrict__ tiles,
    const float4* __restrict__ xf, const double* __restrict__ org,
    const float4* __restrict__ box, P p, double* f, double* energy) {
    __shared__ float4 sx[4][kTileAtoms];
    __shared__ typename P::J sj[4][kTileAtoms];
    const int tile_w = static_cast<int>(threadIdx.x) / kTileAtoms;
    const int atom_l = static_cast<int>(threadIdx.x) % kTileAtoms;
    const int t = static_cast<int>(blockIdx.x) * 4 + tile_w;
    if (t >= nt) return;

    const int4 T = tiles[t];
    const int I = T.x;
    const int i = I * kTileAtoms + atom_l;
    float4 xi = make_float4(0.f, 0.f, 0.f, 0.f);
    typename P::I pi{};
    if (i < n) {
        xi = xf[i];
        pi = p.i(i);
    }
    float fx = 0.f, fy = 0.f, fz = 0.f;
    double e = 0.0;

    for (int Jt = T.y; Jt < T.y + T.z; Jt++) {
        if (P::cutoff2 > 0.f) {
            const float4 a = box[I], b = box[Jt];
            const float cx = static_cast<float>(org[3 * I] - org[3 * Jt]) + a.x - b.x;
            const float cy = static_cast<float>(org[3 * I + 1] - org[3 * Jt + 1]) + a.y - b.y;
            const float cz = static_cast<float>(org[3 * I + 2] - org[3 * Jt + 2]) + a.z - b.z;
            const float reach = sqrtf(P::cutoff2) + a.w + b.w;
            if (cx * cx + cy * cy + cz * cz > reach * reach) continue;
        }
        const int jl = Jt * kTileAtoms + atom_l;
        // All 32 lanes of tile_w belong to the same wavefront on both wave64 and wave32.
        // Memory fence orders LDS writes/reads without blocking divergent sibling sub-waves.
        __threadfence_block();
        if (jl < n) {
            sx[tile_w][atom_l] = xf[jl];
            sj[tile_w][atom_l] = p.j(jl);
        }
        const float ox = static_cast<float>(org[3 * I] - org[3 * Jt]);
        const float oy = static_cast<float>(org[3 * I + 1] - org[3 * Jt + 1]);
        const float oz = static_cast<float>(org[3 * I + 2] - org[3 * Jt + 2]);
        __threadfence_block();

        float ax = 0.f, ay = 0.f, az = 0.f;
        if ((Jt - I) * kTileAtoms <= EXW + kTileAtoms) {
            rxTileLoop<P, true, false>(p, pi, xi, sx[tile_w], sj[tile_w], i, Jt * kTileAtoms, n,
                                       I == Jt, ox, oy, oz, atom_l, fx, fy, fz, ax, ay, az, e);
        } else if ((Jt + 1) * kTileAtoms <= n) {
            rxTileLoop<P, false, true>(p, pi, xi, sx[tile_w], sj[tile_w], i, Jt * kTileAtoms, n,
                                       false, ox, oy, oz, atom_l, fx, fy, fz, ax, ay, az, e);
        } else {
            rxTileLoop<P, false, false>(p, pi, xi, sx[tile_w], sj[tile_w], i, Jt * kTileAtoms, n,
                                        false, ox, oy, oz, atom_l, fx, fy, fz, ax, ay, az, e);
        }
        if (jl < n) {
            atomicAdd(&f[3 * jl], static_cast<double>(ax));
            atomicAdd(&f[3 * jl + 1], static_cast<double>(ay));
            atomicAdd(&f[3 * jl + 2], static_cast<double>(az));
        }
    }
    if (i < n) {
        atomicAdd(&f[3 * i], static_cast<double>(fx));
        atomicAdd(&f[3 * i + 1], static_cast<double>(fy));
        atomicAdd(&f[3 * i + 2], static_cast<double>(fz));
    }
    for (int o = kTileAtoms >> 1; o > 0; o >>= 1) {
        e += __shfl_xor(e, o, kTileAtoms);
    }
    if (atom_l == 0 && e != 0.0) atomicAdd(energy, e);
}

inline std::vector<int4> tileList(int n, const std::vector<char>* need = nullptr) {
    const int nb = (n + kTileAtoms - 1) / kTileAtoms;
    std::vector<char> nd(nb, need ? 0 : 1);
    if (need) {
        for (int i = 0; i < n; i++) {
            if ((*need)[i]) nd[i / kTileAtoms] = 1;
        }
    }
    long long all = 0;
    for (int a = 0; a < nb; a++) {
        for (int b = a; b < nb; b++) all += nd[a] || nd[b];
    }
    const int ROW = 1 + (all >= 3000) + (all >= 20000);
    std::vector<int4> t;
    for (int a = 0; a < nb; a++) {
        int first = -1, cnt = 0;
        for (int b = a; b < nb; b++) {
            if (!(nd[a] || nd[b])) {
                if (cnt) t.push_back(make_int4(a, first, cnt, 0));
                cnt = 0;
                continue;
            }
            if (!cnt) first = b;
            cnt++;
            if (cnt == ROW) {
                t.push_back(make_int4(a, first, cnt, 0));
                cnt = 0;
            }
        }
        if (cnt) t.push_back(make_int4(a, first, cnt, 0));
    }
    return t;
}

struct AmberPair {
    static constexpr float cutoff2 = 0.f;
    const float4* qse;
    const ulonglong2* exm;
    struct I { float4 p; ulonglong2 m; };
    using J = float4;
    __device__ I i(int a) const { return {qse[a], exm[a]}; }
    __device__ J j(int a) const { return qse[a]; }
    template <bool NEAR>
    __device__ bool pair(const I& a, const J& b, int i, int j, float r2, float& e, float& g) const {
        const int d = j - i;
        if (a.p.w != 0.f && a.p.w == b.w) return false;
        if (NEAR && d <= EXW) {
            const unsigned long long w = d <= 64 ? a.m.x : a.m.y;
            if ((w >> ((d - 1) & 63)) & 1ull) return false;
        }
        const float ir = rsqrtf(r2);
        const float ir2 = ir * ir;
        const float sg = a.p.y + b.y;
        const float ep4 = a.p.z * b.z;
        const float s2 = sg * sg * ir2;
        const float s6 = s2 * s2 * s2;
        const float qq = a.p.x * b.x * ir;
        e = fmaf(ep4, fmaf(s6, s6, -s6), qq);
        g = fmaf(6.f * ep4, s6 * fmaf(2.f, s6, -1.f), qq) * ir2;
        return true;
    }
};

__device__ __forceinline__ void rxPair(const double* x, int i, int j, double qq, double sg,
                                       double ep, double sign, double* f, double& e) {
    double d[3];
    for (int m = 0; m < 3; m++) d[m] = x[3 * i + m] - x[3 * j + m];
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const double ir2 = 1.0 / r2;
    const double ir = sqrt(ir2);
    const double s2 = sg * sg * ir2;
    const double s6 = s2 * s2 * s2;
    e += sign * (138.935456 * qq * ir + 4.0 * ep * (s6 * s6 - s6));
    const double g = sign * (138.935456 * qq * ir + 24.0 * ep * (2.0 * s6 * s6 - s6)) * ir2;
    for (int m = 0; m < 3; m++) {
        atomicAdd(&f[3 * i + m], g * d[m]);
        atomicAdd(&f[3 * j + m], -g * d[m]);
    }
}

struct DPair { int i, j; double qq, sig, eps, sign; };
__device__ __forceinline__ double termPair(int k, const DPair* p, const double* x, double* f) {
    double e = 0.0;
    rxPair(x, p[k].i, p[k].j, p[k].qq, p[k].sig, p[k].eps, p[k].sign, f, e);
    return e;
}

__device__ __forceinline__ double termBond(int k, const Bond* b, const double* x, double* f) {
    const Bond B = b[k];
    double d[3];
    for (int m = 0; m < 3; m++) d[m] = x[3 * B.i + m] - x[3 * B.j + m];
    const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double dr = r - B.r0;
    const double e = 0.5 * B.k * dr * dr;
    const double g = B.k * dr / r;
    for (int m = 0; m < 3; m++) {
        atomicAdd(&f[3 * B.i + m], -g * d[m]);
        atomicAdd(&f[3 * B.j + m], g * d[m]);
    }
    return e;
}

__device__ __forceinline__ double termAngle(int k, const Angle* a, const double* x, double* f) {
    const Angle A = a[k];
    double u[3], v[3];
    for (int m = 0; m < 3; m++) {
        u[m] = x[3 * A.i + m] - x[3 * A.j + m];
        v[m] = x[3 * A.l + m] - x[3 * A.j + m];
    }
    const double ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    double c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv);
    c = fmax(-1.0, fmin(1.0, c));
    const double dth = acos(c) - A.th0;
    const double s = fmax(1e-12, sqrt(1.0 - c * c));
    const double g = -A.k * dth / s;
    const double e = 0.5 * A.k * dth * dth;
    for (int m = 0; m < 3; m++) {
        const double dci = (v[m] / (ru * rv) - c * u[m] / (ru * ru));
        const double dcl = (u[m] / (ru * rv) - c * v[m] / (rv * rv));
        atomicAdd(&f[3 * A.i + m], -g * dci);
        atomicAdd(&f[3 * A.l + m], -g * dcl);
        atomicAdd(&f[3 * A.j + m], g * (dci + dcl));
    }
    return e;
}

__device__ __forceinline__ double termTorsion(int k, const Torsion* t, const double* x, double* f) {
    const Torsion T = t[k];
    double rij[3], rkj[3], rkl[3];
    for (int q = 0; q < 3; q++) {
        rij[q] = x[3 * T.i + q] - x[3 * T.j + q];
        rkj[q] = x[3 * T.l + q] - x[3 * T.j + q];
        rkl[q] = x[3 * T.l + q] - x[3 * T.m + q];
    }
    const double mv[3] = {rij[1] * rkj[2] - rij[2] * rkj[1],
                          rij[2] * rkj[0] - rij[0] * rkj[2],
                          rij[0] * rkj[1] - rij[1] * rkj[0]};
    const double nv[3] = {rkj[1] * rkl[2] - rkj[2] * rkl[1],
                          rkj[2] * rkl[0] - rkj[0] * rkl[2],
                          rkj[0] * rkl[1] - rkj[1] * rkl[0]};
    const double m2 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2];
    const double n2 = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
    const double rkjn = sqrt(rkj[0] * rkj[0] + rkj[1] * rkj[1] + rkj[2] * rkj[2]);
    double c = (mv[0] * nv[0] + mv[1] * nv[1] + mv[2] * nv[2]) / sqrt(m2 * n2);
    c = fmax(-1.0, fmin(1.0, c));
    const double phi = ((rij[0] * nv[0] + rij[1] * nv[1] + rij[2] * nv[2]) < 0.0 ? -1.0 : 1.0) * acos(c);
    const double e = T.k * (1.0 + cos(T.per * phi - T.phase));
    const double dV = -T.k * T.per * sin(T.per * phi - T.phase);
    const double p_ = (rij[0] * rkj[0] + rij[1] * rkj[1] + rij[2] * rkj[2]) / (rkjn * rkjn);
    const double q_ = (rkl[0] * rkj[0] + rkl[1] * rkj[1] + rkl[2] * rkj[2]) / (rkjn * rkjn);
    for (int q = 0; q < 3; q++) {
        const double fi = -dV * rkjn / m2 * mv[q];
        const double fl = dV * rkjn / n2 * nv[q];
        atomicAdd(&f[3 * T.i + q], fi);
        atomicAdd(&f[3 * T.m + q], fl);
        atomicAdd(&f[3 * T.j + q], -fi + p_ * fi - q_ * fl);
        atomicAdd(&f[3 * T.l + q], -fl - p_ * fi + q_ * fl);
    }
    return e;
}

struct DSpring { int i, j; double d, k; double x0[3]; };
__device__ __forceinline__ double termSpring(int k, const DSpring* s, const double* x, double* f) {
    const DSpring S = s[k];
    if (S.j < 0) {
        double d[3];
        for (int m = 0; m < 3; m++) d[m] = x[3 * S.i + m] - S.x0[m];
        const double e = 0.5 * S.k * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int m = 0; m < 3; m++) atomicAdd(&f[3 * S.i + m], -S.k * d[m]);
        return e;
    } else {
        double d[3];
        for (int m = 0; m < 3; m++) d[m] = x[3 * S.j + m] - x[3 * S.i + m];
        const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const double dr = r - S.d;
        const double e = 0.5 * S.k * dr * dr;
        for (int m = 0; m < 3; m++) {
            atomicAdd(&f[3 * S.i + m], S.k * dr * d[m] / r);
            atomicAdd(&f[3 * S.j + m], -S.k * dr * d[m] / r);
        }
        return e;
    }
}

struct Terms {
    const DPair* p;
    const Bond* b;
    const Angle* a;
    const Torsion* t;
    const DSpring* s;
    const DSpring* c;
    int np, nb, na, nt, ns, nc;
    int total() const { return np + nb + na + nt + ns + nc; }
};

__global__ void rxTerms(Terms T, const double* x, double* f, double* energy) {
    int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    double e = 0.0;
    if (k < T.np) e = termPair(k, T.p, x, f);
    else { k -= T.np;
    if (k < T.nb) e = termBond(k, T.b, x, f);
    else { k -= T.nb;
    if (k < T.na) e = termAngle(k, T.a, x, f);
    else { k -= T.na;
    if (k < T.nt) e = termTorsion(k, T.t, x, f);
    else { k -= T.nt;
    if (k < T.ns) e = termSpring(k, T.s, x, f);
    else { k -= T.ns;
    if (k < T.nc) e = termSpring(k, T.c, x, f); } } } } }

    for (int o = warpSize >> 1; o > 0; o >>= 1) {
        e += __shfl_xor(e, o);
    }
    if ((static_cast<int>(threadIdx.x) & (warpSize - 1)) == 0 && e != 0.0) {
        atomicAdd(energy, e);
    }
}

inline bool relax_use_graphs() {
    static const bool enabled = []() {
        const char* env = std::getenv("VPROT_RELAX_NO_GRAPH");
        return !(env && env[0] == '1');
    }();
    return enabled;
}

struct GpuEval {
    int n = 0;
    double *x = nullptr, *f = nullptr, *energy = nullptr;
    double *hx = nullptr, *hf = nullptr, *org = nullptr;
    float4 *xf = nullptr, *box = nullptr;
    hipStream_t st = nullptr;
    hipGraphExec_t graph = nullptr;
    std::vector<void*> owned;
    Terms terms{};
    hipStream_t st2 = nullptr;
    hipEvent_t fork = nullptr, join = nullptr;

    GpuEval() = default;
    GpuEval(const GpuEval&) = delete;
    GpuEval& operator=(const GpuEval&) = delete;

    virtual ~GpuEval() {
        if (graph) (void)hipGraphExecDestroy(graph);
        for (void* p : owned) (void)hipFree(p);
        if (hx) (void)hipHostFree(hx);
        if (fork) (void)hipEventDestroy(fork);
        if (join) (void)hipEventDestroy(join);
        if (st2) (void)hipStreamDestroy(st2);
        if (st) (void)hipStreamDestroy(st);
    }

    template <typename T>
    T* alloc(size_t k) {
        T* d = nullptr;
        RCK(hipMalloc(&d, std::max<size_t>(1, k) * sizeof(T)));
        owned.push_back(d);
        return d;
    }

    void copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
        RCK(hipMemcpyAsync(dst, src, bytes, kind, st));
        RCK(hipStreamSynchronize(st));
    }

    template <typename T>
    T* up(const std::vector<T>& v) {
        T* d = alloc<T>(v.size());
        if (!v.empty()) copy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice);
        return d;
    }

    void init(int atoms) {
        n = atoms;
        RCK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        RCK(hipStreamCreateWithFlags(&st2, hipStreamNonBlocking));
        RCK(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
        RCK(hipEventCreateWithFlags(&join, hipEventDisableTiming));
        x = alloc<double>(3 * n);
        f = alloc<double>(3 * n);
        energy = alloc<double>(1);
        xf = alloc<float4>(n);
        const int ntiles = (n + kTileAtoms - 1) / kTileAtoms;
        org = alloc<double>(3 * ntiles);
        box = alloc<float4>(ntiles);
        RCK(hipHostMalloc(&hx, static_cast<size_t>(6 * n + 1) * sizeof(double), hipHostMallocDefault));
        hf = hx + 3 * n;
    }

    virtual void launchPairs() = 0;

    void launchEval(bool zero = true) {
        if (zero) {
            RCK(hipMemsetAsync(f, 0, static_cast<size_t>(3 * n) * sizeof(double), st));
            RCK(hipMemsetAsync(energy, 0, sizeof(double), st));
        }
        RCK(hipEventRecord(fork, st));
        RCK(hipStreamWaitEvent(st2, fork, 0));
        if (terms.total()) {
            rxTerms<<<(terms.total() + 127) / 128, 128, 0, st2>>>(terms, x, f, energy);
        }
        RCK(hipEventRecord(join, st2));
        rxPrep<<<(n + 127) / 128, 128, 0, st>>>(n, x, xf, org, box);
        launchPairs();
        RCK(hipStreamWaitEvent(st, join, 0));
    }

    double evaluate(const double* in, double* force) {
        std::memcpy(hx, in, static_cast<size_t>(3 * n) * sizeof(double));
        if (relax_use_graphs()) {
            if (!graph) {
                hipGraph_t g = nullptr;
                RCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                RCK(hipMemcpyAsync(x, hx, static_cast<size_t>(3 * n) * sizeof(double), hipMemcpyHostToDevice, st));
                launchEval();
                RCK(hipMemcpyAsync(hf, f, static_cast<size_t>(3 * n) * sizeof(double), hipMemcpyDeviceToHost, st));
                RCK(hipMemcpyAsync(hf + 3 * n, energy, sizeof(double), hipMemcpyDeviceToHost, st));
                RCK(hipStreamEndCapture(st, &g));
                RCK(hipGraphInstantiate(&graph, g, nullptr, nullptr, 0));
                RCK(hipGraphDestroy(g));
            }
            RCK(hipGraphLaunch(graph, st));
            RCK(hipStreamSynchronize(st));
            RCK(hipGetLastError());
        } else {
            RCK(hipMemcpyAsync(x, hx, static_cast<size_t>(3 * n) * sizeof(double), hipMemcpyHostToDevice, st));
            launchEval();
            RCK(hipMemcpyAsync(hf, f, static_cast<size_t>(3 * n) * sizeof(double), hipMemcpyDeviceToHost, st));
            RCK(hipMemcpyAsync(hf + 3 * n, energy, sizeof(double), hipMemcpyDeviceToHost, st));
            RCK(hipStreamSynchronize(st));
            RCK(hipGetLastError());
        }
        std::memcpy(force, hf, static_cast<size_t>(3 * n) * sizeof(double));
        return hf[3 * n];
    }
};

struct GpuSystem : GpuEval {
    AmberPair amber{};
    int4* tiles = nullptr;
    Bond* bonds = nullptr;
    Angle* angles = nullptr;
    Torsion* tors = nullptr;
    DPair* pairs = nullptr;
    DSpring* springs = nullptr;
    DSpring* cons = nullptr;
    int ntl = 0, nb = 0, na = 0, nt = 0, np = 0, ns = 0, nc = 0;
    std::vector<DSpring> hcons;

    void setup(const System& S, const std::vector<char>& restrain,
               const std::vector<double>& x0, double kRestraint) {
        init(S.n);
        std::vector<float4> hqse(n);
        for (int i = 0; i < n; i++) {
            hqse[i] = make_float4(static_cast<float>(S.q[i] * std::sqrt(138.935456)),
                                  static_cast<float>(0.5 * S.sig[i]),
                                  static_cast<float>(std::sqrt(4.0 * S.eps[i])),
                                  0.f);
        }
        std::vector<ulonglong2> hm(n, make_ulonglong2(0, 0));
        std::vector<DPair> hp;
        for (const Angle& a : S.angles) {
            for (int end : {a.i, a.l}) {
                if (S.element[a.j] == "S" && S.element[end] == "S") {
                    hqse[a.i].w = hqse[a.j].w = hqse[a.l].w = 1.f + static_cast<float>(std::min(a.j, end));
                }
            }
        }
        for (const Exception& e : S.exceptions) {
            const int lo = std::min(e.i, e.j), d = std::abs(e.i - e.j);
            if (d <= EXW) {
                if (d <= 64) hm[lo].x |= 1ull << (d - 1);
                else hm[lo].y |= 1ull << (d - 65);
            } else if (hqse[e.i].w == 0.f || hqse[e.i].w != hqse[e.j].w) {
                hp.push_back({e.i, e.j, S.q[e.i] * S.q[e.j],
                              0.5 * (S.sig[e.i] + S.sig[e.j]),
                              std::sqrt(S.eps[e.i] * S.eps[e.j]), -1.0});
            }
            if (e.qq != 0.0 || e.eps != 0.0) {
                hp.push_back({e.i, e.j, e.qq, e.sig, e.eps, 1.0});
            }
        }
        std::vector<DSpring> hsp;
        for (int i = 0; i < n; i++) {
            if (restrain[i]) {
                DSpring s{i, -1, 0.0, kRestraint, {x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]}};
                hsp.push_back(s);
            }
        }
        for (const Constraint& c : S.cons) {
            hcons.push_back({c.i, c.j, c.d, 0.0, {0.0, 0.0, 0.0}});
        }
        amber = {up(hqse), up(hm)};
        const std::vector<int4> tl = tileList(n);
        tiles = up(tl);
        ntl = static_cast<int>(tl.size());
        bonds = up(S.bonds);
        angles = up(S.angles);
        tors = up(S.torsions);
        pairs = up(hp);
        springs = up(hsp);
        cons = up(hcons);
        nb = static_cast<int>(S.bonds.size());
        na = static_cast<int>(S.angles.size());
        nt = static_cast<int>(S.torsions.size());
        np = static_cast<int>(hp.size());
        ns = static_cast<int>(hsp.size());
        nc = static_cast<int>(hcons.size());
        terms = {pairs, bonds, angles, tors, springs, cons, np, nb, na, nt, ns, nc};
    }

    void setConstraintK(double k) {
        for (auto& c : hcons) c.k = k;
        if (nc) copy(cons, hcons.data(), static_cast<size_t>(nc) * sizeof(DSpring), hipMemcpyHostToDevice);
    }

    void launchPairs() override {
        if (ntl) rxTiles<<<(ntl + 3) / 4, 128, 0, st>>>(n, ntl, tiles, xf, org, box, amber, f, energy);
    }
};

struct HydrogenPair {
    static constexpr float cutoff2 = 1.f;
    const char* mobile;
    struct I { char m; };
    struct J { char m; };
    __device__ I i(int a) const { return {mobile[a]}; }
    __device__ J j(int a) const { return {mobile[a]}; }
    template <bool>
    __device__ bool pair(const I& a, const J& b, int, int, float r2, float& e, float& g) const {
        if (!(a.m | b.m) || r2 >= 1.f) return false;
        const float ir2 = 1.f / r2;
        e = 0.01f * ir2 * ir2;
        g = 4.f * e * ir2;
        return true;
    }
};

struct GpuHydrogens : GpuEval {
    HydrogenPair hyd{};
    int4* tiles = nullptr;
    int ntl = 0;

    void setup(const std::vector<char>& mobile, const std::vector<Bond>& b, const std::vector<Angle>& a) {
        init(static_cast<int>(mobile.size()));
        hyd = {up(mobile)};
        const std::vector<int4> tl = tileList(n, &mobile);
        tiles = up(tl);
        ntl = static_cast<int>(tl.size());
        terms = {nullptr, up(b), up(a), nullptr, nullptr, nullptr,
                 0, static_cast<int>(b.size()), static_cast<int>(a.size()), 0, 0, 0};
    }

    void launchPairs() override {
        if (ntl) rxTiles<<<(ntl + 3) / 4, 128, 0, st>>>(n, ntl, tiles, xf, org, box, hyd, f, energy);
    }
};

}  // namespace omm_relax
