// Native AMD ROCm / HIP port of omm-relax GPU L-BFGS minimizer.
// Wavefront-size-agnostic (CDNA wave64 & RDNA wave32), uses two standard kernels
// (lbUpdatePass1 + lbUpdatePass2) inside the HIP graph instead of cooperative grid sync
// for rock-solid hipGraph stability on gfx908/90a/942/1100.
#pragma once

#include "relax_gpu.cuh"
#include "lbfgs/lbfgs.h"

namespace omm_relax {

constexpr int LBT = 256;
constexpr int LBM = 6;
constexpr int LBP = 128;
constexpr int LBQ = 6 + 5 * (LBM - 1);
constexpr int kMaxLbWaves = LBT / 32;  // 8 (covers both wave32=8 and wave64=4)
static_assert(LBT >= LBQ, "lbPartN writes a sum per thread");

struct LbHost {
    int ctl[2];
    double stp;
    double trial[LBP];
    double energy;
    double norm2[2];
    double next[LBP];
    double start[2][LBP];
};

struct LbDev {
    int n3, nb;
    double *x, *g, *xp, *gp, *d, *S, *Y, *ys, *f, *energy;
    double *u1;
    double *sy, *yy;
    const char* mask;
    LbHost* h;
};

template <int N>
__device__ void lbPartN(const double (&v)[N], double* out, int stride) {
    __shared__ double shn[kMaxLbWaves][N];
    const int lane = static_cast<int>(threadIdx.x) & (warpSize - 1);
    const int wid = static_cast<int>(threadIdx.x) / warpSize;
    const int nwarps = LBT / warpSize;
    #pragma unroll
    for (int q = 0; q < N; q++) {
        double a = v[q];
        for (int o = warpSize >> 1; o > 0; o >>= 1) {
            a += __shfl_xor(a, o);
        }
        if (lane == 0) shn[wid][q] = a;
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < N) {
        double t = 0.0;
        for (int w = 0; w < nwarps; w++) t += shn[w][threadIdx.x];
        out[static_cast<size_t>(threadIdx.x) * stride + blockIdx.x] = t;
    }
}

#define LB_FOR(k) for (int k = static_cast<int>(blockIdx.x) * LBT + static_cast<int>(threadIdx.x); k < L.n3; k += L.nb * LBT)

__global__ void lbTrial(LbDev L) {
    __shared__ double s;
    if (threadIdx.x == 0) s = L.h->stp;
    __syncthreads();
    LB_FOR(k) {
        L.x[k] = L.xp[k] + s * L.d[k];
        L.f[k] = 0.0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *L.energy = 0.0;
}

__global__ void lbGrad(LbDev L) {
    double v[1] = {0.0};
    LB_FOR(k) {
        const double gk = (!L.mask || L.mask[k / 3]) ? -L.f[k] : 0.0;
        L.g[k] = gk;
        v[0] += gk * L.d[k];
    }
    lbPartN<1>(v, L.h->trial, LBP);
    if (blockIdx.x == 0 && threadIdx.x == 0) L.h->energy = *L.energy;
}

__global__ void lbStart(LbDev L) {
    double v[2] = {0.0, 0.0};
    LB_FOR(k) {
        L.xp[k] = L.x[k];
        L.gp[k] = L.g[k];
        v[0] += L.x[k] * L.x[k];
        v[1] += L.g[k] * L.g[k];
    }
    lbPartN<2>(v, L.h->start[0], LBP);
}

__global__ void lbScaleNeg(LbDev L, double s) {
    LB_FOR(k) L.d[k] = -s * L.g[k];
}

// Pass 1 of L-BFGS update: store s_e, y_e, update xp/gp, emit per-block dot-product partials into L.u1.
__global__ void __launch_bounds__(LBT) lbUpdatePass1(LbDev L) {
    __shared__ int ctl[2];
    if (threadIdx.x < 2) ctl[threadIdx.x] = L.h->ctl[threadIdx.x];
    __syncthreads();
    const int e = ctl[0], bound = ctl[1], m = LBM;
    int slot[LBM];
    const double* sp[LBM];
    const double* yp[LBM];
    #pragma unroll
    for (int t = 0; t < LBM; t++) {
        slot[t] = ((e - t) % m + m) % m;
        sp[t] = L.S + static_cast<size_t>(slot[t]) * L.n3;
        yp[t] = L.Y + static_cast<size_t>(slot[t]) * L.n3;
    }

    double acc[LBQ];
    #pragma unroll
    for (int q = 0; q < LBQ; q++) acc[q] = 0.0;
    double* se = L.S + static_cast<size_t>(e) * L.n3;
    double* ye = L.Y + static_cast<size_t>(e) * L.n3;
    LB_FOR(k) {
        const double xk = L.x[k], gk = L.g[k];
        const double sk = xk - L.xp[k], yk = gk - L.gp[k];
        se[k] = sk;
        ye[k] = yk;
        L.xp[k] = xk;
        L.gp[k] = gk;
        acc[0] += xk * xk;
        acc[1] += gk * gk;
        acc[2] += yk * sk;
        acc[3] += yk * yk;
        acc[4] += sk * gk;
        acc[5] += yk * gk;
        #pragma unroll
        for (int t = 1; t < LBM; t++) {
            if (t < bound) {
                const double su = sp[t][k], yu = yp[t][k];
                double* a = acc + 6 + 5 * (t - 1);
                a[0] += sk * yu;
                a[1] += su * yk;
                a[2] += yk * yu;
                a[3] += su * gk;
                a[4] += yu * gk;
            }
        }
    }
    lbPartN<LBQ>(acc, L.u1, LBP);
}

// Pass 2 of L-BFGS update: reduce L.u1, run compact two-loop recursion, compute new direction d and g.d.
__global__ void __launch_bounds__(LBT) lbUpdatePass2(LbDev L) {
    __shared__ double sum[LBQ], coef[2 * LBM + 1];
    __shared__ int ctl[2];
    if (threadIdx.x < 2) ctl[threadIdx.x] = L.h->ctl[threadIdx.x];
    __syncthreads();
    const int e = ctl[0], bound = ctl[1], m = LBM;
    int slot[LBM];
    const double* sp[LBM];
    const double* yp[LBM];
    #pragma unroll
    for (int t = 0; t < LBM; t++) {
        slot[t] = ((e - t) % m + m) % m;
        sp[t] = L.S + static_cast<size_t>(slot[t]) * L.n3;
        yp[t] = L.Y + static_cast<size_t>(slot[t]) * L.n3;
    }

    const int w = static_cast<int>(threadIdx.x) / warpSize;
    const int l = static_cast<int>(threadIdx.x) & (warpSize - 1);
    const int nwarps = LBT / warpSize;
    for (int q = w; q < LBQ; q += nwarps) {
        double v = 0.0;
        for (int b = l; b < L.nb; b += warpSize) {
            v += L.u1[static_cast<size_t>(q) * LBP + b];
        }
        for (int o = warpSize >> 1; o > 0; o >>= 1) {
            v += __shfl_xor(v, o);
        }
        if (l == 0) sum[q] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double SY[LBM][LBM], YY[LBM][LBM], sg[LBM], yg[LBM], ys[LBM], al[LBM], c[LBM];
        #pragma unroll
        for (int t = 0; t < LBM; t++) {
            #pragma unroll
            for (int u = 0; u < LBM; u++) {
                const bool on = (t > 0 && u > 0 && t < bound && u < bound);
                SY[t][u] = on ? L.sy[slot[t] * m + slot[u]] : 0.0;
                YY[t][u] = on ? L.yy[slot[t] * m + slot[u]] : 0.0;
            }
        }
        ys[0] = sum[2];
        SY[0][0] = sum[2];
        YY[0][0] = sum[3];
        sg[0] = sum[4];
        yg[0] = sum[5];
        #pragma unroll
        for (int t = 1; t < LBM; t++) {
            const double* a = sum + 6 + 5 * (t - 1);
            const bool on = t < bound;
            SY[0][t] = on ? a[0] : 0.0;
            SY[t][0] = on ? a[1] : 0.0;
            YY[0][t] = YY[t][0] = on ? a[2] : 0.0;
            sg[t] = on ? a[3] : 0.0;
            yg[t] = on ? a[4] : 0.0;
            ys[t] = on ? L.ys[slot[t]] : 1.0;
        }
        #pragma unroll
        for (int t = 0; t < LBM; t++) {
            double v = -sg[t];
            #pragma unroll
            for (int u = 0; u < t; u++) v -= al[u] * SY[t][u];
            al[t] = t < bound ? v / ys[t] : 0.0;
        }
        const double gamma = sum[2] / sum[3];
        #pragma unroll
        for (int t = LBM - 1; t >= 0; t--) {
            double v = -yg[t];
            #pragma unroll
            for (int u = 0; u < LBM; u++) v -= al[u] * YY[t][u];
            v *= gamma;
            #pragma unroll
            for (int u = t + 1; u < LBM; u++) v += c[u] * SY[u][t];
            c[t] = t < bound ? al[t] - v / ys[t] : 0.0;
        }
        #pragma unroll
        for (int t = 0; t < LBM; t++) {
            coef[t] = c[t];
            coef[LBM + t] = -gamma * al[t];
        }
        coef[2 * LBM] = gamma;
        if (blockIdx.x == 0) {
            L.ys[e] = sum[2];
            L.sy[e * m + e] = sum[2];
            L.yy[e * m + e] = sum[3];
            #pragma unroll
            for (int t = 1; t < LBM; t++) {
                if (t < bound) {
                    const int u = slot[t];
                    L.sy[e * m + u] = SY[0][t];
                    L.sy[u * m + e] = SY[t][0];
                    L.yy[e * m + u] = L.yy[u * m + e] = YY[0][t];
                }
            }
            L.h->norm2[0] = sum[0];
            L.h->norm2[1] = sum[1];
        }
    }
    __syncthreads();

    double v[1] = {0.0};
    const double gamma = coef[2 * LBM];
    double cs[LBM], cy[LBM];
    #pragma unroll
    for (int t = 0; t < LBM; t++) {
        cs[t] = coef[t];
        cy[t] = coef[LBM + t];
    }
    LB_FOR(k) {
        const double gk = L.g[k];
        double dk = -gamma * gk;
        #pragma unroll
        for (int t = 0; t < LBM; t++) {
            if (t < bound) dk += cs[t] * sp[t][k] + cy[t] * yp[t][k];
        }
        L.d[k] = dk;
        v[0] += gk * dk;
    }
    lbPartN<1>(v, L.h->next, LBP);
}

struct GpuLbfgs {
    GpuEval& E;
    LbDev L{};
    LbHost* H = nullptr;
    hipGraphExec_t trial = nullptr, update = nullptr;

    GpuLbfgs(GpuEval& e, const char* mask) : E(e) {
        L.n3 = 3 * E.n;
        L.nb = std::max(1, std::min(LBP, (L.n3 + LBT - 1) / LBT));
        L.g = E.alloc<double>(L.n3);
        L.xp = E.alloc<double>(L.n3);
        L.gp = E.alloc<double>(L.n3);
        L.d = E.alloc<double>(L.n3);
        L.S = E.alloc<double>(static_cast<size_t>(LBM) * L.n3);
        L.Y = E.alloc<double>(static_cast<size_t>(LBM) * L.n3);
        L.ys = E.alloc<double>(LBM);
        L.u1 = E.alloc<double>(static_cast<size_t>(LBQ) * LBP);
        L.sy = E.alloc<double>(LBM * LBM);
        L.yy = E.alloc<double>(LBM * LBM);
        L.x = E.x;
        L.f = E.f;
        L.energy = E.energy;
        L.mask = mask;
        RCK(hipHostMalloc(&H, sizeof(LbHost), hipHostMallocMapped | hipHostMallocCoherent));
        RCK(hipHostGetDevicePointer(reinterpret_cast<void**>(&L.h), H, 0));
    }

    ~GpuLbfgs() {
        if (trial) (void)hipGraphExecDestroy(trial);
        if (update) (void)hipGraphExecDestroy(update);
        if (H) (void)hipHostFree(H);
    }

    double hsum(const double* p) const {
        double t = 0.0;
        for (int b = 0; b < L.nb; b++) t += p[b];
        return t;
    }

    template <class F>
    hipGraphExec_t capture(F body) {
        hipGraph_t g = nullptr;
        hipGraphExec_t x = nullptr;
        RCK(hipStreamBeginCapture(E.st, hipStreamCaptureModeThreadLocal));
        body();
        RCK(hipStreamEndCapture(E.st, &g));
        RCK(hipGraphInstantiate(&x, g, nullptr, nullptr, 0));
        RCK(hipGraphDestroy(g));
        return x;
    }

    void trialKernels() {
        lbTrial<<<L.nb, LBT, 0, E.st>>>(L);
        E.launchEval(false);
        lbGrad<<<L.nb, LBT, 0, E.st>>>(L);
    }

    void launch(hipGraphExec_t g) {
        RCK(hipGraphLaunch(g, E.st));
        RCK(hipStreamSynchronize(E.st));
    }

    double runTrial(double step, double& dg) {
        H->stp = step;
        if (relax_use_graphs()) {
            if (!trial) trial = capture([&] { trialKernels(); });
            launch(trial);
        } else {
            trialKernels();
            RCK(hipStreamSynchronize(E.st));
        }
        dg = hsum(H->trial);
        return H->energy;
    }

    double runUpdateTrial(int end, int bound, double& xnorm, double& gnorm, double& dginit, double& dg) {
        H->ctl[0] = end;
        H->ctl[1] = bound;
        H->stp = 1.0;
        if (relax_use_graphs()) {
            if (!update) {
                update = capture([&] {
                    lbUpdatePass1<<<L.nb, LBT, 0, E.st>>>(L);
                    lbUpdatePass2<<<L.nb, LBT, 0, E.st>>>(L);
                    trialKernels();
                });
            }
            launch(update);
        } else {
            lbUpdatePass1<<<L.nb, LBT, 0, E.st>>>(L);
            lbUpdatePass2<<<L.nb, LBT, 0, E.st>>>(L);
            trialKernels();
            RCK(hipStreamSynchronize(E.st));
        }
        xnorm = std::sqrt(H->norm2[0]);
        gnorm = std::sqrt(H->norm2[1]);
        dginit = hsum(H->next);
        dg = hsum(H->trial);
        return H->energy;
    }

    void revert() {
        RCK(hipMemcpyAsync(L.x, L.xp, static_cast<size_t>(L.n3) * sizeof(double), hipMemcpyDeviceToDevice, E.st));
        RCK(hipMemcpyAsync(L.g, L.gp, static_cast<size_t>(L.n3) * sizeof(double), hipMemcpyDeviceToDevice, E.st));
        RCK(hipStreamSynchronize(E.st));
    }

    int run(double epsilon, int maxIterations, int& evaluations) {
        const double ftol = 1e-4, wolfe = 0.9, minStep = 1e-20, maxStep = 1e20;
        const int maxLinesearch = 40;
        RCK(hipMemcpyAsync(L.xp, L.x, static_cast<size_t>(L.n3) * sizeof(double), hipMemcpyDeviceToDevice, E.st));
        RCK(hipMemsetAsync(L.d, 0, static_cast<size_t>(L.n3) * sizeof(double), E.st));
        double dg = 0.0;
        double fx = runTrial(0.0, dg);
        evaluations++;
        lbStart<<<L.nb, LBT, 0, E.st>>>(L);
        RCK(hipStreamSynchronize(E.st));
        RCK(hipGetLastError());
        double xnorm = std::sqrt(hsum(H->start[0]));
        double gnorm = std::sqrt(hsum(H->start[1]));
        if (xnorm < 1.0) xnorm = 1.0;
        if (gnorm / xnorm <= epsilon) return LBFGS_ALREADY_MINIMIZED;
        lbScaleNeg<<<L.nb, LBT, 0, E.st>>>(L, 1.0 / gnorm);
        double dginit = -gnorm, step = 1.0, f1 = 0.0, dg1 = 0.0;
        int k = 1, end = 0;
        bool first = false;
        for (;;) {
            if (dginit > 0.0) {
                if (first) revert();
                else RCK(hipStreamSynchronize(E.st));
                return LBFGSERR_INCREASEGRADIENT;
            }
            if (first) evaluations++;
            const double finit = fx, dgtest = ftol * dginit;
            int count = 0, ls = 0;
            for (;;) {
                if (first) {
                    fx = f1;
                    dg = dg1;
                    first = false;
                } else {
                    fx = runTrial(step, dg);
                    evaluations++;
                }
                count++;
                double width;
                if (fx > finit + step * dgtest) width = 0.5;
                else if (dg < wolfe * dginit) width = 2.1;
                else if (dg > -wolfe * dginit) width = 0.5;
                else { ls = count; break; }
                if (step < minStep) { ls = LBFGSERR_MINIMUMSTEP; break; }
                if (step > maxStep) { ls = LBFGSERR_MAXIMUMSTEP; break; }
                if (maxLinesearch <= count) { ls = LBFGSERR_MAXIMUMLINESEARCH; break; }
                step *= width;
            }
            if (ls < 0) {
                revert();
                return ls;
            }
            const int bound = LBM <= k ? LBM : k;
            f1 = runUpdateTrial(end, bound, xnorm, gnorm, dginit, dg1);
            first = true;
            if (xnorm < 1.0) xnorm = 1.0;
            if (gnorm / xnorm <= epsilon) {
                revert();
                return LBFGS_SUCCESS;
            }
            if (maxIterations != 0 && maxIterations < k + 1) {
                revert();
                return LBFGSERR_MAXIMUMITERATION;
            }
            ++k;
            end = (end + 1) % LBM;
            step = 1.0;
        }
    }
};

}  // namespace omm_relax
