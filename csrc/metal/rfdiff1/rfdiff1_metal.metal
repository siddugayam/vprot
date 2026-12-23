#include <metal_stdlib>
using namespace metal;

namespace {

inline float r1_dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

inline float r1_dih(float ax, float ay, float az,
                    float bx, float by, float bz,
                    float cx, float cy, float cz,
                    float dx, float dy, float dz) {
    float b0x = ax - bx, b0y = ay - by, b0z = az - bz;
    float b1x = cx - bx, b1y = cy - by, b1z = cz - bz;
    float b2x = dx - cx, b2y = dy - cy, b2z = dz - cz;
    float n1 = sqrt(b1x * b1x + b1y * b1y + b1z * b1z) + 1e-8f;
    b1x /= n1; b1y /= n1; b1z /= n1;
    float d01 = r1_dot3(b0x, b0y, b0z, b1x, b1y, b1z);
    float d21 = r1_dot3(b2x, b2y, b2z, b1x, b1y, b1z);
    float vx = b0x - d01 * b1x, vy = b0y - d01 * b1y, vz = b0z - d01 * b1z;
    float wx = b2x - d21 * b1x, wy = b2y - d21 * b1y, wz = b2z - d21 * b1z;
    float x = r1_dot3(vx, vy, vz, wx, wy, wz);
    float crx = b1y * vz - b1z * vy;
    float cry = b1z * vx - b1x * vz;
    float crz = b1x * vy - b1y * vx;
    float y = r1_dot3(crx, cry, crz, wx, wy, wz);
    return atan2(y, x);
}

inline float r1_ang(float ax, float ay, float az,
                    float bx, float by, float bz,
                    float cx, float cy, float cz) {
    float vx = ax - bx, vy = ay - by, vz = az - bz;
    float wx = cx - bx, wy = cy - by, wz = cz - bz;
    float nv = sqrt(vx * vx + vy * vy + vz * vz) + 1e-8f;
    float nw = sqrt(wx * wx + wy * wy + wz * wz) + 1e-8f;
    float cs = clamp(r1_dot3(vx / nv, vy / nv, vz / nv, wx / nw, wy / nw, wz / nw), -1.0f, 1.0f);
    return acos(cs);
}

}  // namespace

struct RFdiff1T2dGenParams {
    uint L;
    uint d_t2d;
};

// General d_t2d-channel xyz_to_t2d (44-dim standard RFdiffusion v1, zero-padded if d_t2d > 44).
kernel void rfdiff1_xyz_to_t2d_general_kernel(
    device const float* xyz [[buffer(0)]],
    device const float* cb [[buffer(1)]],
    device float* t2d [[buffer(2)]],
    constant RFdiff1T2dGenParams& p_cfg [[buffer(3)]],
    uint p [[thread_position_in_grid]]) {
    uint L = p_cfg.L;
    uint d_t2d = p_cfg.d_t2d;
    if (p >= L * L) return;
    uint i = p / L;
    uint j = p % L;
    device float* out = t2d + size_t(p) * size_t(d_t2d);
    for (uint c = 0; c < d_t2d; ++c) out[c] = 0.0f;

    float cbi_x = cb[i * 3u + 0u], cbi_y = cb[i * 3u + 1u], cbi_z = cb[i * 3u + 2u];
    float cbj_x = cb[j * 3u + 0u], cbj_y = cb[j * 3u + 1u], cbj_z = cb[j * 3u + 2u];
    float dx = cbi_x - cbj_x, dy = cbi_y - cbj_y, dz = cbi_z - cbj_z;
    float d = (i == j) ? 999.9f : sqrt(dx * dx + dy * dy + dz * dz);
    if (isnan(d) || d >= 20.0f) d = 999.9f;

    int bin = 36;
    if (d < 20.0f) {
        for (int k = 0; k < 36; ++k) {
            if (d <= 2.5f + 0.5f * float(k)) {
                bin = k;
                break;
            }
        }
    }
    out[bin] = 1.0f;

    if (d < 20.0f) {
        device const float* xi = xyz + i * 9u;
        device const float* xj = xyz + j * 9u;
        float omega = r1_dih(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z, xj[3], xj[4], xj[5]);
        float theta = r1_dih(xi[0], xi[1], xi[2], xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        float phi = r1_ang(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        out[37] = isnan(omega) ? 0.0f : sin(omega);
        out[38] = isnan(theta) ? 0.0f : sin(theta);
        out[39] = isnan(phi) ? 0.0f : sin(phi);
        out[40] = isnan(omega) ? 0.0f : cos(omega);
        out[41] = isnan(theta) ? 0.0f : cos(theta);
        out[42] = isnan(phi) ? 0.0f : cos(phi);
    }
    if (d_t2d > 43u) out[43] = 1.0f;
}
