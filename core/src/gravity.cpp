#include <d3x/gravity.hpp>
#include <cmath>
#include <algorithm>

#if defined(__GNUC__) || defined(__clang__)
#define D3X_RESTRICT __restrict__
#else
#define D3X_RESTRICT
#endif

namespace d3x {

void compute_gravity(World& w) {
    compute_gravity(w, w.softening);
}

void compute_gravity(World& w, real softening) {
    const std::size_t n = w.count;
    const real eps2 = softening * softening;

    real* D3X_RESTRICT ax = w.ax.data();
    real* D3X_RESTRICT ay = w.ay.data();
    real* D3X_RESTRICT az = w.az.data();
    const real* D3X_RESTRICT px = w.px.data();
    const real* D3X_RESTRICT py = w.py.data();
    const real* D3X_RESTRICT pz = w.pz.data();
    const real* D3X_RESTRICT m = w.mass.data();

    std::fill(ax, ax + n, 0.0);
    std::fill(ay, ay + n, 0.0);
    std::fill(az, az + n, 0.0);

    // Each pair once (Newton's 3rd law). The inner loop vectorises: every iteration writes
    // a different j, and the i-terms are reductions. G is applied once at the end.
    for (std::size_t i = 0; i < n; ++i) {
        const real pxi = px[i], pyi = py[i], pzi = pz[i], mi = m[i];
        real axi = 0.0, ayi = 0.0, azi = 0.0;

#pragma omp simd reduction(+:axi, ayi, azi)
        for (std::size_t j = i + 1; j < n; ++j) {
            const real dx = px[j] - pxi;
            const real dy = py[j] - pyi;
            const real dz = pz[j] - pzi;
            const real dist2 = dx*dx + dy*dy + dz*dz + eps2;
            const real inv_dist3 = 1.0 / (dist2 * std::sqrt(dist2));

            // a_i += m_j r_ij / r³,  a_j -= m_i r_ij / r³
            const real sj = m[j] * inv_dist3;
            const real si = mi * inv_dist3;
            axi += dx * sj;  ayi += dy * sj;  azi += dz * sj;
            ax[j] -= dx * si;  ay[j] -= dy * si;  az[j] -= dz * si;
        }

        ax[i] += axi;
        ay[i] += ayi;
        az[i] += azi;
    }

    for (std::size_t i = 0; i < n; ++i) {
        ax[i] *= constants::G;
        ay[i] *= constants::G;
        az[i] *= constants::G;
    }

    w.accel_valid = (softening == w.softening);
}

}  // namespace d3x
