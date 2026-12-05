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

namespace {

void kernel(std::size_t n, real softening, const real* D3X_RESTRICT px,
            const real* D3X_RESTRICT py, const real* D3X_RESTRICT pz,
            const real* D3X_RESTRICT m, real* D3X_RESTRICT ax, real* D3X_RESTRICT ay,
            real* D3X_RESTRICT az) {
    const real eps2 = softening * softening;

    std::fill(ax, ax + n, 0.0);
    std::fill(ay, ay + n, 0.0);
    std::fill(az, az + n, 0.0);

    // Each pair once (Newton's 3rd law). The inner loop vectorises: every iteration writes
    // a different j, and the i-terms are reductions. G is applied once per body.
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

        // Rows after this one only write j > i, so a[i] is complete: apply G now rather than
        // in a separate pass. (A separate vectorised pass also re-reads a[] through masked
        // loads right after the masked stores above, which defeats store forwarding and made
        // tiny systems ~1.7x slower.)
        ax[i] = (ax[i] + axi) * constants::G;
        ay[i] = (ay[i] + ayi) * constants::G;
        az[i] = (az[i] + azi) * constants::G;
    }
}

}  // namespace

void compute_gravity(World& w, real softening) {
    kernel(w.count, softening, w.px.data(), w.py.data(), w.pz.data(), w.mass.data(),
           w.ax.data(), w.ay.data(), w.az.data());
    w.accel_valid = (softening == w.softening);
}

void compute_gravity(const World& w, real softening, real* ax, real* ay, real* az) {
    kernel(w.count, softening, w.px.data(), w.py.data(), w.pz.data(), w.mass.data(), ax, ay, az);
}

}  // namespace d3x
