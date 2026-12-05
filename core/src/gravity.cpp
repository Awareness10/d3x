#include <d3x/gravity.hpp>
#include <cmath>
#include <algorithm>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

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

#if defined(__AVX512F__)
// The same arithmetic as kernel() (exact division and square root, each pair once), written
// with AVX-512 intrinsics because of how GCC vectorises kernel()'s inner loop: an alignment
// peel, a vector body and a masked epilogue, plus their setup, for every row. With rows of only
// a few to a few hundred bodies that overhead dominates. Here each row is plain full vectors
// from j = i + 1 and one masked tail. Results agree with kernel() to rounding.
void kernel_avx512(std::size_t n, real softening, const real* D3X_RESTRICT px,
                   const real* D3X_RESTRICT py, const real* D3X_RESTRICT pz,
                   const real* D3X_RESTRICT m, real* D3X_RESTRICT ax, real* D3X_RESTRICT ay,
                   real* D3X_RESTRICT az) {
    std::fill(ax, ax + n, 0.0);
    std::fill(ay, ay + n, 0.0);
    std::fill(az, az + n, 0.0);
    const __m512d eps2 = _mm512_set1_pd(softening * softening);
    const __m512d one = _mm512_set1_pd(1.0);

    for (std::size_t i = 0; i < n; ++i) {
        const __m512d xi = _mm512_set1_pd(px[i]), yi = _mm512_set1_pd(py[i]);
        const __m512d zi = _mm512_set1_pd(pz[i]), mi = _mm512_set1_pd(m[i]);
        __m512d sx = _mm512_setzero_pd(), sy = sx, sz = sx;

        // One group of 8 j's; lanes outside `k` load zeros, get r² = 1 (no 0/0) and m_j = 0,
        // so they add nothing, and their stores are masked off.
        auto pairs = [&](std::size_t j, __mmask8 k) {
            const __m512d dx = _mm512_sub_pd(_mm512_maskz_loadu_pd(k, px + j), xi);
            const __m512d dy = _mm512_sub_pd(_mm512_maskz_loadu_pd(k, py + j), yi);
            const __m512d dz = _mm512_sub_pd(_mm512_maskz_loadu_pd(k, pz + j), zi);
            __m512d d2 = _mm512_add_pd(
                _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx))), eps2);
            d2 = _mm512_mask_blend_pd(k, one, d2);
            const __m512d inv3 = _mm512_div_pd(one, _mm512_mul_pd(d2, _mm512_sqrt_pd(d2)));
            const __m512d sj = _mm512_mul_pd(_mm512_maskz_loadu_pd(k, m + j), inv3);
            const __m512d si = _mm512_mul_pd(mi, inv3);
            sx = _mm512_fmadd_pd(dx, sj, sx);
            sy = _mm512_fmadd_pd(dy, sj, sy);
            sz = _mm512_fmadd_pd(dz, sj, sz);
            _mm512_mask_storeu_pd(ax + j, k, _mm512_fnmadd_pd(dx, si, _mm512_maskz_loadu_pd(k, ax + j)));
            _mm512_mask_storeu_pd(ay + j, k, _mm512_fnmadd_pd(dy, si, _mm512_maskz_loadu_pd(k, ay + j)));
            _mm512_mask_storeu_pd(az + j, k, _mm512_fnmadd_pd(dz, si, _mm512_maskz_loadu_pd(k, az + j)));
        };
        std::size_t j = i + 1;
        for (; j + 8 <= n; j += 8) pairs(j, 0xFF);
        // The tail is the last 8 bodies [n-8, n) with the lanes before j masked off, so no
        // access reaches past the end of the arrays. (A window from j would: with an exactly
        // sized std::vector its masked-off lanes overlap the next array's memory, and the CPU
        // then stalls later loads of that array on the store, ~1.8x slower at 5 bodies.)
        if (j < n) pairs(n - 8, static_cast<__mmask8>(0xFFu << (8 - (n - j))));

        // a[i] is complete (see kernel())
        ax[i] = (ax[i] + _mm512_reduce_add_pd(sx)) * constants::G;
        ay[i] = (ay[i] + _mm512_reduce_add_pd(sy)) * constants::G;
        az[i] = (az[i] + _mm512_reduce_add_pd(sz)) * constants::G;
    }
}
#endif

void dispatch(std::size_t n, real softening, const real* px, const real* py, const real* pz,
              const real* m, real* ax, real* ay, real* az) {
#if defined(__AVX512F__)
    // Measured on Zen 4 (C++ timing, ns per evaluation): 1.5x faster at 8-30 bodies, 1.2x at
    // 100, even at ~1000, and slower beyond (0.87x at 3000), where kernel()'s per-row setup no
    // longer matters. Below 8 bodies the tail window would start before the arrays.
    constexpr std::size_t avx512_min = 8, avx512_max = 1024;
    if (n >= avx512_min && n <= avx512_max) {
        kernel_avx512(n, softening, px, py, pz, m, ax, ay, az);
        return;
    }
#endif
    kernel(n, softening, px, py, pz, m, ax, ay, az);
}

}  // namespace

void compute_gravity(World& w, real softening) {
    dispatch(w.count, softening, w.px.data(), w.py.data(), w.pz.data(), w.mass.data(),
           w.ax.data(), w.ay.data(), w.az.data());
    w.accel_valid = (softening == w.softening);
}

void compute_gravity(const World& w, real softening, real* ax, real* ay, real* az) {
    dispatch(w.count, softening, w.px.data(), w.py.data(), w.pz.data(), w.mass.data(), ax, ay, az);
}

}  // namespace d3x
