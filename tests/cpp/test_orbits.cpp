#include <doctest/doctest.h>
#include <d3x/types.hpp>
#include <d3x/world.hpp>
#include <d3x/gravity.hpp>
#include <d3x/integrators.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <algorithm>

using namespace d3x;

TEST_CASE("World add and clear bodies") {
    World w;

    CHECK(w.count == 0);

    auto idx = w.add_body({1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, 100.0);
    CHECK(idx == 0);
    CHECK(w.count == 1);
    CHECK(w.px[0] == doctest::Approx(1.0));
    CHECK(w.py[0] == doctest::Approx(2.0));
    CHECK(w.pz[0] == doctest::Approx(3.0));
    CHECK(w.mass[0] == doctest::Approx(100.0));

    w.clear();
    CHECK(w.count == 0);
}

TEST_CASE("Two-body energy conservation") {
    World w;

    // Earth-Moon system (simplified, Earth at origin)
    constexpr real earth_mass = 5.972e24;
    constexpr real moon_mass = 7.342e22;
    constexpr real moon_distance = 384400e3;  // meters
    constexpr real moon_velocity = 1022.0;    // m/s

    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, earth_mass);
    w.add_body({moon_distance, 0.0, 0.0}, {0.0, moon_velocity, 0.0}, moon_mass);

    real initial_energy = w.total_energy();

    // Simulate ~1 day with RK4
    constexpr real dt = 60.0;  // 1 minute steps
    constexpr int steps = 24 * 60;  // 1 day

    for (int i = 0; i < steps; ++i) {
        step_rk4(w, dt);
    }

    real final_energy = w.total_energy();

    // Energy should be conserved within 0.01%
    real relative_error = std::abs(final_energy - initial_energy) / std::abs(initial_energy);
    CHECK(relative_error < 1e-4);
}

TEST_CASE("Angular momentum conservation") {
    World w;

    // Simple two-body
    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0e10);
    w.add_body({1000.0, 0.0, 0.0}, {0.0, 100.0, 0.0}, 1.0);

    Vec3 initial_L = w.angular_momentum();

    for (int i = 0; i < 1000; ++i) {
        step_rk4(w, 0.1);
    }

    Vec3 final_L = w.angular_momentum();

    // Angular momentum magnitude should be conserved
    real initial_mag = initial_L.magnitude();
    real final_mag = final_L.magnitude();
    real relative_error = std::abs(final_mag - initial_mag) / initial_mag;
    CHECK(relative_error < 1e-6);
}

TEST_CASE("Circular orbit period") {
    World w;

    // Central body and orbiting test mass
    constexpr real M = 1.0e12;  // Central mass
    constexpr real r = 1000.0;  // Orbital radius
    constexpr real v = std::sqrt(constants::G * M / r);  // Circular velocity

    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, M);
    w.add_body({r, 0.0, 0.0}, {0.0, v, 0.0}, 1.0);

    // Theoretical period: T = 2*pi*sqrt(r³/(G*M))
    real expected_period = 2.0 * M_PI * std::sqrt(r * r * r / (constants::G * M));

    // Record initial position angle
    real initial_angle = std::atan2(w.py[1], w.px[1]);

    // Simulate one full orbit
    real dt = expected_period / 1000.0;
    for (int i = 0; i < 1000; ++i) {
        step_rk4(w, dt);
    }

    // Should return close to initial position
    real final_r = std::sqrt(w.px[1]*w.px[1] + w.py[1]*w.py[1]);
    CHECK(final_r == doctest::Approx(r).epsilon(0.01));

    real final_angle = std::atan2(w.py[1], w.px[1]);
    real angle_diff = std::abs(final_angle - initial_angle);
    if (angle_diff > M_PI) angle_diff = 2.0 * M_PI - angle_diff;
    CHECK(angle_diff < 0.05);  // Within ~3 degrees
}

TEST_CASE("Leapfrog symplectic properties") {
    World w;

    // Two-body problem
    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0e10);
    w.add_body({1000.0, 0.0, 0.0}, {0.0, 100.0, 0.0}, 1.0);

    // Initialize accelerations for leapfrog
    compute_gravity(w);

    real initial_energy = w.total_energy();

    // Symplectic integrators have bounded energy error
    for (int i = 0; i < 10000; ++i) {
        step_leapfrog(w, 0.01);
    }

    real final_energy = w.total_energy();

    // Leapfrog should maintain energy very well
    real relative_error = std::abs(final_energy - initial_energy) / std::abs(initial_energy);
    CHECK(relative_error < 1e-4);
}

TEST_CASE("Adaptive integrator step control") {
    World w;

    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0e12);
    w.add_body({1000.0, 0.0, 0.0}, {0.0, 300.0, 0.0}, 1.0);

    real dt = 1.0;
    real total_time = 0.0;

    while (total_time < 100.0) {
        auto result = step_dopri54(w, dt, 1e-8);

        if (result.dt_used > 0) {
            // Step was accepted
            total_time += result.dt_used;
        }

        // Step size should adapt
        dt = result.dt_next;
        CHECK(dt > 0.0);
        CHECK(dt < 1000.0);  // Sanity check
    }

    CHECK(total_time >= 100.0);
}

namespace {
    // Sun-Earth circular orbit; barycentre at `off`, moving with `drift`.
    World circular_pair(Vec3 off = {}, Vec3 drift = {}) {
        World w;
        const real m1 = constants::M_SUN, m2 = constants::M_EARTH, a = constants::AU;
        const real v = std::sqrt(constants::G * (m1 + m2) / a);
        const real f1 = m2 / (m1 + m2), f2 = m1 / (m1 + m2);
        w.add_body({off.x - f1 * a, off.y, off.z}, {drift.x, drift.y - f1 * v, drift.z}, m1);
        w.add_body({off.x + f2 * a, off.y, off.z}, {drift.x, drift.y + f2 * v, drift.z}, m2);
        return w;
    }
}

TEST_CASE("integrate lands on time and reuses the last stage (FSAL)") {
    World w = circular_pair();
    const real year = 365.25 * constants::DAY;
    const IntegrationStats s = integrate(w, year, 1e-9);
    CHECK(w.time == year);
    CHECK(s.accepted > 0);
    CHECK(s.accepted < 200);
    CHECK(s.gravity_evaluations == 1 + 6 * (s.accepted + s.rejected));

    // Back where it started after one sidereal period of the pair
    const real period = 2.0 * M_PI * std::sqrt(std::pow(constants::AU, 3) /
                                               (constants::G * (constants::M_SUN + constants::M_EARTH)));
    World p = circular_pair();
    integrate(p, period, 1e-10);
    const real sep_x = p.px[1] - p.px[0], sep_y = p.py[1] - p.py[0];
    CHECK(std::abs(sep_x - constants::AU) / constants::AU < 1e-7);
    CHECK(std::abs(sep_y) / constants::AU < 1e-7);
}

TEST_CASE("DOPRI54 error estimate does not depend on origin or frame velocity") {
    World a = circular_pair();
    World b = circular_pair({10 * constants::AU, -3 * constants::AU, 0.0}, {1e3, 5e4, -2e3});
    const real ea = step_dopri54(a, 36000.0, 1.0).error_estimate;
    const real eb = step_dopri54(b, 36000.0, 1.0).error_estimate;
    CHECK(eb == doctest::Approx(ea).epsilon(1e-6));
}

TEST_CASE("DOPRI54 rejects a NaN step and keeps the state") {
    World w;
    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1e20);
    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1e20);
    const StepResult r = step_dopri54(w, 1.0);
    CHECK(r.dt_used == 0.0);
    CHECK(r.dt_next < 1.0);
    CHECK(w.px[0] == 0.0);
    CHECK_THROWS_AS(integrate(w, 1.0), std::runtime_error);
}

TEST_CASE("Leapfrog computes missing accelerations") {
    World a = circular_pair();
    World b = circular_pair();
    compute_gravity(b);
    step_leapfrog(a, 3600.0, 10);
    step_leapfrog(b, 3600.0, 10);
    CHECK(a.px[1] == b.px[1]);
    CHECK(a.vy[1] == b.vy[1]);
}

TEST_CASE("add_body validates input") {
    World w;
    CHECK_THROWS_AS(w.add_body({0, 0, 0}, {0, 0, 0}, -1.0), std::invalid_argument);
    CHECK_THROWS_AS(w.add_body({NAN, 0, 0}, {0, 0, 0}, 1.0), std::invalid_argument);
    CHECK(w.count == 0);
}

TEST_CASE("remove_body shifts later bodies down") {
    World w;
    w.add_body({1, 0, 0}, {0, 0, 0}, 1.0);
    w.add_body({2, 0, 0}, {0, 0, 0}, 2.0);
    w.add_body({3, 0, 0}, {0, 0, 0}, 3.0);
    w.remove_body(1);
    CHECK(w.count == 2);
    CHECK(w.px[1] == 3.0);
    CHECK(w.mass[1] == 3.0);
    CHECK(w.ax.size() == 2);
    CHECK_THROWS_AS(w.remove_body(2), std::out_of_range);
}

TEST_CASE("compute_gravity into caller arrays matches Newton and leaves the world alone") {
    World w;
    w.add_body({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 5.0e24);
    w.add_body({2.0e8, 0.0, 0.0}, {0.0, 0.0, 0.0}, 7.0e22);
    w.add_body({0.0, -3.0e8, 1.0e8}, {0.0, 0.0, 0.0}, 1.0e20);
    compute_gravity(w);
    const std::vector<real> ax = w.ax;
    w.ax.assign(w.count, 123.0);
    w.accel_valid = false;

    std::vector<real> ox(w.count), oy(w.count), oz(w.count);
    compute_gravity(w, w.softening, ox.data(), oy.data(), oz.data());
    CHECK(ox == ax);                       // same kernel, same bits
    CHECK(w.ax[0] == 123.0);               // world untouched
    CHECK_FALSE(w.accel_valid);

    // Exact inverse-square law for body 1, which feels bodies 0 and 2.
    real ex = 0.0, ey = 0.0, ez = 0.0;
    for (std::size_t j : {std::size_t(0), std::size_t(2)}) {
        const real dx = w.px[j] - w.px[1], dy = w.py[j] - w.py[1], dz = w.pz[j] - w.pz[1];
        const real r = std::sqrt(dx*dx + dy*dy + dz*dz);
        const real s = constants::G * w.mass[j] / (r * r * r);
        ex += s * dx;  ey += s * dy;  ez += s * dz;
    }
    CHECK(ox[1] == doctest::Approx(ex).epsilon(1e-14));
    CHECK(oy[1] == doctest::Approx(ey).epsilon(1e-14));
    CHECK(oz[1] == doctest::Approx(ez).epsilon(1e-14));

    // Newton's third law: total force sums to zero.
    real fx = 0.0, fy = 0.0, fz = 0.0, fmax = 0.0;
    for (std::size_t i = 0; i < w.count; ++i) {
        fx += w.mass[i] * ox[i];  fy += w.mass[i] * oy[i];  fz += w.mass[i] * oz[i];
        fmax = std::max(fmax, w.mass[i] * std::abs(ox[i]));
    }
    CHECK(std::abs(fx) < 1e-14 * fmax);
    CHECK(std::abs(fy) < 1e-14 * fmax);
    CHECK(std::abs(fz) < 1e-14 * fmax);
}

TEST_CASE("compute_gravity matches a long double reference for every tail length") {
    // Covers the explicit AVX-512 kernel (8 <= n <= 1024 on AVX-512 builds) with every row
    // tail length, and the portable kernel on either side of its range.
    for (std::size_t n : {2, 7, 8, 9, 13, 15, 16, 17, 23, 100, 1025}) {
        for (real soft : {0.0, 1.0e9}) {
            World w;
            w.softening = soft;
            for (std::size_t i = 0; i < n; ++i) {
                // Deterministic spread of positions and masses
                const real t = static_cast<real>(i);
                w.add_body({1e11 * std::sin(1.3 * t + 0.1), 1e11 * std::cos(2.1 * t),
                            3e10 * std::sin(0.7 * t * t)},
                           {0.0, 0.0, 0.0}, 1e24 * (1.0 + 0.5 * std::sin(3.7 * t)));
            }
            compute_gravity(w);
            const long double eps2 = static_cast<long double>(soft) * soft;
            real fx = 0.0, fy = 0.0, fz = 0.0, fscale = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                long double rx = 0, ry = 0, rz = 0, mag = 0;  // reference and sum of |terms|
                for (std::size_t j = 0; j < n; ++j) {
                    if (j == i) continue;
                    const long double dx = (long double)w.px[j] - w.px[i];
                    const long double dy = (long double)w.py[j] - w.py[i];
                    const long double dz = (long double)w.pz[j] - w.pz[i];
                    const long double d2 = dx*dx + dy*dy + dz*dz + eps2;
                    const long double s = (long double)constants::G * w.mass[j] / (d2 * sqrtl(d2));
                    rx += s * dx;  ry += s * dy;  rz += s * dz;
                    mag += s * sqrtl(dx*dx + dy*dy + dz*dz);
                }
                const real tol = 1e-14 * static_cast<real>(mag);
                CHECK(std::abs(w.ax[i] - static_cast<real>(rx)) <= tol);
                CHECK(std::abs(w.ay[i] - static_cast<real>(ry)) <= tol);
                CHECK(std::abs(w.az[i] - static_cast<real>(rz)) <= tol);
                fx += w.mass[i] * w.ax[i];  fy += w.mass[i] * w.ay[i];  fz += w.mass[i] * w.az[i];
                fscale += w.mass[i] * static_cast<real>(mag);
            }
            // Newton's third law: each pair's forces are equal and opposite
            CHECK(std::abs(fx) <= 1e-14 * fscale);
            CHECK(std::abs(fy) <= 1e-14 * fscale);
            CHECK(std::abs(fz) <= 1e-14 * fscale);
        }
    }
}
