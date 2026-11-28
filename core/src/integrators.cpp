#include <d3x/integrators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace d3x {

namespace {

// Six SoA components. Used both for a saved state (positions, velocities) and for a stage
// derivative (dx/dt = velocity, dv/dt = acceleration).
struct Arrays6 {
    std::vector<real> x, y, z, vx, vy, vz;

    void ensure(std::size_t n) {
        if (x.size() < n) {
            x.resize(n); y.resize(n); z.resize(n);
            vx.resize(n); vy.resize(n); vz.resize(n);
        }
    }
};

// Per-thread scratch space: no allocations in the hot path after the first call. Each public
// function looks it up once and passes it down (thread_local access in a shared library can
// cost a function call per use).
struct Scratch {
    Arrays6 saved;              // state at the start of the step
    std::array<Arrays6, 7> k;   // stage derivatives
};

Scratch& scratch(std::size_t n) {
    thread_local Scratch s;
    s.saved.ensure(n);
    for (auto& d : s.k) d.ensure(n);
    return s;
}

void save_state(const World& w, Arrays6& saved) {
    for (std::size_t i = 0; i < w.count; ++i) {
        saved.x[i] = w.px[i];  saved.y[i] = w.py[i];  saved.z[i] = w.pz[i];
        saved.vx[i] = w.vx[i]; saved.vy[i] = w.vy[i]; saved.vz[i] = w.vz[i];
    }
}

void restore_state(World& w, const Arrays6& saved) {
    for (std::size_t i = 0; i < w.count; ++i) {
        w.px[i] = saved.x[i];  w.py[i] = saved.y[i];  w.pz[i] = saved.z[i];
        w.vx[i] = saved.vx[i]; w.vy[i] = saved.vy[i]; w.vz[i] = saved.vz[i];
    }
}

// Derivative at the world's current state; gravity must already be in w.ax/ay/az.
void record(const World& w, Arrays6& d) {
    for (std::size_t i = 0; i < w.count; ++i) {
        d.x[i] = w.vx[i];  d.y[i] = w.vy[i];  d.z[i] = w.vz[i];
        d.vx[i] = w.ax[i]; d.vy[i] = w.ay[i]; d.vz[i] = w.az[i];
    }
}

// Set the world to  saved + dt * sum_j c[j] * k[idx[j]]  (a Runge-Kutta stage or the
// final combination). N is a template parameter so the inner sum unrolls.
template <std::size_t N>
void combine(World& w, const Scratch& sc, real dt, const std::array<real, N>& c,
             const std::array<int, N>& idx) {
    const Arrays6& saved = sc.saved;
    std::array<const Arrays6*, N> s;
    for (std::size_t j = 0; j < N; ++j) s[j] = &sc.k[idx[j]];
    for (std::size_t i = 0; i < w.count; ++i) {
        real sx = 0, sy = 0, sz = 0, svx = 0, svy = 0, svz = 0;
        for (std::size_t j = 0; j < N; ++j) {
            sx += c[j] * s[j]->x[i];   sy += c[j] * s[j]->y[i];   sz += c[j] * s[j]->z[i];
            svx += c[j] * s[j]->vx[i]; svy += c[j] * s[j]->vy[i]; svz += c[j] * s[j]->vz[i];
        }
        w.px[i] = saved.x[i] + dt * sx;   w.py[i] = saved.y[i] + dt * sy;   w.pz[i] = saved.z[i] + dt * sz;
        w.vx[i] = saved.vx[i] + dt * svx; w.vy[i] = saved.vy[i] + dt * svy; w.vz[i] = saved.vz[i] + dt * svz;
    }
}

// Gravity at the current state, recorded as stage `stage`.
void evaluate(World& w, Scratch& sc, int stage) {
    compute_gravity(w);
    record(w, sc.k[stage]);
}

real norm3(real x, real y, real z) { return std::sqrt(x*x + y*y + z*z); }

// Barycentric frame of the start-of-step state, plus floors for the per-body error scales.
//
// A body's position error is compared with its distance from the centre of mass, and its
// velocity error with its speed relative to the centre of mass: relative error, but in the
// barycentric frame, so it does not depend on where the origin is or how the frame moves.
// A body sitting at the barycentre (a star) would get a scale of ~0, so the scales are
// floored at the system's mass-weighted RMS radius and at its characteristic orbital speed
// sqrt(G M / R_max).
struct Frame {
    Vec3 r_cm, v_cm;
    real l_floor = 1.0;
    real v_floor = 1.0;
};

Frame barycentric_frame(const World& w) {
    Frame f;
    f.r_cm = w.center_of_mass();
    f.v_cm = w.center_of_mass_velocity();
    const real m_tot = w.total_mass();

    real r_max = 0.0, r2_mean = 0.0, v2_mean = 0.0;
    for (std::size_t i = 0; i < w.count; ++i) {
        const real r = norm3(w.px[i] - f.r_cm.x, w.py[i] - f.r_cm.y, w.pz[i] - f.r_cm.z);
        const real v = norm3(w.vx[i] - f.v_cm.x, w.vy[i] - f.v_cm.y, w.vz[i] - f.v_cm.z);
        const real wt = m_tot > 0.0 ? w.mass[i] / m_tot : 1.0 / static_cast<real>(w.count);
        r_max = std::max(r_max, r);
        r2_mean += wt * r * r;
        v2_mean += wt * v * v;
    }

    if (r2_mean > 0.0) f.l_floor = std::sqrt(r2_mean);
    else if (r_max > 0.0) f.l_floor = r_max;

    if (m_tot > 0.0 && r_max > 0.0) f.v_floor = std::sqrt(constants::G * m_tot / r_max);
    else if (v2_mean > 0.0) f.v_floor = std::sqrt(v2_mean);
    return f;
}

// Dormand-Prince 5(4) coefficients
constexpr real a21 = 1.0/5.0;
constexpr real a31 = 3.0/40.0,       a32 = 9.0/40.0;
constexpr real a41 = 44.0/45.0,      a42 = -56.0/15.0,      a43 = 32.0/9.0;
constexpr real a51 = 19372.0/6561.0, a52 = -25360.0/2187.0, a53 = 64448.0/6561.0, a54 = -212.0/729.0;
constexpr real a61 = 9017.0/3168.0,  a62 = -355.0/33.0,     a63 = 46732.0/5247.0, a64 = 49.0/176.0, a65 = -5103.0/18656.0;

// 5th order weights: the solution, and also the 7th stage's row, which makes the method FSAL
constexpr real b1 = 35.0/384.0, b3 = 500.0/1113.0, b4 = 125.0/192.0, b5 = -2187.0/6784.0, b6 = 11.0/84.0;

// Error weights e = b - b_hat, with b_hat the embedded 4th order weights
// (b_hat1 = 5179/57600, so e1 = 35/384 - 5179/57600 = 71/57600). They must sum to exactly 0;
// tests/python/test_dopri_error_scaling.py guards this.
constexpr real e1 = 71.0/57600.0, e3 = -71.0/16695.0, e4 = 71.0/1920.0,
               e5 = -17253.0/339200.0, e6 = 22.0/525.0, e7 = -1.0/40.0;

// sum_j e_j * component_j, for one body and one component of the stage derivatives.
real error_sum(const std::array<Arrays6, 7>& k, std::vector<real> Arrays6::*c, std::size_t i,
               real shift = 0.0) {
    return e1 * ((k[0].*c)[i] - shift) + e3 * ((k[2].*c)[i] - shift) + e4 * ((k[3].*c)[i] - shift)
         + e5 * ((k[4].*c)[i] - shift) + e6 * ((k[5].*c)[i] - shift) + e7 * ((k[6].*c)[i] - shift);
}

// Step-size controller
constexpr real safety = 0.9;
constexpr real min_scale = 0.2;
constexpr real max_scale = 5.0;

// One DOPRI54 attempt. If accel_current is true, w.ax/ay/az already hold the gravity of the
// current state and stage 1 reuses it (FSAL). Adds the gravity evaluations done to `evals`.
// On return w.ax/ay/az match the state the world is left in, and w.accel_valid is true.
StepResult dopri54_attempt(World& w, real dt, real tol, bool accel_current, std::size_t& evals) {
    const std::size_t n = w.count;
    Scratch& sc = scratch(n);
    const Arrays6& saved = sc.saved;
    const auto& k = sc.k;
    save_state(w, sc.saved);
    const Frame f = barycentric_frame(w);

    if (accel_current) record(w, sc.k[0]);
    else { evaluate(w, sc, 0); ++evals; }

    combine<1>(w, sc, dt, {a21}, {0});                                  evaluate(w, sc, 1);
    combine<2>(w, sc, dt, {a31, a32}, {0, 1});                          evaluate(w, sc, 2);
    combine<3>(w, sc, dt, {a41, a42, a43}, {0, 1, 2});                  evaluate(w, sc, 3);
    combine<4>(w, sc, dt, {a51, a52, a53, a54}, {0, 1, 2, 3});          evaluate(w, sc, 4);
    combine<5>(w, sc, dt, {a61, a62, a63, a64, a65}, {0, 1, 2, 3, 4});  evaluate(w, sc, 5);
    combine<5>(w, sc, dt, {b1, b3, b4, b5, b6}, {0, 2, 3, 4, 5});       evaluate(w, sc, 6);  // new state
    evals += 6;

    // Error estimate dt * sum_j e_j k_j, scaled per body. Because the e_j sum to zero,
    // subtracting the (constant) centre-of-mass velocity from the position stages changes
    // nothing in exact arithmetic but removes the rounding a fast-moving frame would add.
    real max_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const real err_p = std::abs(dt) * norm3(error_sum(k, &Arrays6::x, i, f.v_cm.x),
                                                error_sum(k, &Arrays6::y, i, f.v_cm.y),
                                                error_sum(k, &Arrays6::z, i, f.v_cm.z));
        const real err_v = std::abs(dt) * norm3(error_sum(k, &Arrays6::vx, i),
                                                error_sum(k, &Arrays6::vy, i),
                                                error_sum(k, &Arrays6::vz, i));

        const real r = norm3(saved.x[i] - f.r_cm.x, saved.y[i] - f.r_cm.y, saved.z[i] - f.r_cm.z);
        const real v = norm3(saved.vx[i] - f.v_cm.x, saved.vy[i] - f.v_cm.y, saved.vz[i] - f.v_cm.z);
        // Written out instead of std::max so a NaN (e.g. coincident bodies) propagates
        // rather than being dropped by the comparison.
        for (const real e : {err_p / std::max(r, f.l_floor), err_v / std::max(v, f.v_floor)}) {
            if (std::isnan(e) || e > max_err) max_err = e;
            if (std::isnan(max_err)) break;
        }
        if (std::isnan(max_err)) break;
    }

    // NaN/inf (e.g. two bodies at the same point) must be rejected and shrink the step;
    // `max_err > tol` alone would accept a NaN state.
    const bool ok = std::isfinite(max_err) && max_err <= tol;
    real scale = std::isfinite(max_err) ? safety * std::pow(tol / std::max(max_err, 1e-300), 0.2)
                                        : min_scale;
    scale = std::clamp(scale, min_scale, ok ? max_scale : 1.0);
    const real dt_next = dt * scale;

    if (!ok) {
        restore_state(w, saved);
        // Stage 1 holds the gravity of the restored state: put it back instead of recomputing.
        for (std::size_t i = 0; i < n; ++i) {
            w.ax[i] = k[0].vx[i]; w.ay[i] = k[0].vy[i]; w.az[i] = k[0].vz[i];
        }
        w.accel_valid = true;
        return StepResult{0.0, dt_next, max_err};
    }

    // Accepted: stage 7 was evaluated at the new state, so w.ax/ay/az are already current.
    w.accel_valid = true;
    w.time += dt;
    return StepResult{dt, dt_next, max_err};
}

// First step for integrate() when the caller gives none: 1% of the shortest dynamical time
// sqrt(r / |a|) over the bodies (r measured from the centre of mass, with the same floor as
// the error norm). Needs current accelerations.
real initial_step(const World& w) {
    const Frame f = barycentric_frame(w);
    real t_dyn = std::numeric_limits<real>::infinity();
    for (std::size_t i = 0; i < w.count; ++i) {
        const real a = norm3(w.ax[i], w.ay[i], w.az[i]);
        if (a <= 0.0) continue;
        const real r = std::max(norm3(w.px[i] - f.r_cm.x, w.py[i] - f.r_cm.y, w.pz[i] - f.r_cm.z),
                                f.l_floor);
        t_dyn = std::min(t_dyn, std::sqrt(r / a));
    }
    return 0.01 * t_dyn;  // inf when nothing accelerates: the caller clamps to the duration
}

}  // namespace

void step_rk4(World& w, real dt, std::size_t steps) {
    if (steps == 0) return;
    Scratch& sc = scratch(w.count);

    for (std::size_t s = 0; s < steps; ++s) {
        save_state(w, sc.saved);
        evaluate(w, sc, 0);                                               // k1 = f(y)
        combine<1>(w, sc, dt, {0.5}, {0});          evaluate(w, sc, 1);   // k2 = f(y + dt/2 k1)
        combine<1>(w, sc, dt, {0.5}, {1});          evaluate(w, sc, 2);   // k3 = f(y + dt/2 k2)
        combine<1>(w, sc, dt, {1.0}, {2});          evaluate(w, sc, 3);   // k4 = f(y + dt k3)
        combine<4>(w, sc, dt, {1.0/6.0, 1.0/3.0, 1.0/3.0, 1.0/6.0}, {0, 1, 2, 3});
        w.time += dt;
    }

    // The stored accelerations are those of the k4 trial state. Recomputing them for the
    // final state would cost a 5th evaluation per call that the next RK4 step does anyway,
    // so flag them instead; step_leapfrog() recomputes when it sees the flag.
    w.accel_valid = false;
}

StepResult step_dopri54(World& w, real dt, real tol) {
    if (!(tol > 0.0)) throw std::invalid_argument("step_dopri54: tol must be > 0");
    // Always evaluate stage 1: positions may have been changed since the last call (for
    // example through the Python numpy views). integrate() reuses it safely instead.
    std::size_t evals = 0;
    return dopri54_attempt(w, dt, tol, /*accel_current=*/false, evals);
}

IntegrationStats integrate(World& w, real duration, real tol, real dt) {
    if (!std::isfinite(duration) || duration < 0.0) {
        throw std::invalid_argument("integrate: duration must be finite and >= 0");
    }
    if (!(tol > 0.0)) throw std::invalid_argument("integrate: tol must be > 0");
    if (!std::isfinite(dt)) throw std::invalid_argument("integrate: dt must be finite");

    IntegrationStats stats;
    if (duration == 0.0) {
        stats.dt_next = dt;
        return stats;
    }

    // Gravity at the start state, once; FSAL carries it from step to step after that.
    compute_gravity(w);
    ++stats.gravity_evaluations;
    if (dt <= 0.0) dt = std::min(initial_step(w), duration);

    const real t_start = w.time;
    real elapsed = 0.0;
    while (elapsed < duration) {
        const real remaining = duration - elapsed;
        const bool last = dt >= remaining;
        const real h = last ? remaining : dt;

        const StepResult r = dopri54_attempt(w, h, tol, /*accel_current=*/true,
                                             stats.gravity_evaluations);
        if (r.dt_used > 0.0) {
            ++stats.accepted;
            elapsed = last ? duration : elapsed + h;
            // A step shortened to land on the end says little about the next one; keep the
            // larger of the two suggestions.
            dt = last ? std::max(dt, r.dt_next) : r.dt_next;
        } else {
            ++stats.rejected;
            dt = r.dt_next;
            const real resolution = 4.0 * std::numeric_limits<real>::epsilon()
                                  * std::max(std::abs(t_start) + elapsed, duration);
            if (dt < resolution) {
                throw std::runtime_error(
                    "integrate: step size underflow at t = " + std::to_string(t_start + elapsed) +
                    " s: bodies too close (consider World.softening) or a non-finite position/velocity");
            }
        }
    }

    // Land exactly on the requested time instead of accumulating rounding.
    w.time = t_start + duration;
    stats.dt_next = dt;
    return stats;
}

void step_leapfrog(World& w, real dt, std::size_t steps) {
    const std::size_t n = w.count;
    if (steps == 0) return;
    // Always start from fresh accelerations. accel_valid cannot see writes made through a numpy
    // view obtained before the last step, and a stale first kick silently corrupts the orbit;
    // one evaluation per call is cheap insurance (pass steps= to amortise it).
    compute_gravity(w);

    // Kick-drift-kick
    const real half_dt = 0.5 * dt;
    for (std::size_t s = 0; s < steps; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            w.vx[i] += half_dt * w.ax[i];
            w.vy[i] += half_dt * w.ay[i];
            w.vz[i] += half_dt * w.az[i];
        }
        for (std::size_t i = 0; i < n; ++i) {
            w.px[i] += dt * w.vx[i];
            w.py[i] += dt * w.vy[i];
            w.pz[i] += dt * w.vz[i];
        }
        compute_gravity(w);
        for (std::size_t i = 0; i < n; ++i) {
            w.vx[i] += half_dt * w.ax[i];
            w.vy[i] += half_dt * w.ay[i];
            w.vz[i] += half_dt * w.az[i];
        }
        w.time += dt;
    }
}

}  // namespace d3x
