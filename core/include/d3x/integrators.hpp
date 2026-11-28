#pragma once

#include <d3x/world.hpp>
#include <d3x/gravity.hpp>

#include <cstddef>

namespace d3x {

// Fixed-step 4th order Runge-Kutta, `steps` steps of dt.
// 4 gravity evaluations per step. Leaves w.accel_valid false (the stored accelerations
// belong to the last trial stage, not the final state).
void step_rk4(World& w, real dt, std::size_t steps = 1);

// One adaptive Dormand-Prince 5(4) step attempt.
// Rejected steps (error > tol) restore the state and return dt_used = 0; retry with dt_next.
// The error is measured per body, relative to its distance from and speed relative to the
// centre of mass (with floors for bodies sitting at the barycentre), so it does not depend
// on where the origin is or how the frame moves. 7 gravity evaluations per attempt.
StepResult step_dopri54(World& w, real dt, real tol = 1e-9);

// Advance by `duration` [s] with adaptive Dormand-Prince 5(4), landing exactly on
// w.time + duration. dt is the first step to try; dt <= 0 picks one from the dynamics.
// Reuses the last stage of each accepted step as the first stage of the next (FSAL), so a
// step costs 6 gravity evaluations instead of 7. Throws std::invalid_argument for bad
// arguments and std::runtime_error if the step size underflows (e.g. a collision).
IntegrationStats integrate(World& w, real duration, real tol = 1e-9, real dt = 0.0);

// Symplectic kick-drift-kick leapfrog, `steps` steps of dt: bounded energy error over long
// runs. 1 gravity evaluation per step, plus one up front (it never trusts cached accelerations).
void step_leapfrog(World& w, real dt, std::size_t steps = 1);

}  // namespace d3x
