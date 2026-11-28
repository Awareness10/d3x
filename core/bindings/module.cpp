#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <d3x/types.hpp>
#include <d3x/world.hpp>
#include <d3x/gravity.hpp>
#include <d3x/integrators.hpp>

#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using namespace d3x;

namespace {

std::string fmt(real v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

// Zero-copy numpy view of one World array, keeping the World alive.
py::array_t<real> view(World& w, std::vector<real>& v, bool writable) {
    py::array_t<real> a({w.count}, {sizeof(real)}, v.data(), py::cast(&w));
    if (!writable) a.attr("setflags")(py::arg("write") = false);
    return a;
}

// Views that can change positions or masses invalidate the cached accelerations: we cannot
// see writes through them, so assume the worst. (A view kept from earlier and written to
// later is not caught; that is why no integrator trusts the flag.)
//
// Views point straight into the World's std::vector storage. add_body() can reallocate it,
// and clear() empties it: fetch views again after those (documented on each property).
py::array_t<real> gravity_view(World& w, std::vector<real>& v) {
    w.accel_valid = false;
    return view(w, v, true);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "D3X orbital mechanics simulation core";

    // Constants submodule
    auto constants = m.def_submodule("constants", "Physical constants (SI units)");
    constants.attr("G") = d3x::constants::G;
    constants.attr("AU") = d3x::constants::AU;
    constants.attr("DAY") = d3x::constants::DAY;
    constants.attr("YEAR") = d3x::constants::YEAR;
    constants.attr("KM") = d3x::constants::KM;
    constants.attr("M_SUN") = d3x::constants::M_SUN;
    constants.attr("M_EARTH") = d3x::constants::M_EARTH;
    constants.attr("M_MOON") = d3x::constants::M_MOON;
    constants.attr("M_MARS") = d3x::constants::M_MARS;
    constants.attr("MU_SUN") = d3x::constants::MU_SUN;
    constants.attr("MU_EARTH") = d3x::constants::MU_EARTH;
    constants.attr("MU_MOON") = d3x::constants::MU_MOON;
    constants.attr("MU_MARS") = d3x::constants::MU_MARS;

    // Vec3 for convenient tuple conversion
    py::class_<Vec3>(m, "Vec3")
        .def(py::init<>())
        .def(py::init<real, real, real>(), py::arg("x"), py::arg("y"), py::arg("z"))
        .def(py::init([](py::tuple t) {
            if (t.size() != 3) throw std::invalid_argument("Vec3 requires 3 elements");
            return Vec3(t[0].cast<real>(), t[1].cast<real>(), t[2].cast<real>());
        }))
        .def_readwrite("x", &Vec3::x)
        .def_readwrite("y", &Vec3::y)
        .def_readwrite("z", &Vec3::z)
        .def("magnitude", &Vec3::magnitude)
        .def("__iter__", [](const Vec3& v) {
            return py::iter(py::make_tuple(v.x, v.y, v.z));
        }, "Iterate over (x, y, z), so tuple(v) and numpy.array(tuple(v)) work")
        .def("__repr__", [](const Vec3& v) {
            return "Vec3(" + fmt(v.x) + ", " + fmt(v.y) + ", " + fmt(v.z) + ")";
        });

    // Implicit conversion from tuple to Vec3
    py::implicitly_convertible<py::tuple, Vec3>();

    // StepResult for adaptive integrators
    py::class_<StepResult>(m, "StepResult")
        .def_readonly("dt_used", &StepResult::dt_used,
                      "Step taken [s]; 0 when the step was rejected")
        .def_readonly("dt_next", &StepResult::dt_next, "Suggested next step [s]")
        .def_readonly("error_estimate", &StepResult::error_estimate,
                      "Scaled error estimate; the step is accepted when it is <= tol")
        .def_property_readonly("accepted", [](const StepResult& r) { return r.dt_used != 0.0; },
                               "Whether the step was accepted")
        .def("__repr__", [](const StepResult& r) {
            return "StepResult(dt_used=" + fmt(r.dt_used) + ", dt_next=" + fmt(r.dt_next) +
                   ", error_estimate=" + fmt(r.error_estimate) + ")";
        });

    py::class_<IntegrationStats>(m, "IntegrationStats")
        .def_readonly("accepted", &IntegrationStats::accepted, "Accepted steps")
        .def_readonly("rejected", &IntegrationStats::rejected, "Rejected (retried) steps")
        .def_readonly("gravity_evaluations", &IntegrationStats::gravity_evaluations,
                      "O(n²) gravity evaluations performed")
        .def_readonly("dt_next", &IntegrationStats::dt_next,
                      "Step size to pass as dt to the next integrate() call [s]")
        .def("__repr__", [](const IntegrationStats& s) {
            return "IntegrationStats(accepted=" + std::to_string(s.accepted) +
                   ", rejected=" + std::to_string(s.rejected) +
                   ", gravity_evaluations=" + std::to_string(s.gravity_evaluations) +
                   ", dt_next=" + fmt(s.dt_next) + ")";
        });

    // World - main simulation container
    py::class_<World>(m, "World")
        .def(py::init<>())
        .def("reserve", &World::reserve, py::arg("n"),
             "Pre-allocate memory for n bodies")
        .def("add_body", &World::add_body,
             py::arg("pos"), py::arg("vel"), py::arg("mass"),
             "Add a body with position [m], velocity [m/s], and mass [kg]. Returns body index. "
             "Raises ValueError for a negative mass or non-finite values.")
        .def("remove_body", &World::remove_body, py::arg("index"),
             "Remove one body; later bodies shift down one index. Raises IndexError.")
        .def("clear", &World::clear,
             "Remove all bodies and reset time")
        .def_readonly("count", &World::count,
             "Number of bodies in the simulation")
        .def_readwrite("time", &World::time,
             "Current simulation time [s]")
        .def_property("softening",
             [](const World& w) { return w.softening; },
             [](World& w, real eps) {
                 if (!std::isfinite(eps) || eps < 0.0) {
                     throw std::invalid_argument("softening must be finite and >= 0");
                 }
                 w.softening = eps;
                 w.accel_valid = false;
             },
             "Plummer softening length [m] used by all integrators and potential_energy() "
             "(0 = exact Newtonian gravity)")
        .def_property_readonly("accelerations_valid",
             [](const World& w) { return w.accel_valid; },
             "Whether ax/ay/az hold the gravity of the current positions")

        // Zero-copy numpy array views
        .def_property_readonly("px", [](World& w) { return gravity_view(w, w.px); },
             "Position x-components [m] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("py_", [](World& w) { return gravity_view(w, w.py); },
             "Position y-components [m] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("pz", [](World& w) { return gravity_view(w, w.pz); },
             "Position z-components [m] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("vx", [](World& w) { return view(w, w.vx, true); },
             "Velocity x-components [m/s] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("vy", [](World& w) { return view(w, w.vy, true); },
             "Velocity y-components [m/s] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("vz", [](World& w) { return view(w, w.vz, true); },
             "Velocity z-components [m/s] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("mass", [](World& w) { return gravity_view(w, w.mass); },
             "Masses [kg] (numpy view; fetch again after add_body/clear)")
        .def_property_readonly("ax", [](World& w) { return view(w, w.ax, false); },
             "Acceleration x-components [m/s²] (read-only numpy view; see accelerations_valid)")
        .def_property_readonly("ay", [](World& w) { return view(w, w.ay, false); },
             "Acceleration y-components [m/s²] (read-only numpy view; see accelerations_valid)")
        .def_property_readonly("az", [](World& w) { return view(w, w.az, false); },
             "Acceleration z-components [m/s²] (read-only numpy view; see accelerations_valid)")

        // Energy and momentum
        .def("kinetic_energy", &World::kinetic_energy,
             "Total kinetic energy [J]")
        .def("potential_energy", &World::potential_energy,
             "Total gravitational potential energy [J] (softened like the forces)")
        .def("total_energy", &World::total_energy,
             "Total mechanical energy [J]")
        .def("angular_momentum", &World::angular_momentum,
             "Total angular momentum vector about the origin [kg·m²/s]")
        .def("momentum", &World::momentum,
             "Total linear momentum vector [kg·m/s]")
        .def("total_mass", &World::total_mass,
             "Total mass [kg]")
        .def("center_of_mass", &World::center_of_mass,
             "Centre of mass [m]")
        .def("center_of_mass_velocity", &World::center_of_mass_velocity,
             "Velocity of the centre of mass [m/s]")
        .def("move_to_center_of_mass", &World::move_to_center_of_mass,
             "Shift positions and velocities so the centre of mass is at the origin and at rest")
        .def("__repr__", [](const World& w) {
            return "World(count=" + std::to_string(w.count) + ", time=" + fmt(w.time) + ")";
        });

    // Gravity computation
    m.def("compute_gravity", py::overload_cast<World&>(&compute_gravity),
          py::arg("world"), py::call_guard<py::gil_scoped_release>(),
          "Compute gravitational accelerations for all bodies (using world.softening)");
    m.def("compute_gravity", py::overload_cast<World&, real>(&compute_gravity),
          py::arg("world"), py::arg("softening"), py::call_guard<py::gil_scoped_release>(),
          "Compute gravitational accelerations with an explicit softening length [m]");

    // Integrators
    m.def("step_rk4", &step_rk4,
          py::arg("world"), py::arg("dt"), py::arg("steps") = 1,
          py::call_guard<py::gil_scoped_release>(),
          "Advance by `steps` fixed steps of dt seconds with 4th-order Runge-Kutta");
    m.def("step_dopri54", &step_dopri54,
          py::arg("world"), py::arg("dt"), py::arg("tol") = 1e-9,
          py::call_guard<py::gil_scoped_release>(),
          "Attempt one adaptive Dormand-Prince 5(4) step; a rejected step returns dt_used=0. "
          "For whole integrations prefer integrate(), which is faster.");
    m.def("integrate",
          [](World& w, real duration, real tol, std::optional<real> dt) {
              py::gil_scoped_release release;
              return integrate(w, duration, tol, dt.value_or(0.0));
          },
          py::arg("world"), py::arg("duration"), py::arg("tol") = 1e-9,
          py::arg("dt") = py::none(),
          "Advance by `duration` seconds with adaptive Dormand-Prince 5(4), landing exactly on "
          "world.time + duration. dt is the first step to try (default: chosen from the "
          "dynamics); pass the returned dt_next to continue efficiently.");
    m.def("step_leapfrog", &step_leapfrog,
          py::arg("world"), py::arg("dt"), py::arg("steps") = 1,
          py::call_guard<py::gil_scoped_release>(),
          "Advance by `steps` fixed steps of dt with symplectic kick-drift-kick leapfrog "
          "(computes accelerations once up front)");
}
