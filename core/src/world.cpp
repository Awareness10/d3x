#include <d3x/world.hpp>
#include <d3x/types.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

namespace d3x {

namespace {
    bool finite(const Vec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    // Mass-weighted mean of (x, y, z); plain mean when the total mass is zero.
    Vec3 weighted_mean(const World& w, const std::vector<real>& x,
                       const std::vector<real>& y, const std::vector<real>& z) {
        Vec3 c{0.0, 0.0, 0.0};
        if (w.count == 0) return c;
        const real m_tot = w.total_mass();
        for (std::size_t i = 0; i < w.count; ++i) {
            const real wt = m_tot > 0.0 ? w.mass[i] : 1.0;
            c.x += wt * x[i]; c.y += wt * y[i]; c.z += wt * z[i];
        }
        const real norm = m_tot > 0.0 ? m_tot : static_cast<real>(w.count);
        c.x /= norm; c.y /= norm; c.z /= norm;
        return c;
    }
}

void World::reserve(std::size_t n) {
    px.reserve(n); py.reserve(n); pz.reserve(n);
    vx.reserve(n); vy.reserve(n); vz.reserve(n);
    ax.reserve(n); ay.reserve(n); az.reserve(n);
    mass.reserve(n);
}

std::size_t World::add_body(Vec3 pos, Vec3 vel, real m) {
    if (!finite(pos)) throw std::invalid_argument("add_body: position must be finite");
    if (!finite(vel)) throw std::invalid_argument("add_body: velocity must be finite");
    if (!std::isfinite(m) || m < 0.0) {
        throw std::invalid_argument("add_body: mass must be finite and >= 0, got " + std::to_string(m));
    }
    px.push_back(pos.x); py.push_back(pos.y); pz.push_back(pos.z);
    vx.push_back(vel.x); vy.push_back(vel.y); vz.push_back(vel.z);
    ax.push_back(0.0);   ay.push_back(0.0);   az.push_back(0.0);
    mass.push_back(m);
    accel_valid = false;
    return count++;
}

void World::remove_body(std::size_t i) {
    if (i >= count) {
        throw std::out_of_range("remove_body: no body " + std::to_string(i) +
                                " (world has " + std::to_string(count) + ")");
    }
    for (auto* v : {&px, &py, &pz, &vx, &vy, &vz, &ax, &ay, &az, &mass}) {
        v->erase(v->begin() + static_cast<std::ptrdiff_t>(i));
    }
    --count;
    accel_valid = false;
}

void World::clear() {
    px.clear(); py.clear(); pz.clear();
    vx.clear(); vy.clear(); vz.clear();
    ax.clear(); ay.clear(); az.clear();
    mass.clear();
    count = 0;
    time = 0.0;
    accel_valid = false;
}

real World::kinetic_energy() const {
    real ke = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        real v2 = vx[i]*vx[i] + vy[i]*vy[i] + vz[i]*vz[i];
        ke += 0.5 * mass[i] * v2;
    }
    return ke;
}

real World::potential_energy() const {
    // Plummer potential -G m_i m_j / sqrt(r² + eps²): the potential whose gradient is the
    // softened force, so total energy stays conserved when softening is on.
    const real eps2 = softening * softening;
    real pe = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            real dx = px[j] - px[i];
            real dy = py[j] - py[i];
            real dz = pz[j] - pz[i];
            real r = std::sqrt(dx*dx + dy*dy + dz*dz + eps2);
            pe -= constants::G * mass[i] * mass[j] / r;
        }
    }
    return pe;
}

real World::total_energy() const {
    return kinetic_energy() + potential_energy();
}

Vec3 World::angular_momentum() const {
    Vec3 L{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < count; ++i) {
        // L = r × p = r × (m * v)
        L.x += mass[i] * (py[i] * vz[i] - pz[i] * vy[i]);
        L.y += mass[i] * (pz[i] * vx[i] - px[i] * vz[i]);
        L.z += mass[i] * (px[i] * vy[i] - py[i] * vx[i]);
    }
    return L;
}

Vec3 World::momentum() const {
    Vec3 p{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < count; ++i) {
        p.x += mass[i] * vx[i];
        p.y += mass[i] * vy[i];
        p.z += mass[i] * vz[i];
    }
    return p;
}

real World::total_mass() const {
    real m = 0.0;
    for (std::size_t i = 0; i < count; ++i) m += mass[i];
    return m;
}

Vec3 World::center_of_mass() const {
    return weighted_mean(*this, px, py, pz);
}

Vec3 World::center_of_mass_velocity() const {
    return weighted_mean(*this, vx, vy, vz);
}

void World::move_to_center_of_mass() {
    const Vec3 c = center_of_mass();
    const Vec3 v = center_of_mass_velocity();
    for (std::size_t i = 0; i < count; ++i) {
        px[i] -= c.x; py[i] -= c.y; pz[i] -= c.z;
        vx[i] -= v.x; vy[i] -= v.y; vz[i] -= v.z;
    }
    // A uniform shift leaves pairwise separations, and therefore gravity, unchanged; the
    // cached accelerations stay as valid (or invalid) as they were.
}

}  // namespace d3x
