#include <PeleLMeX.H>
#include <PeleLMeX_K.H>
#include <PelePhysics.H>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>

namespace c2m = pele::physics::utilities::cgs2mks;

// Return velocity forces scaled by rhoInv
// including grapP term if add_gradP = 1
// including divTau if input amrex::Vector not empty
// a_extRhoExplicit: fraction of the -u extrho external source term included
void
PeleLM::getVelForces(
  const TimeStamp a_time,
  const amrex::Vector<amrex::MultiFab*>& a_divTau,
  const amrex::Vector<amrex::MultiFab*>& a_velForce,
  const int nGrowForce,
  const int add_gradP,
  const amrex::Real a_extRhoExplicit)
{
  BL_PROFILE("PeleLMeX::getVelForces()");
  const int has_divTau = static_cast<int>(!a_divTau.empty());

  for (int lev = 0; lev <= finest_level; ++lev) {
    getVelForces(
      a_time, lev, (has_divTau != 0) ? a_divTau[lev] : nullptr, a_velForce[lev],
      add_gradP, a_extRhoExplicit);
  }

  // FillPatch forces
  if (nGrowForce > 0) {
    fillpatch_forces(m_cur_time, a_velForce, nGrowForce);
  }
}

void
PeleLM::getVelForces(
  const TimeStamp a_time,
  const int lev,
  amrex::MultiFab* a_divTau,
  amrex::MultiFab* a_velForce,
  const int add_gradP,
  const amrex::Real a_extRhoExplicit)
{

  // State at a_time: at half time only the state is needed, so fill it into
  // a temporary rather than building a whole half-time LevelData. Valid
  // cells only (the forces are computed there), except with plasma, where
  // the Lorentz force takes a gradient of phiV
#ifdef PELE_USE_PLASMA
  const int nGrowHalf = m_nGrowState;
#else
  const int nGrowHalf = 0;
#endif
  std::unique_ptr<amrex::MultiFab> stateHalf;
  if (a_time == AmrHalfTime) {
    stateHalf = fillPatchState(lev, getTime(lev, a_time), nGrowHalf);
  }
  const amrex::MultiFab& state =
    stateHalf ? *stateHalf : getLevelDataPtr(lev, a_time)->state;

  // Get gradp: if m_t_old < 0.0, we are during initialization -> only NewTime
  // data initialized at this point
  auto* ldataGP_p = (m_t_old[lev] < 0.0) ? getLevelDataPtr(lev, AmrNewTime)
                                         : getLevelDataPtr(lev, AmrOldTime);

  const amrex::Real time = getTime(lev, a_time);

  const int is_incomp = m_incompressible;
  const amrex::Real rho_incomp = m_rho;

  const int pseudo_gravity = m_ctrl_pseudoGravity;
  const amrex::Real dV_control = m_ctrl_dV;
  const auto grav = m_gravity;
  const auto gp0 = m_background_gp;
  const int ps_dir = m_ctrl_flameDir;

  auto const& state_ma = state.const_arrays();
  auto const& ext_ma = m_extSource[lev]->const_arrays();
  auto const& force_ma = a_velForce->arrays();

  const auto is_covered = coveredBoxes(*a_velForce, amrex::IntVect(0));
  amrex::ParallelFor(
    *a_velForce,
    [is_covered, state_ma, ext_ma, force_ma, grav, gp0, ps_dir, is_incomp,
     rho_incomp, pseudo_gravity, dV_control,
     a_extRhoExplicit] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) {
      if (is_covered[box_no] != 0) {
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
          force_ma[box_no](i, j, k, n) = 0.0;
        }
        return;
      }
      amrex::Array4<amrex::Real const> vel(state_ma[box_no], VELX);
      amrex::Array4<amrex::Real const> extmom(ext_ma[box_no], VELX);
      amrex::Array4<amrex::Real const> rho(state_ma[box_no], DENSITY);
      amrex::Array4<amrex::Real const> extrho(ext_ma[box_no], DENSITY);
      // Incompressible: no density in the state and no mass source, so
      // point rho/extrho at something (makeVelForce does not read them)
      if (is_incomp != 0) {
        rho = vel;
        extrho = extmom;
      }
      // background gp, pseudo grav, ext sources
      makeVelForce(
        i, j, k, is_incomp, rho_incomp, pseudo_gravity, ps_dir, grav, gp0,
        dV_control, vel, rho, extmom, extrho, a_extRhoExplicit,
        force_ma[box_no]);
    });
  amrex::Gpu::streamSynchronize();

  if (add_gradP != 0) {
    if (m_mesh_mapping) {
      // gp is stored in Xi-space (component i = fac_i . grad_phys p_i).
      // When subtracting from the physical-space velocity force we need
      // the physical gradient, hence the 1/fac_i per-component factor.
      auto const& gp_ma = ldataGP_p->gp.const_arrays();
      auto const& fac_ma = m_mesh_map->fac_cc(lev).const_arrays();
      auto const& fm_ma = a_velForce->arrays();
      amrex::ParallelFor(
        *a_velForce, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
          fm_ma[box_no](i, j, k, n) -=
            gp_ma[box_no](i, j, k, n) / fac_ma[box_no](i, j, k, n);
        });
      amrex::Gpu::streamSynchronize();
    } else {
      amrex::MultiFab::Subtract(
        *a_velForce, ldataGP_p->gp, 0, 0, AMREX_SPACEDIM, 0);
    }
  }
  const int has_divTau = static_cast<int>(a_divTau != nullptr);
  if (has_divTau != 0) {
    amrex::MultiFab::Add(*a_velForce, *a_divTau, 0, 0, AMREX_SPACEDIM, 0);
  }

#ifndef PELE_USE_PLASMA
  if (m_do_turbulent_forcing)
#endif
  {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(*a_velForce, amrex::TilingIfNotGPU()); mfi.isValid();
         ++mfi) {
      const auto& bx = mfi.tilebox();
      amrex::FArrayBox DummyFab(bx, 1);
      const auto& rho_arr = (m_incompressible != 0)
                              ? DummyFab.array()
                              : state.const_array(mfi, DENSITY);
      const auto& force_arr = a_velForce->array(mfi);
#ifdef PELE_USE_PLASMA
      const auto& rhoY_arr = (m_incompressible != 0)
                               ? DummyFab.array()
                               : state.const_array(mfi, FIRSTSPEC);
      const auto& phiV_arr = state.const_array(mfi, PHIV);
      const auto& ne_arr = state.const_array(mfi, NE);
      addLorentzVelForces(lev, bx, time, force_arr, rhoY_arr, phiV_arr, ne_arr);
      if (m_do_turbulent_forcing)
#endif
      {
        // Add forcing terms to maintain turbulence
        // note: if m_incompressible == 0 then m_rho is unused by
        // addTurbVelForce
        turb_forcing.addTurbVelForces(
          geom[lev].data(), bx, time, force_arr, rho_arr, is_incomp,
          rho_incomp);
      }
    }
  }

  if (is_incomp != 0) {
    a_velForce->mult(1.0 / rho_incomp, 0, AMREX_SPACEDIM, 0);
  } else {
    amrex::ParallelFor(
      *a_velForce, amrex::IntVect(0), AMREX_SPACEDIM,
      [is_covered, force_ma, state_ma] AMREX_GPU_DEVICE(
        int box_no, int i, int j, int k, int n) noexcept {
        if (is_covered[box_no] != 0) {
          return;
        }
        amrex::Array4<amrex::Real const> rho(state_ma[box_no], DENSITY);
        force_ma[box_no](i, j, k, n) /= rho(i, j, k);
      });
    amrex::Gpu::streamSynchronize();
  }
}

namespace {
// Spark profiles: a cosine kernel edge in space and linear power ramps in
// time.  Both are odd about the nominal edge / switch time with slope
// 1/(2 w) there, so smoothing a top-hat with them keeps its zeroth and first
// moments: the solution differs from the sharp-source one by O(w^2).  Both
// are compact; the cosine edge is C1, and the linear ramp (C0) is integrated
// exactly by the trapezoidal source once steps land on its kinks
// (limitDtForSparks).

// Smoothed top-hat spark kernel: 1 inside the radius, falling to 0 over an
// edge (radius - r) / delta in [-pi/2, pi/2] as 0.5 (1 + sin) (a sharp
// top-hat when delta = 0).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
spark_kernel(amrex::Real r, amrex::Real radius, amrex::Real delta) noexcept
{
  if (delta <= 0.0) {
    return (r < radius) ? 1.0 : 0.0;
  }
  const amrex::Real s = (radius - r) / delta;
  const amrex::Real smax = 0.5 * amrex::Math::pi<amrex::Real>();
  if (s <= -smax) {
    return 0.0;
  }
  if (s >= smax) {
    return 1.0;
  }
  return 0.5 * (1.0 + std::sin(s));
}

// Linear switch: 0 before t - tau, 1 after t + tau
amrex::Real
spark_ramp(amrex::Real t, amrex::Real tau)
{
  return amrex::Clamp(0.5 * (1.0 + t / tau), 0.0, 1.0);
}

// Power shape in time, normalised to integrate to t1 - t0: switched on at
// t0 and off at t1 with linear ramps of half-width tau (sharp when tau = 0).
amrex::Real
spark_power_shape(
  amrex::Real t, amrex::Real t0, amrex::Real t1, amrex::Real tau)
{
  if (tau <= 0.0) {
    return (t >= t0 && t < t1) ? 1.0 : 0.0;
  }
  return spark_ramp(t - t0, tau) - spark_ramp(t - t1, tau);
}

// Integral of spark_power_shape from -infinity to t, from the integral of
// the ramp: 0 before -tau, (x + tau)^2 / (4 tau) across it, x after
amrex::Real
spark_power_integral(
  amrex::Real t, amrex::Real t0, amrex::Real t1, amrex::Real tau)
{
  auto ramp_integral = [tau](amrex::Real x) -> amrex::Real {
    if (tau <= 0.0) {
      return amrex::max(x, amrex::Real(0.0));
    }
    if (x <= -tau) {
      return 0.0;
    }
    if (x >= tau) {
      return x;
    }
    return (x + tau) * (x + tau) / (4.0 * tau);
  };
  return ramp_integral(t - t0) - ramp_integral(t - t1);
}

// Physical distance from the centre of cell (i,j,k) to the spark location.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
spark_distance(
  int i,
  int j,
  int k,
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& x0,
  MeshMapEvaluator const& mmap,
  amrex::GeometryData const& gd) noexcept
{
  const int ic[3] = {i, j, k};
  amrex::Real d2 = 0.0;
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    const amrex::Real dxc = mmap.x_phys_cc(d, ic[d], gd) - x0[d];
    d2 += dxc * dxc;
  }
  return std::sqrt(d2);
}

} // namespace

amrex::Real
PeleLM::sparkTau(int n, amrex::Real a_dt) const
{
  if (m_spark_tau[n] >= 0.0) {
    return m_spark_tau[n];
  }
  return (m_spark_ramp_time[n] >= 0.0) ? m_spark_ramp_time[n]
                                       : m_spark_ramp_steps[n] * a_dt;
}

amrex::Vector<amrex::Real>
PeleLM::sparkInputs(int n) const
{
  amrex::Vector<amrex::Real> in = {
    m_spark_time[n],   m_spark_duration[n],  m_spark_temp[n],
    m_spark_energy[n], m_spark_ramp_time[n], m_spark_ramp_steps[n],
    m_spark_radius[n], m_spark_width[n],     m_spark_width_cells[n]};
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    in.push_back(m_spark_location[n][d]);
  }
  return in;
}

amrex::Real
PeleLM::limitDtForSparks(amrex::Real a_dt)
{
  // Land a step on each end of the linear ramps, where the power has a kink:
  // the trapezoidal source is then exact. A kink within a tenth of the step
  // after another one (two sparks nearly together, or a ramp much shorter
  // than the step) is stepped over, at a small trapezoidal error, rather
  // than forcing a tiny step.
  amrex::Vector<amrex::Real> kinks;
  for (int n = 0; n < m_n_sparks; ++n) {
    // Freeze the ramp half-width once the ramp is within two steps (one
    // given in steps then no longer follows dt while it is sampled). A ramp
    // that would start before now (time = 0, or a spark closer than a ramp
    // half-width) delays the spark so it starts now, keeping its energy.
    if (m_spark_tau[n] < 0.0) {
      const amrex::Real tau = sparkTau(n, a_dt);
      if (m_cur_time + 2.0 * a_dt >= m_spark_t0[n] - tau) {
        m_spark_tau[n] = tau;
        if (m_cur_time > m_spark_t0[n]) {
          amrex::Warning(
            m_spark[n] + ": the spark started before this run reached it "
                         "(restart during the spark?); part of it is lost");
        } else if (m_cur_time > m_spark_t0[n] - tau) {
          m_spark_t0[n] = m_cur_time + tau;
          amrex::Print() << m_spark[n] << " delayed by "
                         << m_spark_t0[n] - m_spark_time[n]
                         << " s so its switch-on ramp starts now\n";
        }
        if (m_spark_verbose > 0) {
          amrex::Print() << m_spark[n] << " ramp half-width frozen at " << tau
                         << " s\n";
        }
      }
    }
    const amrex::Real tau = m_spark_tau[n];
    if (tau > 0.0) {
      const amrex::Real t0 = m_spark_t0[n];
      const amrex::Real t1 = t0 + m_spark_duration[n];
      kinks.insert(kinks.end(), {t0 - tau, t0 + tau, t1 - tau, t1 + tau});
    }
  }
  std::sort(kinks.begin(), kinks.end());
  amrex::Real left = std::numeric_limits<amrex::Real>::max();
  for (int i = 0; i < kinks.size(); ++i) {
    const amrex::Real tol = amrex::max(
      1.0e-10 * a_dt,
      16.0 * std::numeric_limits<amrex::Real>::epsilon() * std::abs(kinks[i]));
    const bool merged = i > 0 && kinks[i] - kinks[i - 1] <= 0.1 * a_dt;
    if (kinks[i] - m_cur_time > tol && !merged) {
      left = kinks[i] - m_cur_time;
      break;
    }
  }
  // Ensure ~O(dt) steps by checking a little in advance
  if (2.0 * a_dt > left && left > a_dt) {
    return 0.5 * left;
  }
  return amrex::min(a_dt, left);
}

void
PeleLM::writeSparkCheckpoint(const std::string& a_dir) const
{
  if (m_n_sparks == 0 || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ofstream os(a_dir + "/Sparks");
  if (!os.good()) {
    amrex::FileOpenFailed(a_dir + "/Sparks");
  }
  os.precision(17);
  // Per spark: name, state (dh, tau, deposited, last power and time of the
  // trapezoidal deposited energy, t0), then the inputs it came from
  for (int n = 0; n < m_n_sparks; ++n) {
    os << m_spark[n] << " " << m_spark_dh[n] << " " << m_spark_tau[n] << " "
       << m_spark_deposited[n] << " " << m_spark_last_power[n] << " "
       << m_spark_last_time[n] << " " << m_spark_t0[n];
    for (const amrex::Real x : sparkInputs(n)) {
      os << " " << x;
    }
    os << "\n";
  }
}

void
PeleLM::readSparkCheckpoint(const std::string& a_dir)
{
  const std::string file = a_dir + "/Sparks";
  if (m_n_sparks == 0 || !amrex::FileExists(file)) {
    return;
  }
  amrex::Vector<char> buf;
  amrex::ParallelDescriptor::ReadAndBcastFile(file, buf);
  std::istringstream is(buf.dataPtr());
  std::string line;
  while (std::getline(is, line)) {
    std::istringstream ls(line);
    std::string name;
    amrex::Real state[6];
    ls >> name;
    for (auto& x : state) {
      ls >> x;
    }
    amrex::Vector<amrex::Real> in;
    for (amrex::Real x = 0.0; ls >> x;) {
      in.push_back(x);
    }
    for (int n = 0; n < m_n_sparks; ++n) {
      if (m_spark[n] != name) {
        continue;
      }
      // Changed inputs (e.g. a spark moved, made hotter or later on
      // restart) start the spark afresh
      if (in != sparkInputs(n)) {
        amrex::Print() << m_spark[n]
                       << ": inputs changed since the checkpoint, "
                          "starting it afresh\n";
        continue;
      }
      m_spark_dh[n] = state[0];
      m_spark_tau[n] = state[1];
      m_spark_deposited[n] = state[2];
      m_spark_last_power[n] = state[3];
      m_spark_last_time[n] = state[4];
      m_spark_t0[n] = state[5];
    }
  }
}

void
PeleLM::addSpark(const TimeStamp a_timestamp, const int a_is_initIter)
{
  BL_PROFILE("PeleLM::addSpark()");
  const amrex::Real time = getTime(0, a_timestamp);
  const bool verb = m_spark_verbose > 1;
  // The t^n evaluation of a regular step
  const bool step_start = (a_timestamp == AmrOldTime) && (a_is_initIter == 0);
  for (int n = 0; n < m_n_sparks; ++n) {
    // Not frozen yet only while the spark is far off (limitDtForSparks
    // freezes it before the ramp): it then only sizes the activity window
    const amrex::Real tau = sparkTau(n, m_dt);
    const amrex::Real t0 = m_spark_t0[n];
    const amrex::Real t1 = t0 + m_spark_duration[n];
    // Power shape at this time (a point value). Without ext_sources_SDC the
    // t^n source is held over the step: use the exact step average instead,
    // so the deposited energy stays exact
    const bool step_average = step_start && !m_ext_sources_SDC;
    const amrex::Real p = step_average
                            ? (spark_power_integral(time + m_dt, t0, t1, tau) -
                               spark_power_integral(time, t0, t1, tau)) /
                                m_dt
                            : spark_power_shape(time, t0, t1, tau);
    // A step starting here may still overlap the spark even if p(t^n) = 0,
    // or end on a sharp switch-on: the energy must then be set (temperature
    // input) and counted
    const bool in_step =
      step_start && time < t1 + tau &&
      (time + m_dt > t0 - tau || (tau <= 0.0 && time + m_dt >= t0));
    const bool temp_input = m_spark_temp[n] > 0.0;
    // Deposited energy of a temperature spark with ext_sources_SDC:
    // trapezoidal in time over the powers at the step starts, closed here
    // one step late (its power depends on the density at each of them).
    // The first close (last time < 0) only starts the integral.
    auto close_step = [&](amrex::Real power) {
      if (m_spark_last_time[n] >= 0.0) {
        m_spark_deposited[n] +=
          0.5 * (m_spark_last_power[n] + power) * (time - m_spark_last_time[n]);
      }
      if (power <= 0.0 && m_spark_last_power[n] > 0.0 && m_spark_verbose > 0) {
        amrex::Print() << m_spark[n]
                       << " deposited energy: " << m_spark_deposited[n] << "\n";
      }
      m_spark_last_power[n] = power;
      m_spark_last_time[n] = time;
    };
    if (p <= 0.0 && !in_step) {
      if (step_start && temp_input && m_spark_last_power[n] > 0.0) {
        close_step(0.0);
      }
      if (verb) {
        amrex::Print() << m_spark[n] << " not active \n";
      }
      continue;
    }

    const amrex::Real radius = m_spark_radius[n];
    const MeshMapEvaluator mmap = m_map_eval;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> x0;
    bool in_domain = true;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      x0[d] = m_spark_location[n][d];
      const amrex::GeometryData gd0 = geom[0].data();
      in_domain =
        in_domain &&
        x0[d] + radius > mmap.x_phys_from_xi(d, gd0.ProbLo()[d], gd0) &&
        x0[d] - radius < mmap.x_phys_from_xi(d, gd0.ProbHi()[d], gd0);
    }
    if (!in_domain) {
      amrex::Warning(m_spark[n] + " not in domain!");
      continue;
    }

    // Edge width from the grid: width_cells x the physical cell size (largest
    // direction) at the spark centre, on the finest level whose grids hold
    // the centre.  The edge then always spans the same number of cells of
    // the grid resolving the spark; the normalisation below keeps the energy
    // independent of the width.
    int spark_lev = 0;
    amrex::Real dx_spark = 0.0;
    for (int lev = finest_level; lev >= 0; --lev) {
      const amrex::GeometryData gd = geom[lev].data();
      const amrex::Box& domain = geom[lev].Domain();
      amrex::IntVect idx;
      for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real xi = mmap.xi_from_x_phys(d, x0[d], gd);
        idx[d] = amrex::max(
          domain.smallEnd(d),
          amrex::min(
            domain.bigEnd(d), static_cast<int>(std::floor(
                                (xi - gd.ProbLo()[d]) / gd.CellSize()[d]))));
      }
      if (lev == 0 || grids[lev].contains(idx)) {
        spark_lev = lev;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
          dx_spark = amrex::max(dx_spark, mmap.dx_phys_cc(d, idx[d], gd));
        }
        break;
      }
    }
    const amrex::Real delta = (m_spark_width[n] > 0.0)
                                ? m_spark_width[n]
                                : m_spark_width_cells[n] * dx_spark;

    // Spark given as a temperature: the gas is heated at a fixed rate per
    // unit mass, dh / duration, with dh the mass-averaged enthalpy rise
    // <rho (h(T_spark, Y) - h(T, Y))> / <rho> that takes the gas inside the
    // radius from its state at ignition to the spark temperature.  Frozen at
    // ignition so the rate does not decay as the gas heats.  The power
    // density follows the local density, so the gas left in the kernel
    // reaches the spark temperature however much of it has expanded out (a
    // fixed power density would heat what is left exponentially).
    if (temp_input && m_spark_dh[n] < 0.0) {
      // {sum_in rho dh dV, sum_in rho dV, sum w rho dh dV, sum w rho dV,
      //  sum w rho cp dV, sum w rho cv dV, sum w dV}; the kernel-weighted
      // pair is the fallback when no cell centre lies inside the radius, and
      // the last three estimate the compression heating in a closed chamber
      // (cp, cv at the mean of the gas and spark temperatures).
      amrex::Real sums[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      auto const* leosparm = eos_parms.device_parm();
      for (int lev = 0; lev <= finest_level; ++lev) {
        const amrex::GeometryData gd = geom[lev].data();
        auto const& statema =
          getLevelDataPtr(lev, a_timestamp)->state.const_arrays();
        auto const& volma = m_cellVol[lev].const_arrays();
        const bool has_mask = lev != finest_level;
        auto const& maskma = has_mask ? m_coveredMask[lev]->const_arrays()
                                      : amrex::MultiArray4<int const>{};
        const amrex::Real spark_temp = m_spark_temp[n];
        auto r = amrex::ParReduce(
          amrex::TypeList<
            amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
            amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
            amrex::ReduceOpSum>{},
          amrex::TypeList<
            amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real,
            amrex::Real, amrex::Real>{},
          m_cellVol[lev], amrex::IntVect(0),
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
            -> amrex::GpuTuple<
              amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real,
              amrex::Real, amrex::Real> {
            const amrex::Real r_c = spark_distance(i, j, k, x0, mmap, gd);
            const amrex::Real w = spark_kernel(r_c, radius, delta);
            const amrex::Real in = (r_c < radius) ? 1.0 : 0.0;
            amrex::Real dV = volma[box_no](i, j, k);
            if (has_mask) {
              dV *= static_cast<amrex::Real>(maskma[box_no](i, j, k));
            }
            if (w <= 0.0 && in <= 0.0) {
              return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            }
            auto eos = pele::physics::PhysicsType::eos(leosparm);
            auto const& s = statema[box_no];
            const amrex::Real rho = s(i, j, k, DENSITY);
            amrex::Real Y[NUM_SPECIES];
            for (int ns = 0; ns < NUM_SPECIES; ++ns) {
              Y[ns] = s(i, j, k, FIRSTSPEC + ns) / rho;
            }
            amrex::Real h_spark = 0.0;
            amrex::Real h_gas = 0.0;
            eos.TY2H(spark_temp, Y, h_spark);
            eos.TY2H(s(i, j, k, TEMP), Y, h_gas);
            const amrex::Real q = rho * c2m::H(h_spark - h_gas);
            const amrex::Real T_mid = 0.5 * (s(i, j, k, TEMP) + spark_temp);
            amrex::Real cp = 0.0;
            amrex::Real cv = 0.0;
            eos.TY2Cp(T_mid, Y, cp);
            eos.TY2Cv(T_mid, Y, cv);
            return {
              in * q * dV,
              in * rho * dV,
              w * q * dV,
              w * rho * dV,
              w * rho * c2m::Cp(cp) * dV,
              w * rho * c2m::Cp(cv) * dV,
              w * dV};
          });
        const auto a = amrex::tupleToArray(r);
        for (int i = 0; i < 7; ++i) {
          sums[i] += a[i];
        }
      }
      amrex::ParallelDescriptor::ReduceRealSum(sums, 7);
      amrex::Real dh_mean = 0.0;
      if (sums[1] > 0.0) {
        dh_mean = sums[0] / sums[1];
      } else if (sums[3] > 0.0) {
        dh_mean = sums[2] / sums[3];
      }
      m_spark_dh[n] = amrex::max(amrex::Real(0.0), dh_mean);
      if (dh_mean <= 0.0) {
        amrex::Warning(
          m_spark[n] + ": gas inside the radius is already at or above the "
                       "spark temperature; no energy added");
      }
      if (time > t0 - tau) {
        amrex::Warning(
          m_spark[n] + ": enthalpy rise evaluated after the spark started "
                       "(restart during the spark?); it is based on the "
                       "current state");
      }
      if (m_spark_verbose > 0) {
        amrex::Print() << m_spark[n]
                       << " enthalpy rise [J/kg]: " << m_spark_dh[n] << "\n";
      }
      // Closed chamber: the spark raises p0 by about (gamma - 1) E / V, and
      // the compression heats the kernel gas by about dp0 / (rho cp) on top
      // of the requested rise dh / cp, a fraction (gamma - 1) V_kernel / V
      // of it (exact for a kernel filling the chamber with no flow; more for
      // kernel gas that expands, as it is less dense)
      if (
        m_closed_chamber != 0 && m_uncoveredVol > 0.0 && sums[5] > 0.0 &&
        m_spark_dh[n] > 0.0) {
        const amrex::Real gamma = sums[4] / sums[5];
        const amrex::Real rise = m_spark_dh[n] * sums[3] / sums[4];
        const amrex::Real overshoot =
          (gamma - 1.0) * sums[6] / m_uncoveredVol * rise;
        if (m_spark_verbose > 0) {
          amrex::Print() << m_spark[n]
                         << " closed chamber compression heating estimate [K]: "
                         << overshoot << "\n";
        }
        if (overshoot > 0.05 * rise) {
          amrex::Warning(
            m_spark[n] +
            ": closed chamber: the pressure rise of a spark this " +
            "large heats the gas by about " + std::to_string(overshoot) +
            " K beyond its temp (a rise of " + std::to_string(rise) +
            " K); use an energy input to set the energy instead");
        }
      }
    }
    if ((temp_input ? m_spark_dh[n] : m_spark_energy[n]) <= 0.0) {
      continue;
    }
    // A kernel that is mostly edge is under-resolved: little of it gets the
    // full power, and what does loses its heat to the edge
    if (
      (m_spark_edge_warned[n] == 0) &&
      amrex::Math::pi<amrex::Real>() * delta > radius) {
      m_spark_edge_warned[n] = 1;
      amrex::Warning(
        m_spark[n] + ": the smoothed edge spans more than half the radius; "
                     "refine the spark region or lower width_cells / width");
    }

    // Kernel on the composite grid (only needed while the power is on)
    amrex::Vector<amrex::MultiFab> kernel(finest_level + 1);
    if (p > 0.0) {
      for (int lev = 0; lev <= finest_level; ++lev) {
        kernel[lev].define(
          grids[lev], dmap[lev], 1, 0, amrex::MFInfo(), Factory(lev));
        auto const& kma = kernel[lev].arrays();
        const amrex::GeometryData gd = geom[lev].data();
        amrex::ParallelFor(
          kernel[lev],
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
            kma[box_no](i, j, k) = spark_kernel(
              spark_distance(i, j, k, x0, mmap, gd), radius, delta);
          });
      }
    }

    if (temp_input) {
      // Source [W/m^3]: rho x kernel x power shape x dh / duration
      const amrex::Real coef = m_spark_dh[n] / m_spark_duration[n] * p;
      if (step_start) {
        // Deposited energy: the power is coef x the kernel-weighted mass,
        // integrated over the composite (uncovered) grid
        amrex::Real power = 0.0;
        if (p > 0.0) {
          amrex::Vector<amrex::MultiFab> rho_w(finest_level + 1);
          for (int lev = 0; lev <= finest_level; ++lev) {
            rho_w[lev].define(
              grids[lev], dmap[lev], 1, 0, amrex::MFInfo(), Factory(lev));
            amrex::MultiFab::Copy(rho_w[lev], kernel[lev], 0, 0, 1, 0);
            amrex::MultiFab::Multiply(
              rho_w[lev], getLevelDataPtr(lev, a_timestamp)->state, DENSITY, 0,
              1, 0);
          }
          power = coef * MFSum(amrex::GetVecOfConstPtrs(rho_w), 0);
        }
        if (m_ext_sources_SDC) {
          close_step(power);
        } else {
          // The t^n source is held over the step
          m_spark_deposited[n] += power * m_dt;
          if (
            time < t1 + tau && time + m_dt >= t1 + tau && m_spark_verbose > 0) {
            amrex::Print() << m_spark[n]
                           << " deposited energy: " << m_spark_deposited[n]
                           << "\n";
          }
        }
      }
      if (p <= 0.0) {
        continue;
      }
      if (verb) {
        amrex::Print() << m_spark[n] << " active on level " << spark_lev
                       << ", edge width " << delta << ", power fraction " << p
                       << "\n";
      }
      for (int lev = 0; lev <= finest_level; ++lev) {
        auto const& extma = m_extSource[lev]->arrays();
        auto const& kma = kernel[lev].const_arrays();
        auto const& statema =
          getLevelDataPtr(lev, a_timestamp)->state.const_arrays();
        amrex::ParallelFor(
          kernel[lev],
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
            const amrex::Real w = kma[box_no](i, j, k);
            if (w > 0.0) {
              extma[box_no](i, j, k, RHOH) +=
                coef * w * statema[box_no](i, j, k, DENSITY);
            }
          });
      }
      amrex::Gpu::streamSynchronize(); // before the kernel is freed
      continue;
    }

    // Spark given as an energy: a fixed power density in a fixed region.
    // Deposited energy as the scalar update sees it: trapezoidal with
    // ext_sources_SDC, else the step average over the step
    if (step_start) {
      const amrex::Real p_end =
        m_ext_sources_SDC ? spark_power_shape(time + m_dt, t0, t1, tau) : p;
      m_spark_deposited[n] +=
        m_spark_energy[n] / m_spark_duration[n] * m_dt * 0.5 * (p + p_end);
      if (time < t1 + tau && time + m_dt >= t1 + tau && m_spark_verbose > 0) {
        amrex::Print() << m_spark[n]
                       << " deposited energy: " << m_spark_deposited[n]
                       << ", target " << m_spark_energy[n] << ", rel. error "
                       << m_spark_deposited[n] / m_spark_energy[n] - 1.0
                       << "\n";
      }
    }
    if (p <= 0.0) {
      continue;
    }
    // Discrete integral of the kernel over the composite (uncovered) grid,
    // so the deposited power is exactly energy / duration whatever the
    // resolution and edge width.
    const amrex::Real kernel_sum = MFSum(amrex::GetVecOfConstPtrs(kernel), 0);
    if (kernel_sum <= 0.0) {
      amrex::Warning(m_spark[n] + " not resolved by any cell!");
      continue;
    }
    // Source [W/m^3]: power at this time x kernel / kernel integral
    const amrex::Real coef =
      m_spark_energy[n] / m_spark_duration[n] * p / kernel_sum;
    if (verb) {
      amrex::Print() << m_spark[n] << " active on level " << spark_lev
                     << ", edge width " << delta << ", power fraction " << p
                     << ", kernel integral " << kernel_sum << "\n";
    }
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& extma = m_extSource[lev]->arrays();
      auto const& kma = kernel[lev].const_arrays();
      amrex::ParallelFor(
        kernel[lev],
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
          const amrex::Real w = kma[box_no](i, j, k);
          if (w > 0.0) {
            extma[box_no](i, j, k, RHOH) += coef * w;
          }
        });
    }
    amrex::Gpu::streamSynchronize(); // before the kernel is freed
  }
}

// Manifold model - dissipation rate sources for variances
void
PeleLM::addScalarVarianceSources(const TimeStamp a_timestamp)
{
  BL_PROFILE("PeleLM::addScalarVarianceSources");
  // no scalar dissipation sources if not using a manifold model
#ifndef USE_MANIFOLD_EOS
  amrex::ignore_unused(a_timestamp);
#else

  if (m_add_variance_sources) {
    auto const& leosparm = eos_parms.host_parm();

    // Determine if we have any scalar variances that need sources added
    // Could be moved elsewhere to not do every timestep
    int nvariances = 0;
    int var_of_scalar = -1;
    for (int n = 0; n < MANIFOLD_DIM; ++n) {
      if (leosparm.is_variance_of[n] >= 0) {
        if (!m_do_les) {
          amrex::Abort(
            "PeleLM::addScalarVarianceSources(): cannot add a "
            "scalar dissipation without an active LES model");
        }
        nvariances += 1;
        var_of_scalar = FIRSTSPEC + leosparm.is_variance_of[n];
      }
    }

    if (nvariances > 1) {
      amrex::Abort(
        "PeleLM::addScalarVarianceSources(): currently we only support "
        "manifold models with 0 or 1 variances");
    } else if (nvariances > 0) {

      // Compute scalar gradients (no need to average down here)
      constexpr int do_avgDown = 0;
      auto bcRecScalar = fetchBCRecArray(var_of_scalar, 1);
      constexpr int nGrow = 0; // No need for ghost face on fluxes
      amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> grad_fc(
        finest_level + 1);
      for (int lev = 0; lev <= finest_level; ++lev) {
        const auto& ba = grids[lev];
        const auto& factory = Factory(lev);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          grad_fc[lev][idim].define(
            amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)),
            dmap[lev], 1, nGrow, amrex::MFInfo(), factory);
          grad_fc[lev][idim].setVal(0.0); // Required?
        }
      }
      getDiffusionOp()->computeGradient(
        GetVecOfArrOfPtrs(grad_fc), {},
        GetVecOfConstPtrs(getStateVect(a_timestamp)), {}, bcRecScalar[0],
        do_avgDown, var_of_scalar);

      constexpr amrex::Real fact =
        0.5 / static_cast<amrex::Real>(AMREX_SPACEDIM);
      const amrex::Real C_chi = m_les_c_chi;
      const amrex::Real ScInv = m_Schmidt_inv;

      // Add in Production and Dissipation source terms for subfilter variances
      for (int lev = 0; lev <= finest_level; ++lev) {

        auto* ldata_p = getLevelDataPtr(lev, a_timestamp);

        // Require the turbulent viscosity to be pre-computed
        // it always is stored at AmrOldTime, so we just use that
        // We need cell-centered mu_t but have it at faces
        // The simple interpolation below probably isn't valid for EB
#ifdef AMREX_USE_EB
        amrex::Abort(
          "PeleLM::addScalarVarianceSources(): this is not supported with "
          "EB");
#endif
        // l_scale will also need modification for EB
        const amrex::Real vol = AMREX_D_TERM(
          geom[lev].CellSize(0), *geom[lev].CellSize(1),
          *geom[lev].CellSize(2));
        const amrex::Real l_scale =
          AMREX_D_PICK(vol, std::sqrt(vol), std::cbrt(vol));
        const amrex::Real inv_l_scale2 = 1.0 / (l_scale * l_scale);

        for (int n = 0; n < MANIFOLD_DIM; ++n) {
          if (leosparm.is_variance_of[n] >= 0) {

            AMREX_D_TERM(
              auto const& mut_arr_x =
                m_leveldata_old[lev]->visc_turb_fc[0].const_arrays();
              , auto const& mut_arr_y =
                  m_leveldata_old[lev]->visc_turb_fc[1].const_arrays();
              , auto const& mut_arr_z =
                  m_leveldata_old[lev]->visc_turb_fc[2].const_arrays();)
            AMREX_D_TERM(
              auto const& gx = grad_fc[lev][0].const_arrays();
              , auto const& gy = grad_fc[lev][1].const_arrays();
              , auto const& gz = grad_fc[lev][2].const_arrays();)
            auto const& extma = m_extSource[lev]->arrays();
            auto const& statema = ldata_p->state.const_arrays();

            amrex::ParallelFor(
              *m_extSource[lev], [extma, statema, n, C_chi, ScInv, inv_l_scale2,
                                  mut_arr_x, gx, mut_arr_y, gy
#if (AMREX_SPACEDIM == 3)
                                  ,
                                  mut_arr_z, gz
#endif
            ] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
                // Subfilter Scalar Dissipation: Linear Relaxation model
                // rho chi_sgs = C_chi * mu_t / Delta^2 * Variance
                const amrex::Real mu_t =
                  fact *
                  (AMREX_D_TERM(
                    mut_arr_x[bx](i, j, k) + mut_arr_x[bx](i + 1, j, k),
                    +mut_arr_y[bx](i, j, k) + mut_arr_y[bx](i, j + 1, k),
                    +mut_arr_z[bx](i, j, k) + mut_arr_z[bx](i, j, k + 1)));

                extma[bx](i, j, k, FIRSTSPEC + n) -=
                  C_chi * mu_t * inv_l_scale2 *
                  statema[bx](i, j, k, FIRSTSPEC + n);

                // Production term (w/ Smagorinsky closure for turbulent flux)
                // -2 (rho <u_j C> - rho <u_j><C>) d<C>/dx_j
                // = 2 *mu_t/Sc_t * d<C>/dx_j * d<C>/dx_j
                const amrex::Real mu_grad2 =
                  fact *
                  (AMREX_D_TERM(
                    mut_arr_x[bx](i, j, k) * gx[bx](i, j, k) * gx[bx](i, j, k) +
                      mut_arr_x[bx](i + 1, j, k) * gx[bx](i + 1, j, k) *
                        gx[bx](i + 1, j, k),
                    +mut_arr_y[bx](i, j, k) * gy[bx](i, j, k) *
                        gy[bx](i, j, k) +
                      mut_arr_y[bx](i, j + 1, k) * gy[bx](i, j + 1, k) *
                        gy[bx](i, j + 1, k),
                    +mut_arr_z[bx](i, j, k) * gz[bx](i, j, k) *
                        gz[bx](i, j, k) +
                      mut_arr_z[bx](i, j, k + 1) * gz[bx](i, j, k + 1) *
                        gz[bx](i, j, k + 1)));

                extma[bx](i, j, k, FIRSTSPEC + n) += 2.0 * ScInv * mu_grad2;
              });
          }
        }
      }
      amrex::Gpu::streamSynchronize();
    }
  }
#endif
}

// Calculate additional external sources (soot, radiation, user defined, etc.)
// at t^n. With ext_sources_SDC, also keep S^n and its frozen part in diffData
// for the SDC re-evaluations.
void
PeleLM::getExternalSources(
  const int is_initIter,
  const PeleLM::TimeStamp a_timestamp_old,
  const PeleLM::TimeStamp a_timestamp_new,
  const std::unique_ptr<AdvanceDiffData>& diffData)
{
  if (!m_ext_sources_SDC) {
    assembleExternalSources(
      is_initIter, a_timestamp_old, a_timestamp_new, nullptr);
    return;
  }

  // extSrc_n/np1 are allocated with diffData; the frozen snapshot only
  // when a frozen source is active
  auto& frozen = diffData->extSrc_frozen;
  AMREX_ASSERT(frozen.empty() && !diffData->extSrc_n.empty());
  // m_extSource is zero on entry: snapshot the frozen part on its own
  if (addFrozenExternalSources(is_initIter, a_timestamp_old)) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto& ext = *m_extSource[lev];
      frozen.emplace_back(
        grids[lev], dmap[lev], NVAR, ext.nGrowVect(), amrex::MFInfo(),
        *m_factory[lev]);
      std::swap(frozen[lev], ext);
      ext.setVal(0.0);
    }
  }
  assembleExternalSources(
    is_initIter, a_timestamp_old, a_timestamp_new, &frozen);
  // extSrc_np1 is filled by the first updateExternalSourcesSDC
  for (int lev = 0; lev <= finest_level; ++lev) {
    const auto& ext = *m_extSource[lev];
    amrex::MultiFab::Copy(
      diffData->extSrc_n[lev], ext, 0, 0, NVAR, ext.nGrowVect());
  }
}

// Spray advances its own particles (MKD), soot integrates its source over dt
// internally and radiation needs a global solve, so these are only evaluated
// once per step, from t^n. Returns whether any of them is active.
bool
PeleLM::addFrozenExternalSources(
  const int is_initIter, const PeleLM::TimeStamp a_timestamp)
{
  amrex::ignore_unused(is_initIter, a_timestamp);
  bool added = false;
#ifdef PELE_USE_SPRAY
  if (is_initIter == 0) {
    SprayMKD(m_cur_time, m_dt);
    added = added || do_spray_particles;
  }
#endif
#ifdef PELE_USE_SOOT
  if (do_soot_solve) {
    computeSootSource(a_timestamp, m_dt);
    added = true;
  }
#endif
#ifdef PELE_USE_RADIATION
  if (do_rad_solve) {
    BL_PROFILE_VAR("PeleLM::advance::rad", PLM_RAD);
    computeRadSource(a_timestamp);
    BL_PROFILE_VAR_STOP(PLM_RAD);
    added = true;
  }
#endif
  return added;
}

// divU for the initial projection(s), with the external sources already
// active at t^0. Otherwise u^0 misses the flow they drive, and the velocity
// advection of the first step imprints an O(dt) error that the projections
// do not remove. Only the sources that can be evaluated at an instant are
// included; the spray, soot and radiation sources span a step. The variance
// sources need the turbulent viscosity at the old time, which is not set up
// yet.
void
PeleLM::calcInitDivU(const amrex::Real a_dt)
{
  constexpr int is_initialization = 1;
  constexpr int computeDiffusionTerm = 1;
  constexpr int do_avgDown = 1;
  // Light version of the diffusion data container
  auto diffData = std::make_unique<AdvanceDiffData>(
    finest_level, grids, dmap, m_factory, m_use_wbar, m_use_soret, m_nAux,
    is_initialization);

  for (int lev = 0; lev <= finest_level; ++lev) {
    m_extSource[lev]->setVal(0.0);
  }
  if (m_n_sparks > 0) {
    addSpark(AmrNewTime);
  }
  addUserExternalSources(AmrNewTime, AmrNewTime, a_dt);

  calcDivU(
    is_initialization, computeDiffusionTerm, do_avgDown, AmrNewTime, diffData,
    GetVecOfConstPtrs(m_extSource));
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_extSource[lev]->setVal(0.0);
  }
}

// ProblemSpecificFunctions::modify_ext_sources on every level
void
PeleLM::addUserExternalSources(
  const PeleLM::TimeStamp a_timestamp_eval,
  const PeleLM::TimeStamp a_timestamp_new,
  const amrex::Real a_dt)
{
  if (!m_user_defined_ext_sources) {
    return;
  }
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto* ldata_p_eval = getLevelDataPtr(lev, a_timestamp_eval);
    auto* ldata_p_new = getLevelDataPtr(lev, a_timestamp_new);
    ProblemSpecificFunctions::modify_ext_sources(
      getTime(lev, a_timestamp_eval), a_dt, ldata_p_eval->state,
      ldata_p_new->state, m_extSource[lev], geom[lev].data(), prob_parm_d);
  }
}

// Add the external sources evaluated from the a_timestamp_eval state into
// m_extSource. a_frozen: nullptr computes the frozen sources, otherwise its
// (possibly empty) stored snapshot is added instead.
void
PeleLM::assembleExternalSources(
  const int is_initIter,
  const PeleLM::TimeStamp a_timestamp_eval,
  const PeleLM::TimeStamp a_timestamp_new,
  const amrex::Vector<amrex::MultiFab>* a_frozen)
{
  if (m_n_sparks > 0) {
    addSpark(a_timestamp_eval, is_initIter);
  }
  if (a_frozen == nullptr) {
    addFrozenExternalSources(is_initIter, a_timestamp_eval);
  } else if (!a_frozen->empty()) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Add(
        *m_extSource[lev], (*a_frozen)[lev], 0, 0, NVAR,
        m_extSource[lev]->nGrowVect());
    }
  }
  addScalarVarianceSources(a_timestamp_eval);
  addUserExternalSources(a_timestamp_eval, a_timestamp_new, m_dt);
}

// ext_sources_SDC: S^{n+1,k} from the new state into diffData->extSrc_np1,
// and m_extSource <- 0.5 (S^n + S^{n+1,k})
void
PeleLM::updateExternalSourcesSDC(
  const std::unique_ptr<AdvanceDiffData>& diffData)
{
  BL_PROFILE("PeleLMeX::updateExternalSourcesSDC()");
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_extSource[lev]->setVal(0.0);
  }
  assembleExternalSources(0, AmrNewTime, AmrNewTime, &diffData->extSrc_frozen);
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto& ext = *m_extSource[lev];
    std::swap(ext, diffData->extSrc_np1[lev]);
    amrex::MultiFab::LinComb(
      ext, 0.5, diffData->extSrc_n[lev], 0, 0.5, diffData->extSrc_np1[lev], 0,
      0, NVAR, ext.nGrowVect());
  }
}
