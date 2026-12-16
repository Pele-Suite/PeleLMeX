#include <PeleLMeX.H>
#include <PeleLMeX_K.H>
#ifdef PELE_USE_PLASMA
#include <PeleLMeX_EF_Constants.H>
#endif

void
PeleLM::advanceChemistry(
  const std::unique_ptr<AdvanceAdvData>& advData, bool a_check_negY)
{
  BL_PROFILE("PeleLMeX::advanceChemistry()");

  for (int lev = finest_level; lev >= 0; --lev) {
    if (lev != finest_level) {
      advanceChemistryBAChem(lev, m_dt, advData->Forcing[lev]);
    } else {
      // If we defined a new BA for chem on finest level, use that instead of
      // the default one
      if (m_max_grid_size_chem.min() > 0) {
        advanceChemistryBAChem(lev, m_dt, advData->Forcing[lev]);
      } else {
        advanceChemistry(lev, m_dt, advData->Forcing[lev]);
      }
    }
    if (m_max_step_retries > 0 && checkChemistryFailure(lev, a_check_negY)) {
      m_step_failed = true;
      return;
    }
  }
}

// Did the chemistry integration on this level fail?  The integrator marks a
// failed cell with a negative function count (CVODE with
// cvode.abort_on_failure = 0); with a_check_negY, a cell with a mass fraction
// below -peleLM.step_reject_negY after the integration counts as failed too
// (not with the manifold EOS, whose variables are not mass fractions).  Cells
// covered by a finer level and fully EB-covered boxes are skipped: the
// chemistry does not update them (nor does floorSpecies, in the latter).
// Reports the worst failed cell of each rank; returns the same on all ranks.
bool
PeleLM::checkChemistryFailure(int lev, bool a_check_negY)
{
  BL_PROFILE("PeleLMeX::checkChemistryFailure()");
  auto* ldataOld_p = getLevelDataPtr(lev, AmrOldTime);
  auto* ldataNew_p = getLevelDataPtr(lev, AmrNewTime);
  auto* ldataR_p = getLevelDataReactPtr(lev);
#ifdef USE_MANIFOLD_EOS
  amrex::ignore_unused(a_check_negY);
  const amrex::Real negY = 0.0;
#else
  const amrex::Real negY = a_check_negY ? m_step_reject_negY : 0.0;
#endif
  const bool masked = (lev != finest_level);
  const auto is_covered =
    coveredBoxes(ldataR_p->functC, amrex::IntVect(0), &ldataNew_p->state);

  auto const& fca = ldataR_p->functC.const_arrays();
  auto const& sa = ldataNew_p->state.const_arrays();
  auto const& ma = masked ? m_coveredMask[lev]->const_arrays()
                          : amrex::MultiArray4<int const>{};
  amrex::Long nfail = amrex::ParReduce(
    amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
    ldataR_p->functC, amrex::IntVect(0),
    [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept
      -> amrex::GpuTuple<amrex::Long> {
      if (is_covered[box_no] != 0 || (masked && ma[box_no](i, j, k) == 0)) {
        return {0};
      }
      bool bad = fca[box_no](i, j, k) < 0.0;
      if (!bad && negY > 0.0) {
        amrex::Real rho = 0.0;
        pele::physics::PhysicsType::eos_type::RY2R(
          sa[box_no].cellData(i, j, k), rho, FIRSTSPEC);
        for (int n = 0; n < NUM_SPECIES; ++n) {
          bad = bad || (sa[box_no](i, j, k, FIRSTSPEC + n) < -negY * rho);
        }
      }
      return {bad ? 1 : 0};
    });

  amrex::Long ncvode = 0;
  if (nfail > 0) {
    // Rare path: find the worst failed cell of this rank on the host.  On
    // GPU, CVODE integrates a box as one system and a failure flags every
    // cell of it: report the most negative mass fraction, else the hottest
    // cell, rather than the first flagged one.
    const amrex::GeometryData gd = geom[lev].data();
    bool found = false;
    bool w_cvode = false;
    amrex::Real w_ymin = 0.0;
    amrex::Real w_T = 0.0;
    amrex::IntVect w_iv;
    for (amrex::MFIter mfi(ldataR_p->functC); mfi.isValid(); ++mfi) {
      if (isCoveredBox(ldataNew_p->state, mfi)) {
        continue;
      }
      const amrex::Box& bx = mfi.validbox();
      amrex::FArrayBox fc_h(bx, 1, amrex::The_Pinned_Arena());
      fc_h.copy<amrex::RunOn::Device>(ldataR_p->functC[mfi], bx);
      amrex::FArrayBox T_h(bx, 1, amrex::The_Pinned_Arena());
      T_h.copy<amrex::RunOn::Device>(ldataOld_p->state[mfi], TEMP, 0, 1);
#ifndef USE_MANIFOLD_EOS
      amrex::FArrayBox rY_h(bx, NUM_SPECIES, amrex::The_Pinned_Arena());
      rY_h.copy<amrex::RunOn::Device>(
        ldataNew_p->state[mfi], FIRSTSPEC, 0, NUM_SPECIES);
#endif
      amrex::IArrayBox m_h;
      if (masked) {
        m_h.resize(bx, 1, amrex::The_Pinned_Arena());
        m_h.copy<amrex::RunOn::Device>((*m_coveredMask[lev])[mfi], bx);
      }
      amrex::Gpu::streamSynchronize();
      auto const& msk = masked ? m_h.const_array() : amrex::Array4<int const>{};
      auto const& fc = fc_h.const_array();
      auto const& T = T_h.const_array();
#ifndef USE_MANIFOLD_EOS
      auto const& rY = rY_h.const_array();
#endif
      amrex::LoopOnCpu(bx, [&](int i, int j, int k) {
        if (masked && msk(i, j, k) == 0) {
          return;
        }
        amrex::Real ymin = 0.0;
#ifndef USE_MANIFOLD_EOS
        // (The manifold variables are not mass fractions: no min Y there)
        amrex::Real rho = 0.0;
        pele::physics::PhysicsType::eos_type::RY2R(rY.cellData(i, j, k), rho);
        for (int n = 0; n < NUM_SPECIES; ++n) {
          ymin = amrex::min(ymin, rY(i, j, k, n) / rho);
        }
#endif
        const bool cv = fc(i, j, k) < 0.0;
        const bool ny = negY > 0.0 && ymin < -negY;
        if (!cv && !ny) {
          return;
        }
        ncvode += cv ? 1 : 0;
        // Worse: a clearly negative mass fraction, then the lower one, then
        // the hotter cell (only the hotter cell with the manifold EOS, where
        // ymin and negY are 0)
        const bool w_neg = found && w_ymin < -negY;
        const bool c_neg = ymin < -negY;
        bool worse = !found;
        if (!worse) {
          if (c_neg != w_neg) {
            worse = c_neg;
          } else if (c_neg) {
            worse = ymin < w_ymin;
          } else {
            worse = T(i, j, k) > w_T;
          }
        }
        if (worse) {
          found = true;
          w_cvode = cv;
          w_ymin = ymin;
          w_T = T(i, j, k);
          w_iv = amrex::IntVect(AMREX_D_DECL(i, j, k));
        }
      });
    }
    if (found) {
      amrex::AllPrint() << "CHEMFAIL " << (w_cvode ? "cvode" : "negY")
#ifndef USE_MANIFOLD_EOS
                        << " min Y " << w_ymin
#endif
                        << " lev " << lev << " SDC iter " << m_sdcIter
                        << " cell " << w_iv << " at ("
                        << AMREX_D_TERM(
                             m_map_eval.x_phys_cc(0, w_iv[0], gd),
                             << ", " << m_map_eval.x_phys_cc(1, w_iv[1], gd),
                             << ", " << m_map_eval.x_phys_cc(2, w_iv[2], gd))
                        << ") T^n " << w_T << " (" << nfail
                        << " cells flagged on this rank, " << ncvode
                        << " by CVODE)\n";
    }
  }
  amrex::ParallelDescriptor::ReduceLongSum({nfail, ncvode});
  if (nfail > 0) {
    amrex::Print() << " Chemistry integration failed in " << nfail
                   << " cells on level " << lev << " (step " << m_nstep
                   << ", SDC iter " << m_sdcIter << ", dt " << m_dt;
#ifdef AMREX_USE_GPU
    if (ncvode > 0) {
      amrex::Print() << "; on GPU every cell of a failed CVODE batch counts";
    }
#endif
    amrex::Print() << ")\n";
  }
  return nfail > 0;
}

// This advanceChemistry is called on the finest level
// It works with the AmrCore BoxArray and do not involve ParallelCopy
void
PeleLM::advanceChemistry(
  const int lev, const amrex::Real a_dt, amrex::MultiFab& a_extForcing)
{
  BL_PROFILE("PeleLMeX::advanceChemistry_Lev" + std::to_string(lev) + "()");

  auto* ldataOld_p = getLevelDataPtr(lev, AmrOldTime);
  auto* ldataNew_p = getLevelDataPtr(lev, AmrNewTime);
  auto* ldataR_p = getLevelDataReactPtr(lev);

  // Setup EB-covered cells mask
  amrex::iMultiFab mask(grids[lev], dmap[lev], 1, 0);
#ifdef AMREX_USE_EB
  getCoveredIMask(lev, mask);
#else
  mask.setVal(1);
#endif

  amrex::MFItInfo mfi_info;
  if (amrex::Gpu::notInLaunchRegion()) {
    mfi_info.EnableTiling().SetDynamic(true);
  }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
  for (amrex::MFIter mfi(ldataNew_p->state, mfi_info); mfi.isValid(); ++mfi) {
    const amrex::Box& bx = mfi.tilebox();
    // Fully EB-covered box: no chemistry, the reaction term there is unused
    if (isCoveredBox(ldataNew_p->state, mfi)) {
      continue;
    }
    auto const& rhoY_o = ldataOld_p->state.const_array(mfi, FIRSTSPEC);
    auto const& rhoH_o = ldataOld_p->state.const_array(mfi, RHOH);
    auto const& temp_o = ldataOld_p->state.const_array(mfi, TEMP);
    auto const& rhoY_n = ldataNew_p->state.array(mfi, FIRSTSPEC);
    auto const& rhoH_n = ldataNew_p->state.array(mfi, RHOH);
    auto const& temp_n = ldataNew_p->state.array(mfi, TEMP);
    auto const& extF_rhoY = a_extForcing.array(mfi, 0);
    auto const& extF_rhoH = a_extForcing.array(mfi, NUM_SPECIES);
    auto const& fcl = ldataR_p->functC.array(mfi);
    auto const& mask_arr = mask.array(mfi);

    // Reset new to old and convert MKS -> CGS
    amrex::ParallelFor(
      bx, NUM_SPECIES,
      [rhoY_o, rhoY_n,
       extF_rhoY] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        rhoY_n(i, j, k, n) = m2c::Rho(rhoY_o(i, j, k, n));
        extF_rhoY(i, j, k, n) = m2c::Rho(extF_rhoY(i, j, k, n));
        ;
      });
    amrex::ParallelFor(
      bx, [temp_n, temp_o, rhoH_n, rhoH_o,
           extF_rhoH] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        temp_n(i, j, k) = temp_o(i, j, k);
        rhoH_n(i, j, k) = m2c::RhoH(rhoH_o(i, j, k));
        extF_rhoH(i, j, k) = m2c::RhoH(extF_rhoH(i, j, k));
      });

#ifdef PELE_USE_PLASMA
    // Pass nE -> rhoY_e & FnE -> FrhoY_e
    auto const& nE_o = ldataOld_p->state.const_array(mfi, NE);
    auto const& FnE = a_extForcing.array(mfi, NUM_SPECIES + 1);
    auto const& rhoYe_n = ldataNew_p->state.array(mfi, FIRSTSPEC + E_ID);
    auto const& FrhoYe = a_extForcing.array(mfi, E_ID);
    auto eos = pele::physics::PhysicsType::eos(&eos_parms.host_parm());
    amrex::Real mwt[NUM_SPECIES] = {0.0};
    eos.molecular_weight(mwt);
    amrex::ParallelFor(
      bx, [rhoYe_n, nE_o, mwt, FrhoYe,
           FnE] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        rhoYe_n(i, j, k) = nE_o(i, j, k) / Na * mwt[E_ID] * 1.0e-6;
        FrhoYe(i, j, k) = FnE(i, j, k) / Na * mwt[E_ID] * 1.0e-6;
      });
#endif

    amrex::Real dt_incr = a_dt;
    amrex::Real time_chem = 0;
    /* Solve */
    m_reactor->react(
      bx, rhoY_n, extF_rhoY, temp_n, rhoH_n, extF_rhoH, fcl, mask_arr, dt_incr,
      time_chem
#ifdef AMREX_USE_GPU
      ,
      amrex::Gpu::gpuStream()
#endif
    );

    // Convert CGS -> MKS
    amrex::ParallelFor(
      bx, NUM_SPECIES,
      [rhoY_n,
       extF_rhoY] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        rhoY_n(i, j, k, n) = c2m::Rho(rhoY_n(i, j, k, n));
        extF_rhoY(i, j, k, n) = c2m::Rho(extF_rhoY(i, j, k, n));
      });
    amrex::ParallelFor(
      bx, [rhoH_n, extF_rhoH] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        rhoH_n(i, j, k) = c2m::RhoH(rhoH_n(i, j, k));
        extF_rhoH(i, j, k) = c2m::RhoH(extF_rhoH(i, j, k));
      });
#ifdef PELE_USE_PLASMA
    // rhoY_e -> nE and set rhoY_e to zero
    auto const& nE_n = ldataNew_p->state.array(mfi, NE);
    amrex::Real invmwt[NUM_SPECIES] = {0.0};
    eos.inv_molecular_weight(invmwt);
    amrex::ParallelFor(
      bx, [nE_n, rhoYe_n, invmwt,
           extF_rhoY] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        nE_n(i, j, k) = rhoYe_n(i, j, k) * Na * invmwt[E_ID] * 1.0e3;
        rhoYe_n(i, j, k) = 0.0;
        extF_rhoY(i, j, k, E_ID) = 0.0;
      });
#endif

#ifdef AMREX_USE_GPU
    amrex::Gpu::Device::streamSynchronize();
#endif
  }

  // Set reaction term

  auto const& state_o_ma = ldataOld_p->state.const_arrays();
  auto const& state_n_ma = ldataNew_p->state.const_arrays();
  auto const& extF_ma = a_extForcing.const_arrays();
  auto const& rhoYdot_ma = ldataR_p->I_R.arrays();
  const amrex::Real dt_inv = 1.0 / a_dt;
  const auto is_covered = coveredBoxes(ldataNew_p->state, amrex::IntVect(0));
  amrex::ParallelFor(
    ldataNew_p->state, amrex::IntVect(0), NUM_SPECIES,
    [is_covered, state_o_ma, state_n_ma, extF_ma, rhoYdot_ma,
     dt_inv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
      if (is_covered[box_no] != 0) {
        return;
      }
      amrex::Array4<amrex::Real const> rhoY_o(state_o_ma[box_no], FIRSTSPEC);
      amrex::Array4<amrex::Real const> rhoY_n(state_n_ma[box_no], FIRSTSPEC);
      rhoYdot_ma[box_no](i, j, k, n) =
        -(rhoY_o(i, j, k, n) - rhoY_n(i, j, k, n)) * dt_inv -
        extF_ma[box_no](i, j, k, n);
    });
#ifdef PELE_USE_PLASMA
  amrex::ParallelFor(
    ldataNew_p->state,
    [is_covered, state_n_ma, state_o_ma, extF_ma, rhoYdot_ma,
     dt_inv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      if (is_covered[box_no] != 0) {
        return;
      }
      amrex::Array4<amrex::Real const> nE_o(state_o_ma[box_no], NE);
      amrex::Array4<amrex::Real const> nE_n(state_n_ma[box_no], NE);
      amrex::Array4<amrex::Real const> FnE(extF_ma[box_no], NUM_SPECIES + 1);
      amrex::Array4<amrex::Real> nEdot(rhoYdot_ma[box_no], NUM_SPECIES);
      nEdot(i, j, k) = -(nE_o(i, j, k) - nE_n(i, j, k)) * dt_inv - FnE(i, j, k);
    });
#endif
  amrex::Gpu::streamSynchronize();
}

// This advanceChemistry works with BoxArrays built such that each box
// is either covered or uncovered and chem. integrator is called only
// on uncovered boxes.
void
PeleLM::advanceChemistryBAChem(
  const int lev, const amrex::Real a_dt, amrex::MultiFab& a_extForcing)
{
  BL_PROFILE("PeleLMeX::advanceChemistry_Lev" + std::to_string(lev) + "()");

  auto* ldataOld_p = getLevelDataPtr(lev, AmrOldTime);
  auto* ldataNew_p = getLevelDataPtr(lev, AmrNewTime);
  auto* ldataR_p = getLevelDataReactPtr(lev);

  // Set chemistry MFs based on baChem and dmapChem
  amrex::MultiFab chemState(
    *m_baChem[lev], *m_dmapChem[lev], NUM_SPECIES + 3, 0);
  amrex::MultiFab chemForcing(
    *m_baChem[lev], *m_dmapChem[lev], nCompForcing(), 0);
  amrex::MultiFab functC(*m_baChem[lev], *m_dmapChem[lev], 1, 0);
#ifdef PELE_USE_PLASMA
  amrex::MultiFab chemnE(*m_baChem[lev], *m_dmapChem[lev], 1, 0);
#endif

  // Setup EB covered cells mask
  amrex::iMultiFab mask(*m_baChem[lev], *m_dmapChem[lev], 1, 0);
#ifdef AMREX_USE_EB
  getCoveredIMask(lev, mask);
#else
  mask.setVal(1);
#endif

  // ParallelCopy into chem MFs
  chemState.ParallelCopy(ldataOld_p->state, FIRSTSPEC, 0, NUM_SPECIES + 3);
  chemForcing.ParallelCopy(a_extForcing, 0, 0, nCompForcing());
#ifdef PELE_USE_PLASMA
  chemnE.ParallelCopy(ldataOld_p->state, NE, 0, 1);
#endif

  amrex::MFItInfo mfi_info;
  if (amrex::Gpu::notInLaunchRegion()) {
    mfi_info.EnableTiling().SetDynamic(true);
  }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
  for (amrex::MFIter mfi(chemState, mfi_info); mfi.isValid(); ++mfi) {
    const amrex::Box& bx = mfi.tilebox();
    auto const& rhoY_o = chemState.array(mfi, 0);
    auto const& rhoH_o = chemState.array(mfi, NUM_SPECIES);
    auto const& temp_o = chemState.array(mfi, NUM_SPECIES + 1);
    auto const& extF_rhoY = chemForcing.array(mfi, 0);
    auto const& extF_rhoH = chemForcing.array(mfi, NUM_SPECIES);
    auto const& fcl = functC.array(mfi);
    auto const& mask_arr = mask.array(mfi);

    // Convert MKS -> CGS
    amrex::ParallelFor(
      bx, NUM_SPECIES,
      [rhoY_o,
       extF_rhoY] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        rhoY_o(i, j, k, n) = m2c::Rho(rhoY_o(i, j, k, n));
        extF_rhoY(i, j, k, n) = m2c::Rho(extF_rhoY(i, j, k, n));
        ;
      });
    amrex::ParallelFor(
      bx, [rhoH_o, extF_rhoH] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        rhoH_o(i, j, k) = m2c::RhoH(rhoH_o(i, j, k));
        extF_rhoH(i, j, k) = m2c::RhoH(extF_rhoH(i, j, k));
      });
#ifdef PELE_USE_PLASMA
    // Pass nE -> rhoY_e & FnE -> FrhoY_e
    auto const& nE_o = chemnE.array(mfi);
    auto const& FnE = chemForcing.array(mfi, NUM_SPECIES + 1);
    auto const& rhoYe_o = chemState.array(mfi, E_ID);
    auto const& FrhoYe = chemForcing.array(mfi, E_ID);
    auto eos = pele::physics::PhysicsType::eos(&eos_parms.host_parm());
    amrex::Real mwt[NUM_SPECIES] = {0.0};
    eos.molecular_weight(mwt);
    amrex::ParallelFor(
      bx, [rhoYe_o, nE_o, mwt, FrhoYe,
           FnE] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        rhoYe_o(i, j, k) = nE_o(i, j, k) / Na * mwt[E_ID] * 1.0e-6;
        FrhoYe(i, j, k) = FnE(i, j, k) / Na * mwt[E_ID] * 1.0e-6;
      });
#endif

    // Do reaction only on uncovered box
    const int do_reactionBox = m_baChemFlag[lev][mfi.index()];

    if (do_reactionBox != 0) {
      // Do reaction as usual using PelePhysics chemistry integrator
      amrex::Real dt_incr = a_dt;
      amrex::Real time_chem = 0;
      /* Solve */
      m_reactor->react(
        bx, rhoY_o, extF_rhoY, temp_o, rhoH_o, extF_rhoH, fcl, mask_arr,
        dt_incr, time_chem
#ifdef AMREX_USE_GPU
        ,
        amrex::Gpu::gpuStream()
#endif
      );
    } else {
      // Just set the function call to 0.0
      amrex::ParallelFor(
        bx, [fcl] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          fcl(i, j, k) = 0.0;
        });
    }

    // Convert CGS -> MKS
    amrex::ParallelFor(
      bx, NUM_SPECIES,
      [rhoY_o] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        rhoY_o(i, j, k, n) = c2m::Rho(rhoY_o(i, j, k, n));
      });
    amrex::ParallelFor(
      bx, [rhoH_o] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        rhoH_o(i, j, k) = c2m::RhoH(rhoH_o(i, j, k));
      });
#ifdef PELE_USE_PLASMA
    // rhoY_e -> nE and set rhoY_e to zero
    amrex::Real invmwt[NUM_SPECIES] = {0.0};
    eos.inv_molecular_weight(invmwt);
    ParallelFor(
      bx,
      [nE_o, rhoYe_o, invmwt] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        nE_o(i, j, k) = rhoYe_o(i, j, k) * Na * invmwt[E_ID] * 1.0e3;
        rhoYe_o(i, j, k) = 0.0;
      });
#endif

#ifdef AMREX_USE_GPU
    amrex::Gpu::Device::streamSynchronize();
#endif
  }

  // ParallelCopy the species, rhoH and T straight into the new state (same
  // order there: FIRSTSPEC.., RHOH, TEMP)
  static_assert(
    RHOH == FIRSTSPEC + NUM_SPECIES && TEMP == RHOH + 1,
    "advanceChemistryBAChem copies species, rhoH and T as one block");
  ldataNew_p->state.ParallelCopy(chemState, 0, FIRSTSPEC, NUM_SPECIES + 2);
  ldataR_p->functC.ParallelCopy(functC, 0, 0, 1);
#ifdef PELE_USE_PLASMA
  ldataNew_p->state.ParallelCopy(chemnE, 0, NE, 1);
#endif

  // Set the reaction term
  auto const& state_o_ma = ldataOld_p->state.const_arrays();
  auto const& state_n_ma = ldataNew_p->state.const_arrays();
  auto const& extF_ma = a_extForcing.const_arrays();
  auto const& rhoYdot_ma = ldataR_p->I_R.arrays();
  const amrex::Real dt_inv = 1.0 / a_dt;

  amrex::ParallelFor(
    ldataNew_p->state, amrex::IntVect(0), NUM_SPECIES,
    [state_n_ma, state_o_ma, extF_ma, rhoYdot_ma,
     dt_inv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
      amrex::Array4<amrex::Real const> rhoY_o(state_o_ma[box_no], FIRSTSPEC);
      amrex::Array4<amrex::Real const> rhoY_n(state_n_ma[box_no], FIRSTSPEC);
      rhoYdot_ma[box_no](i, j, k, n) =
        -(rhoY_o(i, j, k, n) - rhoY_n(i, j, k, n)) * dt_inv -
        extF_ma[box_no](i, j, k, n);
    });
#ifdef PELE_USE_PLASMA
  amrex::ParallelFor(
    ldataNew_p->state,
    [state_n_ma, state_o_ma, extF_ma, rhoYdot_ma,
     dt_inv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      amrex::Array4<amrex::Real const> nE_n(state_n_ma[box_no], NE);
      amrex::Array4<amrex::Real const> nE_o(state_o_ma[box_no], NE);
      amrex::Array4<amrex::Real const> FnE(extF_ma[box_no], NUM_SPECIES + 1);
      amrex::Array4<amrex::Real> nEdot(rhoYdot_ma[box_no], NUM_SPECIES);
      // Compute I_R
      nEdot(i, j, k) = -(nE_o(i, j, k) - nE_n(i, j, k)) * dt_inv - FnE(i, j, k);
    });
#endif
  amrex::Gpu::streamSynchronize();
}

void
PeleLM::computeInstantaneousReactionRate(
  const amrex::Vector<amrex::MultiFab*>& I_R, const TimeStamp a_time)
{
  for (int lev = 0; lev <= finest_level; ++lev) {
#ifdef PELE_USE_PLASMA
    computeInstantaneousReactionRateEF(lev, a_time, I_R[lev]);
#else
    computeInstantaneousReactionRate(lev, a_time, I_R[lev]);
#endif
  }
}

void
PeleLM::computeInstantaneousReactionRate(
  const int lev, const TimeStamp a_time, amrex::MultiFab* a_I_R)
{
  BL_PROFILE("PeleLMeX::computeInstantaneousReactionRate()");
  auto* ldata_p = getLevelDataPtr(lev, a_time);
  auto const* leosparm = eos_parms.device_parm();

#ifdef AMREX_USE_EB
  auto const& ebfact = EBFactory(lev);
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
  for (amrex::MFIter mfi(ldata_p->state, amrex::TilingIfNotGPU());
       mfi.isValid(); ++mfi) {
    const amrex::Box& bx = mfi.tilebox();
    auto const& rhoY = ldata_p->state.const_array(mfi, FIRSTSPEC);
    auto const& rhoH = ldata_p->state.const_array(mfi, RHOH);
    auto const& T = ldata_p->state.const_array(mfi, TEMP);
    auto const& rhoYdot = a_I_R->array(mfi);

#ifdef AMREX_USE_EB
    auto const& flagfab = ebfact.getMultiEBCellFlagFab()[mfi];
    auto const& flag = flagfab.const_array();
    if (flagfab.getType(bx) == amrex::FabType::covered) { // Covered boxes
      amrex::ParallelFor(
        bx, NUM_SPECIES,
        [rhoYdot] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
          rhoYdot(i, j, k, n) = 0.0;
        });
    } else if (flagfab.getType(bx) != amrex::FabType::regular) { // EB
                                                                 // containing
                                                                 // boxes
      amrex::ParallelFor(
        bx, [rhoYdot, flag, rhoY, rhoH, T,
             leosparm] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          if (flag(i, j, k).isCovered()) {
            for (int n = 0; n < NUM_SPECIES; ++n) {
              rhoYdot(i, j, k, n) = 0.0;
            }
          } else {
            reactionRateRhoY(i, j, k, rhoY, rhoH, T, rhoYdot, leosparm);
          }
        });
    } else
#endif
    {
      amrex::ParallelFor(
        bx, [rhoY, rhoH, T, rhoYdot,
             leosparm] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          reactionRateRhoY(i, j, k, rhoY, rhoH, T, rhoYdot, leosparm);
        });
    }
  }
}

void
PeleLM::getScalarReactForce(const std::unique_ptr<AdvanceAdvData>& advData)
{
  // The differentialDiffusionUpdate just provided the {np1,kp1} AD state
  // -> use it to build the external forcing for the chemistry
  for (int lev = 0; lev <= finest_level; ++lev) {

    // Get t^{n} t^{np1} data pointer
    auto* ldataOld_p = getLevelDataPtr(lev, AmrOldTime);
    auto* ldataNew_p = getLevelDataPtr(lev, AmrNewTime);
    auto* ldataR_p = getLevelDataReactPtr(lev);

    auto const& state_o_ma = ldataOld_p->state.const_arrays();
    auto const& state_n_ma = ldataNew_p->state.const_arrays();
    auto const& react_ma = ldataR_p->I_R.const_arrays();
    auto const& extF_ma = advData->Forcing[lev].arrays();
    const amrex::Real dtinv = 1.0 / m_dt;

    const auto is_covered =
      coveredBoxes(advData->Forcing[lev], amrex::IntVect(0));
    amrex::ParallelFor(
      advData->Forcing[lev], amrex::IntVect(0), NUM_SPECIES,
      [is_covered, state_o_ma, state_n_ma, extF_ma, react_ma,
       dtinv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
        if (is_covered[box_no] != 0) {
          return;
        }
        amrex::Array4<amrex::Real const> rhoY_n(state_n_ma[box_no], FIRSTSPEC);
        amrex::Array4<amrex::Real const> rhoY_o(state_o_ma[box_no], FIRSTSPEC);
        extF_ma[box_no](i, j, k, n) =
          (rhoY_n(i, j, k, n) - rhoY_o(i, j, k, n)) * dtinv -
          react_ma[box_no](i, j, k, n);
      });
    amrex::ParallelFor(
      advData->Forcing[lev],
      [is_covered, state_o_ma, state_n_ma, extF_ma,
       dtinv] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
        if (is_covered[box_no] != 0) {
          return;
        }
        amrex::Array4<amrex::Real> extF_rhoH(extF_ma[box_no], NUM_SPECIES);
        amrex::Array4<amrex::Real const> rhoH_n(state_n_ma[box_no], RHOH);
        amrex::Array4<amrex::Real const> rhoH_o(state_o_ma[box_no], RHOH);
        extF_rhoH(i, j, k) = (rhoH_n(i, j, k) - rhoH_o(i, j, k)) * dtinv;
      });
    amrex::Gpu::streamSynchronize();
  }
}

void
PeleLM::getHeatRelease(const int a_lev, amrex::MultiFab* a_HR)
{
  auto* ldataNew_p = getLevelDataPtr(a_lev, AmrNewTime);

  auto const* leosparm = eos_parms.device_parm();
  auto const& state_n_ma = ldataNew_p->state.const_arrays();

#ifdef USE_MANIFOLD_EOS

  auto const& HRR_ma = a_HR->arrays();
  const auto is_covered = coveredBoxes(*a_HR, amrex::IntVect(0));
  auto table_idx = get_var_index(
    "HRR", &eos_parms.host_only_parm().manfunc_par->host_parm(), false);
  const int hrr_idx = table_idx;

  amrex::ParallelFor(
    *a_HR, [state_n_ma, leosparm, HRR_ma, hrr_idx, is_covered] AMREX_GPU_DEVICE(
             int box_no, int i, int j, int k) noexcept {
      if (is_covered[box_no] != 0) {
        HRR_ma[box_no](i, j, k) = 0.0;
        return;
      }
      auto eos = pele::physics::PhysicsType::eos(leosparm);
      amrex::Real rho, rhoinv,
        mani_vars_prim[NUM_SPECIES]; // not the conserved (\rho.Y) but just Y
      amrex::Array4<amrex::Real const> mani_var_cons(
        state_n_ma[box_no], FIRSTSPEC);
      eos.RY2RRinvY(
        mani_var_cons.cellData(i, j, k), rho, rhoinv, mani_vars_prim);
      amrex::Real mani_hrr = 0.0; // Get the manifold hrr
      if (hrr_idx >= 0)
        eos.Y2GenericManifoldData(mani_vars_prim, &hrr_idx, &mani_hrr, 1);
      HRR_ma[box_no](i, j, k) = mani_hrr;
    });
#else
  auto* ldataR_p = getLevelDataReactPtr(a_lev);
  auto const& react_ma = ldataR_p->I_R.const_arrays();
  auto const& HRR_ma = a_HR->arrays();
  const auto is_covered = coveredBoxes(*a_HR, amrex::IntVect(0));
  amrex::ParallelFor(
    *a_HR,
    [state_n_ma, leosparm, HRR_ma, react_ma,
     is_covered] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
      if (is_covered[box_no] != 0) {
        HRR_ma[box_no](i, j, k) = 0.0;
        return;
      }
      HRR_ma[box_no](i, j, k) = getHeatReleaseGivenT(
        state_n_ma[box_no](i, j, k, TEMP), react_ma[box_no], i, j, k, leosparm);
    });
#endif

  amrex::Gpu::streamSynchronize();
}
