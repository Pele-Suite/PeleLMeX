#include <PeleLMeX.H>
#ifdef AMREX_MEM_PROFILING
#include <AMReX_MemProfiler.H>
#endif
#include <memory>
#include <algorithm>

void
PeleLM::Advance(const int is_initIter)
{
  BL_PROFILE("PeleLMeX::Advance()");

#ifdef AMREX_MEM_PROFILING
  // Memory profiler if compiled
  amrex::MemProfiler::report("STEP [" + std::to_string(m_nstep) + "]");
#endif

  // Start timing current time step
  const amrex::Real strt_time = amrex::ParallelDescriptor::second();

  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::setup", PLM_SETUP);
  //----------------------------------------------------------------

  // Deal with ambient pressure
  if (m_closed_chamber != 0) {
    m_pNew = m_pOld;
  }

  // Put together new typical values
  if ((is_initIter == 0) && m_nstep > 0 && m_nstep % m_resetTypValInt == 0) {
    setTypicalValues(AmrNewTime);
  }

  //----------------------------------------------------------------
  // Copy old <- new state
  copyStateNewToOld(1);
  copyPressNewToOld();

  // The old state now holds the current solution: stamp it with the current
  // time so that boundary fills during the dt estimate use the right time
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_t_old[lev] = m_cur_time;
  }
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // TIME
  // Compute time-step size
  m_dt = computeDt(is_initIter, AmrOldTime);
  if (m_dt_retry > 0.0) {
    // Redo of a rejected step (advanceWithRetries)
    m_dt = m_dt_retry;
  }

#ifdef PELE_USE_SPRAY
  // Create the state MF used for spray interpolation
  SpraySetState(m_dt);
#endif

  // Update time vectors
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_t_new[lev] = m_cur_time + m_dt;
  }
  //----------------------------------------------------------------

  if (m_verbose != 0) {
    amrex::Long ncells = 0;
    for (int lev = 0; lev <= finest_level; ++lev) {
      ncells += m_extSource[lev]->boxArray().numPts();
    }
    amrex::Print() << " STEP [" << m_nstep << "] - Time: " << m_cur_time
                   << ", dt " << m_dt << ", Ncells " << ncells << "\n";
  }

  checkMemory("Adv. start");

  //----------------------------------------------------------------
  // Data for the advance, only live for the duration of the advance
  std::unique_ptr<AdvanceDiffData> diffData;
  diffData = std::make_unique<AdvanceDiffData>(
    finest_level, grids, dmap, m_factory, m_use_wbar, m_use_soret, m_nAux, 0,
    m_ext_sources_SDC, m_extSource[0]->nGrow());
  std::unique_ptr<AdvanceAdvData> advData;
  advData = std::make_unique<AdvanceAdvData>(
    finest_level, grids, dmap, m_factory, m_incompressible, m_nAux, m_nGrowAdv,
    m_nGrowMAC);

  for (int lev = 0; lev <= finest_level; ++lev) {
    m_extSource[lev]->setVal(0.);
  }
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Advance setup
  // Pre-SDC
  m_sdcIter = 0;

  // initialize temporals
  initTemporals();

  // Reset fluctuation warnings each time dt could change
  m_warned_clipped_recycle_avg_window_this_step = false;

  // Full-mode recycling needs a valid slab before the first BC fill of the
  // step; on fresh start or restart, seed it from the current state (the
  // full-velocity sample requires no history, unlike the running mean).
  if (
    m_use_inlet_from_plane != 0 && m_recycling_mode == RecyclingMode::Full &&
    !m_inlet_recycling.initialized) {
    updateRecyclingPlaneSnapshot();
  }

  // fillpatch the t^{n} data
  averageDownState(AmrOldTime);
  fillPatchState(AmrOldTime);

  if (m_nAux > 0) {
    averageDownAux(AmrOldTime);
    fillPatchAux(AmrOldTime);
  }

  // compute t^{n} data
  if (m_incompressible == 0) {
    calcDiffusivity(AmrOldTime);
    setViscosityFromDiffusivity(AmrOldTime);
#ifdef PELE_USE_PLASMA
    poissonSolveEF(AmrOldTime);
#endif
  } else {
    calcViscosity(AmrOldTime);
  }
  if (m_do_les) {
    calcTurbViscosity(AmrOldTime);
  }

  //----------------------------------------------------------------
  BL_PROFILE_VAR_STOP(PLM_SETUP);
  //----------------------------------------------------------------

  // External sources (soot, radiation, user defined, etc.)
  getExternalSources(is_initIter, AmrOldTime, AmrNewTime, diffData);

  if (m_incompressible == 0) {
    floorSpecies(AmrOldTime);

    //----------------------------------------------------------------
    BL_PROFILE_VAR("PeleLMeX::advance::mac", PLM_MAC);
    setThermoPress(AmrOldTime);
    BL_PROFILE_VAR_STOP(PLM_MAC);
    //----------------------------------------------------------------
    BL_PROFILE_VAR("PeleLMeX::advance::diffusion", PLM_DIFF);
    const amrex::Real fluxfact = (m_nSDCmax > 1) ? 0.5 : 0.0;
    computeDifferentialDiffusionTerms(AmrOldTime, diffData, 0, fluxfact);
    BL_PROFILE_VAR_STOP(PLM_DIFF);
    //----------------------------------------------------------------

    // divU^n was assembled with the previous step's external sources;
    // the trapezoidal source treatment needs it at S^n.
    if (m_ext_sources_SDC && m_has_divu != 0) {
      constexpr int is_initialization = 0;
      constexpr int computeDiffusionTerm = 0; // Dn computed just above
      constexpr int do_avgDown = 1;
      calcDivU(
        is_initialization, computeDiffusionTerm, do_avgDown, AmrOldTime,
        diffData, GetVecOfConstPtrs(diffData->extSrc_n));
      // S^{n+1,0} = S^n, so divU^{n+1,0} = divU^n for the first MAC solve
      for (int lev = 0; lev <= finest_level; ++lev) {
        amrex::MultiFab::Copy(
          m_leveldata_new[lev]->divu, m_leveldata_old[lev]->divu, 0, 0, 1,
          m_leveldata_old[lev]->divu.nGrowVect());
      }
    }
  }

  // Initialize terms t^{np1,k} from t^{n}
  //----------------------------------------------------------------
  BL_PROFILE_VAR_START(PLM_SETUP);
  //----------------------------------------------------------------
  copyTransportOldToNew();
  if (m_incompressible == 0) {
    copyDiffusionOldToNew(diffData);
#ifdef PELE_USE_PLASMA
    ionDriftVelocity(advData);
#endif
  }

#if NUM_ODE > 0
  // Euler step for predicting ode qty at tnp1
  if (m_user_defined_ext_sources) {
    predictODEQty();
  }
#endif
  BL_PROFILE_VAR_STOP(PLM_SETUP);
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Scalar advance
  if (m_incompressible != 0) {
    amrex::Real MACStart = 0.0;
    if (m_verbose > 1) {
      MACStart = amrex::ParallelDescriptor::second();
    }

    // Still need to get face velocities ...
    predictVelocity(advData);

    // ... and MAC-project face velocities, but no divu
    macProject(AmrOldTime, advData, {});

    if (m_verbose > 1) {
      amrex::Real MACEnd = amrex::ParallelDescriptor::second() - MACStart;
      amrex::ParallelDescriptor::ReduceRealMax(
        MACEnd, amrex::ParallelDescriptor::IOProcessorNumber());
      amrex::Print() << "   - Advance()::MACProjection()  --> Time: " << MACEnd
                     << "\n";
    }
    checkMemory("MAC-Proj");

  } else {

    // Reaction forcing for the first SDC iteration
    extrapolateIR(is_initIter);

    // SDC iterations
    for (m_sdcIter = 1; m_sdcIter <= m_nSDCmax; ++m_sdcIter) {
      oneSDC(m_sdcIter, advData, diffData, is_initIter);
      if (m_step_failed) {
        // Chemistry failed: the step is rejected (advanceWithRetries)
        return;
      }
    }
    markIRSample(is_initIter);

    // Post SDC
    averageDownScalars(AmrNewTime);
    fillPatchState(AmrNewTime);

    if (m_nAux > 0) {
      averageDownAux(AmrNewTime);
      fillPatchAux(AmrNewTime);
    }

#ifdef PELE_USE_SOOT
    if (do_soot_solve) {
      clipSootMoments();
    }
#endif

    // S^{n+1} from the final state, for divU^{n+1} and the velocity forcing
    if (m_ext_sources_SDC) {
      updateExternalSourcesSDC(diffData);
    }

    if (m_has_divu != 0) {
      constexpr int is_initialization = 0; // Not here
      constexpr int computeDiffusionTerm =
        1; // Yes, re-evaluate the diffusion term after the last chemistry solve
      constexpr int do_avgDown = 1; // Always
      // ext_sources_SDC: S^{n+1,k}; otherwise the S^n held over the step
      calcDivU(
        is_initialization, computeDiffusionTerm, do_avgDown, AmrNewTime,
        diffData,
        m_ext_sources_SDC ? GetVecOfConstPtrs(diffData->extSrc_np1)
                          : GetVecOfConstPtrs(m_extSource));
    }
  }
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::velocity", PLM_VEL);
  // Velocity advance
  amrex::Real VelAdvStart = 0.0;
  if (m_verbose > 1) {
    VelAdvStart = amrex::ParallelDescriptor::second();
  }
  // Re-evaluate viscosity only if scalar updated. With divu, calcDivU has
  // just evaluated the transport (including mu) on the post-SDC state.
  // This relies on that call using computeDiffusionTerm = 1 (it runs
  // calcDiffusivity(AmrNewTime)) and on nothing changing the new state in
  // between: otherwise diff_cc would hold a stale mu.
  if (m_incompressible == 0) {
    if (m_has_divu != 0) {
      setViscosityFromDiffusivity(AmrNewTime);
    } else {
      calcViscosity(AmrNewTime);
    }
  }

  // Compute t^{n+1/2} velocity advection term
  computeVelocityAdvTerm(advData);

  // Compute provisional new velocity for diffusion solve RHS
  // U^{np1**} = U^{n} - dt*AofS^{n+1/2} - dt/rho^{n+1/2} \nabla \pi^{n-1/2} +
  // dt/rho^{n+1/2} * F^{n+1/2}
  updateVelocity(advData);

  // Semi-implicit CN diffusion solve to get U^{np1*}
  diffuseVelocity();

  // Nodal projection to get constrained U^{np1} and new pressure \pi^{n+1/2}
  const TimeStamp rhoTime = AmrHalfTime;
  velocityProjection(is_initIter, rhoTime, m_dt);
  if (m_verbose > 1) {
    amrex::Real VelAdvEnd = amrex::ParallelDescriptor::second() - VelAdvStart;
    amrex::ParallelDescriptor::ReduceRealMax(
      VelAdvEnd, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "   - Advance()::VelocityAdvance  --> Time: " << VelAdvEnd
                   << "\n";
  }
  checkMemory("Nodal-Proj");
  BL_PROFILE_VAR_STOP(PLM_VEL);
  //----------------------------------------------------------------

  // Deal with ambient pressure
  if ((m_closed_chamber != 0) && (is_initIter == 0)) {
    m_pOld = m_pNew;
  }

  // Snapshot the recycling-plane velocity and update the running mean.
  // Skipped during initial-iteration passes so the mean accumulates only
  // over real timesteps.
  if (is_initIter == 0) {
    updateRecyclingPlaneSnapshot();
  }

  //----------------------------------------------------------------
  // Wrapup advance
  // Timing current time step
  if (m_verbose > 0) {
    amrex::Real run_time = amrex::ParallelDescriptor::second() - strt_time;
    amrex::ParallelDescriptor::ReduceRealMax(
      run_time, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << " >> PeleLMeX::Advance() --> Time: " << run_time << "\n";
  }

  //----------------------------------------------------------------
  // Post advance steps ProblemSpecificFunctions
  BL_PROFILE_VAR("ProblemSpecificFunctions::postAdvance()", PLM_POSTADV);

  // Collect state MultiFabs and geometries for all levels
  amrex::Vector<amrex::MultiFab*> state_mf(finest_level + 1);
  amrex::Vector<const amrex::Geometry*> geom_vec(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto* ldata_p = getLevelDataPtr(lev, AmrNewTime);
    state_mf[lev] = &(ldata_p->state);
    geom_vec[lev] = &(geom[lev]);
  }
  ProblemSpecificFunctions::postAdvance(
    m_cur_time + m_dt, m_dt, finest_level, state_mf, geom_vec, *prob_parm,
    prob_parm_d);

  BL_PROFILE_VAR_STOP(PLM_POSTADV);
}

void
PeleLM::oneSDC(
  const int sdcIter,
  const std::unique_ptr<AdvanceAdvData>& advData,
  const std::unique_ptr<AdvanceDiffData>& diffData,
  const int is_initIter)
{
  BL_PROFILE("PeleLMeX::oneSDC()");

  if (m_verbose > 0) {
    amrex::Print() << "   SDC iter [" << sdcIter << "] \n";
  }

  //----------------------------------------------------------------
  // Update t^{n+1,k} transport/Dnp1/divU
  //----------------------------------------------------------------
  // At the first SDC, we already copied old -> new
  if (sdcIter > 1) {

    amrex::Real UpdateStart = 0.0;
    if (m_verbose > 1) {
      UpdateStart = amrex::ParallelDescriptor::second();
    }
    // fillpatch the new state
    averageDownScalars(AmrNewTime);
    fillPatchState(AmrNewTime);

    if (m_nAux > 0) {
      averageDownAux(AmrNewTime);
      fillPatchAux(AmrNewTime);
    }

    if (m_ext_sources_SDC) {
      updateExternalSourcesSDC(diffData);
#if NUM_ODE > 0
      if (m_user_defined_ext_sources) {
        // S^{n+1,k} needs the filled state, and the prediction then
        // overwrites the valid ODE cells: refresh their ghosts
        predictODEQty();
        fillPatchState(AmrNewTime);
      }
#endif
    }

    calcDiffusivity(AmrNewTime);
    const amrex::Real fluxfact = (sdcIter == m_nSDCmax) ? -0.5 : 0.0;
    computeDifferentialDiffusionTerms(AmrNewTime, diffData, 0, fluxfact);
    if (m_has_divu != 0) {
      constexpr int is_initialization = 0;    // Not here
      constexpr int computeDiffusionTerm = 0; // Nope, we just did that
      constexpr int do_avgDown = 1;           // Always
      // ext_sources_SDC: S^{n+1,k}; otherwise the S^n held over the step
      calcDivU(
        is_initialization, computeDiffusionTerm, do_avgDown, AmrNewTime,
        diffData,
        m_ext_sources_SDC ? GetVecOfConstPtrs(diffData->extSrc_np1)
                          : GetVecOfConstPtrs(m_extSource));
    }
#ifdef PELE_USE_PLASMA
    ionDriftVelocity(advData);
#endif

    // Check divU dt based on NewTime
    checkDt(AmrNewTime, m_dt);

    if (m_verbose > 1) {
      amrex::Real UpdateEnd = amrex::ParallelDescriptor::second() - UpdateStart;
      amrex::ParallelDescriptor::ReduceRealMax(
        UpdateEnd, amrex::ParallelDescriptor::IOProcessorNumber());
      amrex::Print() << "   - oneSDC()::Update t^{n+1,k}  --> Time: "
                     << UpdateEnd << "\n";
    }
  }
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Get u MAC
  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::mac", PLM_MAC);
  amrex::Real MACStart = 0.0;
  if (m_verbose > 1) {
    MACStart = amrex::ParallelDescriptor::second();
  }
  // Predict face velocity with Godunov. The prediction only uses t^n data,
  // so with several SDC iterations it is done once and restored afterwards
  // (macProject overwrites umac), unless the external sources it includes
  // are updated in the iterations.
  const bool keepPrediction = (m_nSDCmax > 1) && !m_ext_sources_SDC;
  // Copy all the face components, ghosts included
  const auto copyFaces =
    [this](
      amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>& a_dst,
      const amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>&
        a_src) {
      for (int lev = 0; lev <= finest_level; ++lev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          amrex::MultiFab::Copy(
            a_dst[lev][idim], a_src[lev][idim], 0, 0, 1,
            a_src[lev][idim].nGrowVect());
        }
      }
    };
  if (sdcIter == 1 || !keepPrediction) {
    predictVelocity(advData);
    if (keepPrediction) {
      advData->umac_pred.resize(finest_level + 1);
      for (int lev = 0; lev <= finest_level; ++lev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          const auto& umac = advData->umac[lev][idim];
          advData->umac_pred[lev][idim].define(
            umac.boxArray(), umac.DistributionMap(), 1, umac.nGrowVect(),
            amrex::MFInfo(), umac.Factory());
        }
      }
      copyFaces(advData->umac_pred, advData->umac);
    }
  } else {
    copyFaces(advData->umac, advData->umac_pred);
    if (sdcIter == m_nSDCmax) {
      // Not needed any more: free it once the copy kernels are done
      amrex::Gpu::streamSynchronize();
      advData->umac_pred.clear();
    }
  }

  // Create S^{n+1/2} by fillpatching t^{n} and t^{np1,k}
  createMACRHS(advData);

  // Re-evaluate thermo. pressure and add chi_increment
  addChiIncrement(sdcIter, AmrNewTime, advData);

  // MAC projection
  // t^n density: the coefficients only change in the first iteration
  macProject(
    AmrOldTime, advData, GetVecOfPtrs(advData->mac_divu), sdcIter == 1);
  if (m_debug_divu_mismatch != 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      checkMACDivuMismatch(
        lev, "scalar prediction, after macProject", advData->mac_divu[lev],
        GetArrOfConstPtrs(advData->umac[lev]));
    }
  }
  if (m_verbose > 1) {
    amrex::Real MACEnd = amrex::ParallelDescriptor::second() - MACStart;
    amrex::ParallelDescriptor::ReduceRealMax(
      MACEnd, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "   - oneSDC()::MACProjection()   --> Time: " << MACEnd
                   << "\n";
  }
  checkMemory("MAC-Proj");
  BL_PROFILE_VAR_STOP(PLM_MAC);
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Scalar advections
  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::scalars_adv", PLM_SADV);
  amrex::Real ScalAdvStart = 0.0;
  if (m_verbose > 1) {
    ScalAdvStart = amrex::ParallelDescriptor::second();
  }
#ifdef PELE_USE_SOOT
  // Compute and update passive advective terms
  computePassiveAdvTerms(advData, FIRSTSOOT, NUMSOOTVAR);
#endif

  // Get scalar advection SDC forcing
  getScalarAdvForce(advData, diffData);

  // Get AofS: (\nabla \cdot (\rho Y Umac))^{n+1/2,k}
  // and for density = \sum_k AofS_k
  computeScalarAdvTerms(advData);

  // Compute \rho^{np1,k+1} and fillpatch new density
  updateDensity(advData);
  fillPatchDensity(AmrNewTime);
  if (m_verbose > 1) {
    amrex::Real ScalAdvEnd = amrex::ParallelDescriptor::second() - ScalAdvStart;
    amrex::ParallelDescriptor::ReduceRealMax(
      ScalAdvEnd, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "   - oneSDC()::ScalarAdvection() --> Time: "
                   << ScalAdvEnd << "\n";
  }
  checkMemory("ScalAdv");
  BL_PROFILE_VAR_STOP(PLM_SADV);
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Scalar diffusion
  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::diffusion", PLM_DIFF);
  amrex::Real ScalDiffStart = 0.0;
  if (m_verbose > 1) {
    ScalDiffStart = amrex::ParallelDescriptor::second();
  }
  // Get scalar diffusion SDC RHS (stored in Forcing)
  getScalarDiffForce(advData, diffData);

  // Diffuse scalars
  differentialDiffusionUpdate(advData, diffData);
  if (m_verbose > 1) {
    amrex::Real ScalDiffEnd =
      amrex::ParallelDescriptor::second() - ScalDiffStart;
    amrex::ParallelDescriptor::ReduceRealMax(
      ScalDiffEnd, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "   - oneSDC()::ScalarDiffusion() --> Time: "
                   << ScalDiffEnd << "\n";
  }
  checkMemory("ScalDiff");
  BL_PROFILE_VAR_STOP(PLM_DIFF);
  //----------------------------------------------------------------

#ifdef PELE_USE_PLASMA
  //----------------------------------------------------------------
  // Solve for implicit non-linear nE/PhiV system
  //----------------------------------------------------------------
  implicitNonLinearSolve(sdcIter, m_dt, diffData, advData);
#endif

  //----------------------------------------------------------------
  // Reaction
  //----------------------------------------------------------------
  BL_PROFILE_VAR("PeleLMeX::advance::reactions", PLM_REAC);
  amrex::Real ScalReacStart = 0.0;
  if (m_verbose > 1) {
    ScalReacStart = amrex::ParallelDescriptor::second();
  }
  // Without reactions the {np1,kp1} state is the AD state that
  // differentialDiffusionUpdate just produced, and no reaction data exists.
  if (m_do_react != 0) {
    // Get external forcing for chemistry
    getScalarReactForce(advData);

    // Integrate chemistry.  The initial iterations check CVODE failures only,
    // as the initial projection does: a negative mass fraction there does not
    // stop the run, as without retries
    advanceChemistry(advData, /*a_check_negY=*/is_initIter == 0);
    if (m_step_failed) {
      return;
    }
  }
  if (m_verbose > 1) {
    amrex::Real ScalReacEnd =
      amrex::ParallelDescriptor::second() - ScalReacStart;
    amrex::ParallelDescriptor::ReduceRealMax(
      ScalReacEnd, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "   - oneSDC()::ScalarReaction()  --> Time: "
                   << ScalReacEnd << "\n";
  }
  checkMemory("ScalReact");
  BL_PROFILE_VAR_STOP(PLM_REAC);
  //----------------------------------------------------------------

  //----------------------------------------------------------------
  // Wrap it up
  //----------------------------------------------------------------
  // Re-evaluate derived state entries
  setTemperature(AmrNewTime);
  floorSpecies(AmrNewTime);
  setThermoPress(AmrNewTime);
}

void
PeleLM::markIRSample(int is_initIter)
{
  // The chemistry of this physical step has produced I_R on the current grids
  if (m_IR_extrapolation == 0 || m_do_react == 0 || is_initIter != 0) {
    return;
  }
  m_IR_sample_ok = true;
  m_IR_sample_ba.resize(finest_level + 1);
  m_IR_sample_dm.resize(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_IR_sample_ba[lev] = getLevelDataReactPtr(lev)->I_R.boxArray();
    m_IR_sample_dm[lev] = getLevelDataReactPtr(lev)->I_R.DistributionMap();
  }
}

void
PeleLM::extrapolateIR(int is_initIter)
{
  // I_R holds the previous step's time-averaged reaction rate, which the first
  // SDC iteration uses as the reaction forcing of advection and diffusion.
  // Replace it by a value extrapolated to the middle of the new step.  The
  // chemistry solve of each SDC iteration overwrites I_R, so only the first
  // iteration's forcing changes and the converged answer does not.
  if (m_IR_extrapolation == 0 || m_do_react == 0 || is_initIter != 0) {
    return;
  }
  const int nlev = finest_level + 1;

  // Is the current I_R a sample from a completed physical step on these grids?
  bool sample_ok =
    m_IR_sample_ok && static_cast<int>(m_IR_sample_ba.size()) == nlev;
  for (int lev = 0; sample_ok && lev < nlev; ++lev) {
    const auto& IR = getLevelDataReactPtr(lev)->I_R;
    sample_ok = m_IR_sample_ba[lev] == IR.boxArray() &&
                m_IR_sample_dm[lev] == IR.DistributionMap();
  }
  m_IR_sample_ok = false; // until this step completes
  if (!sample_ok) {
    // initialization, restart or regrid: restart the history
    m_IR_nhist = 0;
    m_IR_h1.clear();
    m_IR_h2.clear();
    m_IR_dt_last = m_dt;
    return;
  }

  // I_R^n is the average over the previous step (dt_c), I_R^{n-1} over the
  // one before: slopes are taken over the spacing of the step midpoints
  const amrex::Real dt_c = (m_IR_dt_last > 0.0)
                             ? m_IR_dt_last
                             : ((m_prev_dt > 0.0) ? m_prev_dt : m_dt);
  const amrex::Real tau_new = 0.5 * (m_dt + dt_c);
  const amrex::Real tau1 = 0.5 * (dt_c + m_IR_dt_h1);
  const amrex::Real tau0 = 0.5 * (m_IR_dt_h1 + m_IR_dt_h2);
  const int mode = m_IR_extrapolation;
  bool do_lin = (mode == 1 && m_IR_nhist >= 1);
  bool do_lim = (mode >= 2 && m_IR_nhist >= 2);
  const bool strict = (mode == 3);
  const int nc = getLevelDataReactPtr(0)->I_R.nComp();
  constexpr int nspec = NUM_SPECIES; // components beyond: own scale (plasma)

  // Change measure, only when a switch-off or the diagnostics need it.
  // Component n is scaled by its domain max of max(|I_R^n|, |I_R^{n-1}|),
  // over cells not covered by a finer level; species with a negligible scale
  // relative to the largest species are ignored, other components (the
  // electron rate in plasma builds) are compared with their own scale only.
  const bool want_measure =
    (do_lin || do_lim) &&
    (m_IR_extrap_globalrel > 0.0 || m_IR_extrap_boxrel > 0.0 || m_verbose > 1);
  amrex::Vector<amrex::Real> iscale(nc, 0.0);
  amrex::Vector<amrex::MultiFab> etac(nlev); // per-cell max scaled change
  if (want_measure) {
    for (int lev = 0; lev < nlev; ++lev) {
      const auto& IR = getLevelDataReactPtr(lev)->I_R;
      for (int n = 0; n < nc; ++n) {
        if (lev != finest_level) {
          iscale[n] = std::max(
            {iscale[n], IR.norm0(*m_coveredMask[lev], n, 0, true),
             m_IR_h1[lev]->norm0(*m_coveredMask[lev], n, 0, true)});
        } else {
          iscale[n] = std::max(
            {iscale[n], IR.norm0(n, 0, true), m_IR_h1[lev]->norm0(n, 0, true)});
        }
      }
    }
    amrex::ParallelDescriptor::ReduceRealMax(iscale.data(), nc);
    amrex::Real top = 0.0;
    for (int n = 0; n < std::min(nc, nspec); ++n) {
      top = std::max(top, iscale[n]);
    }
    amrex::Gpu::DeviceVector<amrex::Real> inv(nc, 0.0);
    amrex::Vector<amrex::Real> hinv(nc, 0.0);
    for (int n = 0; n < nc; ++n) {
      const bool significant =
        (n < nspec) ? (iscale[n] > 1.0e-6 * top) : (iscale[n] > 0.0);
      hinv[n] = significant ? 1.0 / iscale[n] : 0.0;
    }
    amrex::Gpu::copy(
      amrex::Gpu::hostToDevice, hinv.begin(), hinv.end(), inv.begin());
    amrex::Real const* inv_p = inv.data();
    amrex::Real eta = 0.0;
    for (int lev = 0; lev < nlev; ++lev) {
      const auto& IR = getLevelDataReactPtr(lev)->I_R;
      etac[lev].define(IR.boxArray(), IR.DistributionMap(), 1, 0);
      auto const& e_ma = etac[lev].arrays();
      auto const& c_ma = IR.const_arrays();
      auto const& h_ma = m_IR_h1[lev]->const_arrays();
      const bool masked = (lev != finest_level);
      auto const& m_ma = masked ? m_coveredMask[lev]->const_arrays()
                                : amrex::MultiArray4<int const>{};
      amrex::ParallelFor(
        etac[lev], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
          amrex::Real e = 0.0;
          if (!masked || m_ma[b](i, j, k) != 0) {
            for (int n = 0; n < nc; ++n) {
              e = amrex::max(
                e,
                std::abs(c_ma[b](i, j, k, n) - h_ma[b](i, j, k, n)) * inv_p[n]);
            }
          }
          e_ma[b](i, j, k) = e;
        });
      eta = std::max(eta, etac[lev].norm0(0, 0, true));
    }
    amrex::Gpu::streamSynchronize();
    amrex::ParallelDescriptor::ReduceRealMax(eta);
    const bool skip =
      (m_IR_extrap_globalrel > 0.0 && eta > m_IR_extrap_globalrel);
    if (m_verbose > 1) {
      amrex::Print() << "   I_R extrapolation: change " << eta
                     << (skip ? " -> skipped" : "") << "\n";
    }
    if (skip) {
      do_lin = false;
      do_lim = false;
    }
  }

  m_IR_h1.resize(nlev);
  m_IR_h2.resize(nlev);
  for (int lev = 0; lev < nlev; ++lev) {
    auto& IR = getLevelDataReactPtr(lev)->I_R;
    const amrex::IntVect ng = IR.nGrowVect();
    amrex::MultiFab cur(IR.boxArray(), IR.DistributionMap(), nc, ng);
    amrex::MultiFab::Copy(cur, IR, 0, 0, nc, ng);
    if (do_lin || do_lim) {
      // Per-box switch-off: boxes with a fast transient keep I_R^n
      amrex::Gpu::DeviceVector<int> boxoff(IR.local_size(), 0);
      if (m_IR_extrap_boxrel > 0.0) {
        amrex::Vector<int> hoff(IR.local_size(), 0);
        int nskip = 0;
        for (amrex::MFIter mfi(etac[lev]); mfi.isValid(); ++mfi) {
          const amrex::Real eta_b =
            etac[lev][mfi].template maxabs<amrex::RunOn::Device>(
              mfi.validbox(), 0);
          if (eta_b > m_IR_extrap_boxrel) {
            hoff[mfi.LocalIndex()] = 1;
            ++nskip;
          }
        }
        amrex::Gpu::copy(
          amrex::Gpu::hostToDevice, hoff.begin(), hoff.end(), boxoff.begin());
        if (m_verbose > 1) {
          amrex::ParallelDescriptor::ReduceIntSum(nskip);
          amrex::Print() << "   I_R extrapolation: level " << lev
                         << " boxes skipped " << nskip << " / " << IR.size()
                         << "\n";
        }
      }
      int const* boxoff_p = boxoff.data();
      auto const& ir_ma = IR.arrays();
      auto const& c_ma = cur.const_arrays();
      auto const& h1_ma = m_IR_h1[lev]->const_arrays();
      auto const& h2_ma = do_lim ? m_IR_h2[lev]->const_arrays() : h1_ma;
      amrex::ParallelFor(
        IR, ng, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
          if (boxoff_p[b] != 0) {
            return;
          }
          // Limiter factor in [0, 1] for one component: minmod of the last
          // two slopes as a multiple of the latest one; mode 3 also rejects
          // slopes differing by more than 2x
          auto factor = [=](int n) -> amrex::Real {
            const amrex::Real d1 =
              (c_ma[b](i, j, k, n) - h1_ma[b](i, j, k, n)) / tau1;
            const amrex::Real d0 =
              (h1_ma[b](i, j, k, n) - h2_ma[b](i, j, k, n)) / tau0;
            if (d1 * d0 <= 0.0) {
              return 0.0;
            }
            const amrex::Real q = d0 / d1;
            if (strict && (q < 0.5 || q > 2.0)) {
              return 0.0;
            }
            return amrex::min(q, amrex::Real(1.0));
          };
          // Species: one factor for the whole slope vector, the per-species
          // factors averaged with the slope magnitudes as weights, so the
          // extrapolated rates keep the mass and element balances of I_R
          amrex::Real theta = 1.0;
          if (do_lim) {
            amrex::Real wsum = 0.0, fsum = 0.0;
            for (int n = 0; n < nspec; ++n) {
              const amrex::Real w =
                std::abs(c_ma[b](i, j, k, n) - h1_ma[b](i, j, k, n));
              wsum += w;
              fsum += w * factor(n);
            }
            theta = (wsum > 0.0) ? fsum / wsum : 0.0;
          }
          for (int n = 0; n < nc; ++n) {
            const amrex::Real c = c_ma[b](i, j, k, n);
            const amrex::Real d1 = (c - h1_ma[b](i, j, k, n)) / tau1;
            // non-species components (plasma electron rate): own limiter
            const amrex::Real f =
              (!do_lim) ? 1.0 : ((n < nspec) ? theta : factor(n));
            ir_ma[b](i, j, k, n) = c + f * d1 * tau_new;
          }
        });
      amrex::Gpu::streamSynchronize();
    }
    // History: h2 <- h1, h1 <- I_R^n
    if (m_IR_nhist >= 1 && m_IR_h1[lev]) {
      m_IR_h2[lev] = std::move(m_IR_h1[lev]);
    }
    m_IR_h1[lev] = std::make_unique<amrex::MultiFab>(std::move(cur));
  }
  m_IR_dt_h2 = m_IR_dt_h1;
  m_IR_dt_h1 = dt_c;
  m_IR_dt_last = m_dt;
  m_IR_nhist = std::min(m_IR_nhist + 1, 2);
}
