#include <PeleLMeX.H>

void
PeleLM::Evolve()
{
  BL_PROFILE("PeleLMeX::Evolve()");

  bool do_not_evolve =
    ((m_max_step == 0) || ((m_stop_time >= 0.) && (m_cur_time > m_stop_time)));

  int plt_justDidIt = 0;
  int chk_justDidIt = 0;
  bool nans_in_solution = false;
  bool stop_on_min_dt = false;

  while (!do_not_evolve) {

    plt_justDidIt = 0;
    chk_justDidIt = 0;

    if (m_verbose > 0) {
      amrex::Print()
        << "\n ====================   NEW TIME STEP   ==================== \n";
    }

#ifdef PELE_USE_SPRAY
    bool regridded = false;
#endif
    if ((m_regrid_int > 0) && (m_nstep > 0) && (m_nstep % m_regrid_int == 0)) {
      if (m_verbose > 0) {
        amrex::Print() << " Regridding...\n";
      }
      // Average down I_R to have proper values in newly uncovered areas
      if (m_incompressible == 0) {
        averageDownReaction();
      }
      regrid(0, m_cur_time);
      resetMacProjector();
      resetCoveredMask();
#ifdef PELE_USE_SPRAY
      regridded = true;
#endif
      updateDiagnostics();
    }
#ifdef PELE_USE_SPRAY
    // Inject and redistribute spray particles
    if (do_spray_particles && regridded) {
      SprayPostRegrid();
    }
#endif
    advanceWithRetries();
    m_nstep++;
    m_cur_time += m_dt;

#ifdef AMREX_USE_ASCENT
    // Ascent in-situ rendering — mirrors PeleC main.cpp call after
    // coarseTimeStep()
    doInSituViz();
#endif

#ifdef PELE_USE_SPRAY
    if (do_spray_particles) {
      SprayInjectRedist();
    }
#endif

    // Active control
    constexpr int is_restart = 0;
    activeControl(is_restart);

    // Temporals
    if (doTemporalsNow()) {
      writeTemporals();
    }

    // Diagnostics
    doDiagnostics();

    // Check message
    const bool dump_and_stop = checkMessage("dump_and_stop");
    const bool plt_and_continue = checkMessage("plt_and_continue");
    const bool chk_and_continue = checkMessage("chk_and_continue");

    // Check for plot file
    if (writePlotNow() || dump_and_stop || plt_and_continue) {
      WritePlotFile();
      plt_justDidIt = 1;
    }

    if (writeCheckNow() || dump_and_stop || chk_and_continue) {
      WriteCheckPointFile();
      chk_justDidIt = 1;
    }

    // Check for the end of the simulation
    bool over_max_wall_time = false;
    if (m_max_wall_time > 0.0) {
      amrex::Real t_elapsed =
        amrex::ParallelDescriptor::second() - m_wall_start;
      amrex::ParallelDescriptor::ReduceRealMax(t_elapsed);
      if (t_elapsed >= (m_max_wall_time * 3600)) {
        over_max_wall_time = true;
        if (m_verbose > 0) {
          amrex::Print()
            << "\n Reached maximum allowed wall time, stopping ...\n";
        }
      }
    }
    nans_in_solution = checkForNaNs();
    const bool reached_end =
      (m_max_step >= 0 && m_nstep >= m_max_step) ||
      (m_stop_time >= 0.0 && m_cur_time >= m_stop_time - 1.0e-12 * m_dt);
    // (A last step clamped to reach stop_time can be below min_dt)
    stop_on_min_dt = !reached_end && (m_dt < m_min_dt);
    do_not_evolve =
      (reached_end || stop_on_min_dt || over_max_wall_time || dump_and_stop ||
       nans_in_solution);
  }

  if (stop_on_min_dt) {
    amrex::Print() << "\n WARNING: stopping, dt " << m_dt
                   << " is below amr.min_dt " << m_min_dt << "\n";
  }
  if (m_verbose > 0) {
    amrex::Print() << "\n >> Final simulation time: " << m_cur_time << "\n";
  }
  if (
    (m_plot_int > 0 || m_plot_per_approx > 0. || m_plot_per_exact > 0.) &&
    (plt_justDidIt == 0) && m_nstep > 0) {
    WritePlotFile();
  }
  if (
    (m_check_int > 0 || m_check_per > 0.) && (chk_justDidIt == 0) &&
    m_nstep > 0) {
    WriteCheckPointFile();
  }

  if (nans_in_solution) {
    amrex::Error("Stopped early because NaNs detected in solution");
  }
}

bool
PeleLM::writePlotNow() const
{
  bool write_now = false;

  if (
    (m_plot_int > 0 && (m_nstep % m_plot_int == 0)) ||
    (m_plot_per_exact > 0.0 &&
     (std::abs(std::remainder(m_cur_time, m_plot_per_exact)) < 1.e-12))) {
    write_now = true;
  } else if (m_plot_per_approx > 0.0) {
    // Check to see if we've crossed a plot_per interval by comparing
    // the number of intervals that have elapsed for both the current
    // time and the time at the beginning of this timestep.
    int num_per_old = static_cast<int>((m_cur_time - m_dt) / m_plot_per_approx);
    int num_per_new = static_cast<int>((m_cur_time) / m_plot_per_approx);
    // Before using these, however, we must test for the case where we're
    // within machine epsilon of the next interval. In that case, increment
    // the counter, because we have indeed reached the next plot_per interval
    // at this point.
    const amrex::Real eps =
      std::numeric_limits<amrex::Real>::epsilon() * 10.0 * std::abs(m_cur_time);
    const amrex::Real next_plot_time = (num_per_old + 1) * m_plot_per_approx;
    if (
      (num_per_new == num_per_old) &&
      std::abs(m_cur_time - next_plot_time) <= eps) {
      num_per_new += 1;
    }
    // Similarly, we have to account for the case where the old time is within
    // machine epsilon of the beginning of this interval, so that we don't
    // double count that time threshold -- we already plotted at that time on
    // the last timestep.
    if (
      (num_per_new != num_per_old) &&
      std::abs((m_cur_time - m_dt) - next_plot_time) <= eps) {
      num_per_old += 1;
    }
    if (num_per_old != num_per_new) {
      write_now = true;
    }
  }

  return write_now;
}

bool
PeleLM::writeCheckNow() const
{
  bool write_now = false;

  if (m_check_int > 0 && (m_nstep % m_check_int == 0)) {
    write_now = true;
  } else if (m_check_per > 0.0) {
    // Check to see if we've crossed a plot_per interval by comparing
    // the number of intervals that have elapsed for both the current
    // time and the time at the beginning of this timestep.
    int num_per_old = static_cast<int>((m_cur_time - m_dt) / m_check_per);
    int num_per_new = static_cast<int>((m_cur_time) / m_check_per);
    // Before using these, however, we must test for the case where we're
    // within machine epsilon of the next interval. In that case, increment
    // the counter, because we have indeed reached the next plot_per interval
    // at this point.
    const amrex::Real eps =
      std::numeric_limits<amrex::Real>::epsilon() * 10.0 * std::abs(m_cur_time);
    const amrex::Real next_check_time = (num_per_old + 1) * m_check_per;
    if (
      (num_per_new == num_per_old) &&
      std::abs(m_cur_time - next_check_time) <= eps) {
      num_per_new += 1;
    }
    // Similarly, we have to account for the case where the old time is within
    // machine epsilon of the beginning of this interval, so that we don't
    // double count that time threshold -- we already plotted at that time on
    // the last timestep.
    if (
      (num_per_new != num_per_old) &&
      std::abs((m_cur_time - m_dt) - next_check_time) <= eps) {
      num_per_old += 1;
    }
    if (num_per_old != num_per_new) {
      write_now = true;
    }
  }

  return write_now;
}

bool
PeleLM::doTemporalsNow() const
{
  return (m_do_temporals != 0) && (m_nstep % m_temp_int == 0);
}

bool
PeleLM::checkMessage(const std::string& a_action) const
{
  bool take_action = false;

  std::string action_file;
  if (a_action == "dump_and_stop") {
    action_file = "dump_and_stop";
  } else if (a_action == "plt_and_continue") {
    action_file = "plt_and_continue";
  } else if (a_action == "chk_and_continue") {
    action_file = "chk_and_continue";
  } else {
    amrex::Abort("Unknown action in checkMessage()");
  }

  if (m_nstep % m_message_int == 0) {
    int action_flag = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
      FILE* fp = fopen(action_file.c_str(), "r");
      if (fp != nullptr) {
        remove(action_file.c_str());
        action_flag = 1;
        fclose(fp);
      }
    }
    int packed_data[1];
    packed_data[0] = action_flag;
    amrex::ParallelDescriptor::Bcast(
      packed_data, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    take_action = (packed_data[0] != 0);
  }
  return take_action;
}

// Advance one time step.  With peleLM.max_step_retries > 0, a step whose
// chemistry integration fails (checkChemistryFailure) is rejected: the state
// goes back to t^n and the step is redone with dt * peleLM.step_retry_factor,
// up to max_step_retries times.  dt then grows back by amr.dt_change_max per
// step (or returns to amr.fixed_dt).
void
PeleLM::advanceWithRetries()
{
  constexpr int is_init = 0;
  m_dt_retry = -1.0;
  m_step_failed = false;
  if (m_max_step_retries <= 0) {
    Advance(is_init);
    return;
  }

  // Data a failed step changes that Advance does not set again from the
  // t^n state: the reaction term (I_R, the SDC forcing of the first
  // iteration) and the dt history used by computeDt.
  // The backup is kept between steps and reallocated only when the grids
  // change.
  const bool react = (m_incompressible == 0 && m_do_react != 0);
  if (react) {
    m_IR_save.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
      const auto& IR = getLevelDataReactPtr(lev)->I_R;
      auto& save = m_IR_save[lev];
      if (
        !save || save->boxArray() != IR.boxArray() ||
        save->DistributionMap() != IR.DistributionMap() ||
        save->nComp() != IR.nComp() || save->nGrowVect() != IR.nGrowVect()) {
        save = std::make_unique<amrex::MultiFab>(
          IR.boxArray(), IR.DistributionMap(), IR.nComp(), IR.nGrowVect());
      }
      amrex::MultiFab::Copy(*save, IR, 0, 0, IR.nComp(), IR.nGrowVect());
    }
  }
  const amrex::Real dt_save = m_dt;

  for (int nretry = 0;; ++nretry) {
    m_step_failed = false;
    Advance(is_init);
    if (!m_step_failed) {
      break;
    }
    if (nretry >= m_max_step_retries) {
      amrex::Abort(
        "Chemistry integration failed in step " + std::to_string(m_nstep) +
        " after " + std::to_string(m_max_step_retries) +
        " retries (see the CHEMFAIL lines above)");
    }
    // Reject the step: back to t^n (Advance copied new -> old at its start)
    const amrex::Real dt_failed = m_dt;
    copyStateOldToNew(1);
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(
        m_leveldata_new[lev]->press, m_leveldata_old[lev]->press, 0, 0, 1, 1);
      amrex::MultiFab::Copy(
        m_leveldata_new[lev]->gp, m_leveldata_old[lev]->gp, 0, 0,
        AMREX_SPACEDIM, 0);
      if (react) {
        auto& IR = getLevelDataReactPtr(lev)->I_R;
        amrex::MultiFab::Copy(
          IR, *m_IR_save[lev], 0, 0, IR.nComp(), IR.nGrowVect());
      }
    }
    m_dt = dt_save; // computeDt stores it as the previous dt
    m_dt_retry = dt_failed * m_step_retry_factor;
    if (m_dt_retry < m_min_dt) {
      amrex::Abort(
        "Chemistry integration failed in step " + std::to_string(m_nstep) +
        " and the retry dt would be below amr.min_dt (see the CHEMFAIL lines "
        "above)");
    }
    amrex::Print() << " Step " << m_nstep << " rejected, redoing it with dt "
                   << m_dt_retry << " (retry " << nretry + 1 << " of "
                   << m_max_step_retries << ")\n";
  }
  m_dt_retry = -1.0;
}
