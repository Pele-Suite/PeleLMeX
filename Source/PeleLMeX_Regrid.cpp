#include <PeleLMeX.H>
#include <memory>

void
PeleLM::regrid(const int lbase, const amrex::Real time, const bool initial)
{
  BL_PROFILE("PeleLMeX::regrid()");

  if ((m_doLoadBalance == 0) && lbase >= max_level) {
    return;
  }

  // The radiation data live on the level grids: rebuild them on every path
  // below that can change grids or distribution maps.
  auto const reinitRadiation = [&]() {
#ifdef PELE_USE_RADIATION
    if (do_rad_solve) {
#ifdef AMREX_USE_EB
      rad_model->initVars(grids, dmap, m_factory);
#else
      rad_model->initVars(grids, dmap);
#endif
    }
#endif
  };

  if (!m_regrid_file.empty()) {
    regridFromGridFile(lbase, time, initial);
    reinitRadiation();

  } else {

    // Load balance base grid
    if (lbase == 0 && (m_doLoadBalance != 0) && !initial) {

      if (m_verbose > 0) {
        amrex::Print() << " Load balancing level 0 \n";
      }

      computeCosts(0);

      amrex::DistributionMapping test_dmap;
      if (
        balancedDistributionMap(
          *m_costs[0], m_loadBalanceMethod, test_dmap, "LoadBalancing", 1)) {
        RemakeLevel(0, time, grids[0], test_dmap);
        SetDistributionMap(0, test_dmap);
      }
    }

    if (lbase >= max_level) {
      reinitRadiation(); // level 0 may have been load balanced
      return;
    }

    int new_finest;
    amrex::Vector<amrex::BoxArray> new_grids(finest_level + 2);
    MakeNewGrids(lbase, time, new_finest, new_grids);

    BL_ASSERT(new_finest <= finest_level + 1);

    bool coarse_ba_changed = false;
    for (int lev = lbase + 1; lev <= new_finest; ++lev) {
      if (lev <= finest_level) // an old level
      {
        bool ba_changed = (new_grids[lev] != grids[lev]);

        // If initial grid generation or not doing load balancing,
        // remake level only if the grid changed using the default DMap strategy
        if (initial || (m_doLoadBalance == 0)) {
          if (ba_changed || coarse_ba_changed) {
            amrex::BoxArray level_grids = grids[lev];
            amrex::DistributionMapping level_dmap = dmap[lev];
            if (ba_changed) {
              level_grids = new_grids[lev];
              level_dmap = amrex::DistributionMapping(level_grids);
            }
            const auto old_num_setdm = num_setdm;
            RemakeLevel(lev, time, level_grids, level_dmap);
            SetBoxArray(lev, level_grids);
            if (old_num_setdm == num_setdm) {
              SetDistributionMap(lev, level_dmap);
            }
          }

          // When doing load balancing, remake level if grid changed or a better
          // dmap can be obtained
        } else {

          int remakeLevel = 0;

          amrex::BoxArray new_ba;
          amrex::DistributionMapping new_dmap;

          // If the grid changed, let's build a new dmap
          if (ba_changed) {

            remakeLevel = 1;

            new_ba = new_grids[lev];
            new_dmap = amrex::DistributionMapping(new_ba);

            // Get the cost on a LayoutData associated with the new grid
            amrex::LayoutData<amrex::Real> new_cost(new_ba, new_dmap);
            computeCosts(lev, new_cost, m_loadBalanceCost);

            // Every rank builds the same map from the gathered costs
            amrex::Vector<amrex::Real> costsVec(new_ba.size());
            amrex::ParallelDescriptor::GatherLayoutDataToVector(
              new_cost, costsVec,
              amrex::ParallelContext::IOProcessorNumberSub());
            amrex::ParallelDescriptor::Bcast(
              costsVec.data(), costsVec.size(),
              amrex::ParallelContext::IOProcessorNumberSub());
            amrex::Real efficiency = 0.0;
            if (m_loadBalanceMethod == LoadBalanceMethod::SFC) {
              new_dmap = amrex::DistributionMapping::makeSFC(
                costsVec, new_ba, efficiency);
            } else if (m_loadBalanceMethod == LoadBalanceMethod::Knapsack) {
              new_dmap = amrex::DistributionMapping::makeKnapSack(
                costsVec, efficiency, knapsackMaxBoxes(new_ba.size()));
            } else if (m_loadBalanceMethod == LoadBalanceMethod::RoundRobin) {
              new_dmap.RoundRobinProcessorMap(
                amrex::DistributionMapping::ConvertCostRealToLong(costsVec),
                amrex::ParallelDescriptor::NProcs());
            }

            // Let's see if we can get a better dmap
          } else {

            if (m_verbose > 1) {
              amrex::Print() << " Load balancing level " << lev << "\n";
            }

            // Try to build a new dmap with the same old grid
            new_ba = grids[lev];
            computeCosts(lev);
            remakeLevel = static_cast<int>(balancedDistributionMap(
              *m_costs[lev], m_loadBalanceMethod, new_dmap, "LoadBalancing",
              1));
          }

          if (remakeLevel != 0) {
            const auto old_num_setdm = num_setdm;
            RemakeLevel(lev, time, new_ba, new_dmap);
            SetBoxArray(lev, new_ba);
            if (old_num_setdm == num_setdm) {
              SetDistributionMap(lev, new_dmap);
            }
          }
        }
        coarse_ba_changed = ba_changed;
      } else { // a new level, use default DMap strategy
        amrex::DistributionMapping new_dmap(new_grids[lev]);
        const auto old_num_setdm = num_setdm;
        MakeNewLevelFromCoarse(lev, time, new_grids[lev], new_dmap);
        SetBoxArray(lev, new_grids[lev]);
        if (old_num_setdm == num_setdm) {
          SetDistributionMap(lev, new_dmap);
        }
      }
    }

    for (int lev = new_finest + 1; lev <= finest_level; ++lev) {
      ClearLevel(lev);
      ClearBoxArray(lev);
      ClearDistributionMap(lev);
    }

    finest_level = new_finest;

    reinitRadiation();
  }
}

void
PeleLM::MakeNewLevelFromCoarse(
  const int lev,
  const amrex::Real time,
  const amrex::BoxArray& ba,
  const amrex::DistributionMapping& dm)
{
  clearCoveredBoxesCache();
  BL_PROFILE("PeleLMeX::MakeNewLevelFromCoarse()");

  if (m_verbose > 0) {
    amrex::Print() << " Making new level " << lev << " from coarse\n";
    if (m_verbose > 1) {
      auto const dx = geom[lev].CellSizeArray();
      amrex::Real vol = AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
      amrex::Print() << " with " << ba.numPts() << " cells, " << ba.size()
                     << " boxes,"
                     << " over "
                     << static_cast<amrex::Real>(ba.numPts()) * vol /
                          geom[0].ProbSize() * 100
                     << "% of the domain \n";
    }
    if (m_verbose > 3) {
      amrex::Print() << " with BoxArray " << ba << "\n";
    }
  }

  // New level factory
#ifdef AMREX_USE_EB
  std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>> new_fact =
    makeEBFabFactory(geom[lev], ba, dm, {6, 6, 6}, amrex::EBSupport::full);
#else
  std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>> new_fact(
    new amrex::FArrayBoxFactory());
#endif

  // New leveldatas
  auto [n_leveldata_new, n_leveldata_old] = makeLevelData(ba, dm, *new_fact);

  // Mesh-mapping metrics (and the mapping-aware interpolators) must exist
  // BEFORE the coarse->fine fill so the new level is prolonged
  // conservatively.  Use *new_fact since m_factory[lev] is assigned below.
  if (m_mesh_map) {
    m_mesh_map->define(lev, ba, dm, *new_fact, m_nGrowState);
    m_mesh_map->create_map(lev, geom[lev]);
    m_map_eval = m_mesh_map->make_evaluator();
    rebuildMappedInterps();
  }
  defineCellVolume(lev, ba, dm, *new_fact);

  // Fill the leveldata_new
  fillcoarsepatch_state(lev, time, n_leveldata_new->state, m_nGrowState);
  if (m_nAux > 0) {
    fillcoarsepatch_aux(lev, time, n_leveldata_new->auxiliaries, m_nGrowState);
  }
  fillcoarsepatch_gradp(lev, time, n_leveldata_new->gp, 0);
  n_leveldata_new->press.setVal(0.0);

  if (m_incompressible == 0) {
    if (m_has_divu != 0) {
      fillcoarsepatch_divu(lev, time, n_leveldata_new->divu, 0);
    }
  }

  // Move std::unique_ptr into the PeleLM vector
  m_leveldata_old[lev] = std::move(n_leveldata_old);
  m_leveldata_new[lev] = std::move(n_leveldata_new);
  m_factory[lev] = std::move(new_fact);

  if (m_do_react != 0) {
    std::unique_ptr<LevelDataReact> n_leveldatareact(
      new LevelDataReact(ba, dm, *m_factory[lev]));
    fillcoarsepatch_reaction(lev, time, n_leveldatareact->I_R, 0);
    n_leveldatareact->functC.setVal(0.0);
    m_leveldatareact[lev] = std::move(n_leveldatareact);
  }

  if (m_incompressible == 0) {
    // Enforce density / species density consistency
    // only useful when using cell cons interp
    if (m_regrid_interp_method == 1) {
      setRhoToSumRhoY(lev, AmrNewTime);
    }

    // Recompute temperature from interpolated rhoYs and rhoH
    setTemperature(lev, AmrNewTime);

    // Initialize thermodynamic pressure
    setThermoPress(lev, AmrNewTime);
  }

  if (max_level > 0 && lev != max_level) {
    m_coveredMask[lev] = std::make_unique<amrex::iMultiFab>(ba, dm, 1, 0);
  }
  m_resetCoveredMask = 1;

#ifdef PELE_USE_PLASMA
  m_leveldatanlsolve[lev].reset(
    new LevelDataNLSolve(ba, dm, *m_factory[lev], m_nGrowState));
  if (m_do_extraEFdiags) {
    m_ionsFluxes[lev].reset(
      new amrex::MultiFab(ba, dm, NUM_IONS * AMREX_SPACEDIM, 0));
  }
  m_precond_op.reset();
#endif

  // Load balance
  m_costs[lev] = std::make_unique<amrex::LayoutData<amrex::Real>>(ba, dm);

  // DiffusionOp will be recreated
  m_diffusion_op.reset();
  m_mcdiffusion_op.clear();
  m_diffusionTensor_op.reset();

  // Trigger MacProj and NodalProj reset
  m_macProjNeedReset = 1;
  m_nodalProjNeedReset = 1;
  m_extSource[lev] = std::make_unique<amrex::MultiFab>(
    ba, dm, NVAR, amrex::max<int>(m_nGrowAdv, m_nGrowMAC), amrex::MFInfo(),
    *m_factory[lev]);
  m_extSource[lev]->setVal(0.);

  // Recycling-plane storage spans whatever set of AMR levels currently exists
  // and must be rebuilt whenever that changes.
  m_recycling_needs_rebuild = true;
}

void
PeleLM::RemakeLevel(
  const int lev,
  const amrex::Real time,
  const amrex::BoxArray& ba,
  const amrex::DistributionMapping& dm)
{
  clearCoveredBoxesCache();
  BL_PROFILE("PeleLMeX::RemakeLevel()");

  if (m_verbose > 0) {
    amrex::Print() << " Remaking level " << lev << "\n";
    if (m_verbose > 1) {
      auto const dx = geom[lev].CellSizeArray();
      amrex::Real vol = AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
      amrex::Print() << " with " << ba.numPts() << " cells," << ba.size()
                     << " boxes,"
                     << " over "
                     << static_cast<amrex::Real>(ba.numPts()) * vol /
                          geom[0].ProbSize() * 100
                     << "% of the domain \n";
    }
    if (m_verbose > 3) {
      amrex::Print() << " with BoxArray " << ba << "\n";
    }
  }

  // New level factory
#ifdef AMREX_USE_EB
  std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>> new_fact =
    makeEBFabFactory(geom[lev], ba, dm, {6, 6, 6}, amrex::EBSupport::full);
#else
  std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>> new_fact(
    new amrex::FArrayBoxFactory());
#endif

  // New leveldatas
  auto [n_leveldata_new, n_leveldata_old] = makeLevelData(ba, dm, *new_fact);

  // Re-define the mesh-mapping metrics on the new ba/dm and rebuild the
  // interpolators BEFORE the fill, so the remade level uses the current,
  // matching metrics.  Use *new_fact since m_factory[lev] is assigned below.
  if (m_mesh_map) {
    m_mesh_map->define(lev, ba, dm, *new_fact, m_nGrowState);
    m_mesh_map->create_map(lev, geom[lev]);
    m_map_eval = m_mesh_map->make_evaluator();
    rebuildMappedInterps();
  }
  defineCellVolume(lev, ba, dm, *new_fact);

  // Fill the leveldata_new
  fillpatch_state(lev, time, n_leveldata_new->state, m_nGrowState);
  if (m_nAux > 0) {
    fillpatch_aux(lev, time, n_leveldata_new->auxiliaries, m_nGrowState);
  }
  fillpatch_gradp(lev, time, n_leveldata_new->gp, 0);
  n_leveldata_new->press.setVal(0.0);

  if (m_incompressible == 0) {
    if (m_has_divu != 0) {
      fillpatch_divu(lev, time, n_leveldata_new->divu, 1);
    }
  }

  // Move std::unique_ptr into the PeleLM vector
  m_leveldata_old[lev] = std::move(n_leveldata_old);
  m_leveldata_new[lev] = std::move(n_leveldata_new);
  m_factory[lev] = std::move(new_fact);

  if (m_do_react != 0) {
    std::unique_ptr<LevelDataReact> n_leveldatareact(
      new LevelDataReact(ba, dm, *m_factory[lev]));
    fillpatch_reaction(lev, time, n_leveldatareact->I_R, 0);
    n_leveldatareact->functC.setVal(0.0);
    m_leveldatareact[lev] = std::move(n_leveldatareact);
  }

  if (max_level > 0 && lev != max_level) {
    m_coveredMask[lev] = std::make_unique<amrex::iMultiFab>(ba, dm, 1, 0);
  }
  m_resetCoveredMask = 1;

  if (m_incompressible == 0) {
    // Enforce density / species density consistency
    // only useful when using cell cons interp
    if (m_regrid_interp_method == 1) {
      setRhoToSumRhoY(lev, AmrNewTime);
    }

    // Recompute temperature from interpolated rhoYs and rhoH
    setTemperature(lev, AmrNewTime);

    // Initialize thermodynamic pressure
    setThermoPress(lev, AmrNewTime);
  }

#ifdef PELE_USE_PLASMA
  m_leveldatanlsolve[lev].reset(
    new LevelDataNLSolve(ba, dm, *m_factory[lev], m_nGrowState));
  if (m_do_extraEFdiags) {
    m_ionsFluxes[lev].reset(
      new amrex::MultiFab(ba, dm, NUM_IONS * AMREX_SPACEDIM, 0));
  }
  m_precond_op.reset();
#endif

  // Load balance
  m_costs[lev] = std::make_unique<amrex::LayoutData<amrex::Real>>(ba, dm);

  // DiffusionOp will be recreated
  m_diffusion_op.reset();
  m_mcdiffusion_op.clear();
  m_diffusionTensor_op.reset();

  // Trigger MacProj and NodalProj reset
  m_macProjNeedReset = 1;
  m_nodalProjNeedReset = 1;
  m_extSource[lev] = std::make_unique<amrex::MultiFab>(
    ba, dm, NVAR, amrex::max<int>(m_nGrowAdv, m_nGrowMAC), amrex::MFInfo(),
    *m_factory[lev]);
  m_extSource[lev]->setVal(0.);

  // Recycling-plane storage spans whatever set of AMR levels currently exists
  // and must be rebuilt whenever that changes.
  m_recycling_needs_rebuild = true;
}

void
PeleLM::ClearLevel(const int lev)
{
  clearCoveredBoxesCache();
  BL_PROFILE("PeleLMeX::ClearLevel()");

  m_leveldata_old[lev].reset();
  m_leveldata_new[lev].reset();
  if (m_do_react != 0) {
    m_leveldatareact[lev].reset();
  }
  if (max_level > 0 && lev != max_level) {
    m_coveredMask[lev].reset();
  }
  m_baChem[lev].reset();
  m_dmapChem[lev].reset();
  m_factory[lev].reset();
  m_diffusion_op.reset();
  m_mcdiffusion_op.clear();
  m_diffusionTensor_op.reset();
  macproj.reset();
  m_nodalproj.reset();
#ifdef PELE_USE_PLASMA
  m_leveldatanlsolve[lev].reset();
  if (m_do_extraEFdiags) {
    m_ionsFluxes[lev].reset();
  }
#endif
  m_extSource[lev]->clear();

  m_costs[lev].reset();
  m_loadBalanceEff[lev] = -1.0;

  // Mesh mapping metric fields (if enabled; otherwise no-op)
  if (m_mesh_map) {
    m_mesh_map->clear_level(lev);
    m_mapped_interps.clear();
  }
  m_cellVol[lev].clear();
  // Recycling-plane storage covers all current levels; flag for rebuild.
  m_recycling_needs_rebuild = true;
}

int
PeleLM::knapsackMaxBoxes(const amrex::Long a_nboxes) const
{
  const amrex::Real navg =
    static_cast<amrex::Real>(a_nboxes) /
    static_cast<amrex::Real>(amrex::ParallelDescriptor::NProcs());
  return static_cast<int>(amrex::max<amrex::Real>(
    std::round(m_loadBalanceKSfactor * navg), std::ceil(navg)));
}

bool
PeleLM::balancedDistributionMap(
  const amrex::LayoutData<amrex::Real>& a_costs,
  const int a_method,
  amrex::DistributionMapping& a_dmap,
  const std::string& a_what,
  const int a_verbose)
{
  // No cost yet (the chemistry function-call counts before the first
  // reaction step): nothing to balance, and no efficiency (AMReX divides by
  // the largest cost per rank). Keep the map.
  amrex::Real totalCost = 0.0;
  for (amrex::MFIter mfi(a_costs); mfi.isValid(); ++mfi) {
    totalCost += a_costs[mfi];
  }
  amrex::ParallelDescriptor::ReduceRealSum(totalCost);
  if (totalCost <= 0.0) {
    a_dmap = a_costs.DistributionMap();
    return false;
  }

  // Efficiency: mean cost per rank over the largest. Both are set on the IO
  // rank only, which builds the map and broadcasts it.
  const int root = amrex::ParallelDescriptor::IOProcessorNumber();
  const bool isRoot = amrex::ParallelDescriptor::MyProc() == root;
  amrex::Real currentEfficiency = 0.0;
  amrex::Real testEfficiency = 0.0;

  if (a_method == LoadBalanceMethod::SFC) {
    a_dmap = amrex::DistributionMapping::makeSFC(
      a_costs, currentEfficiency, testEfficiency, true, root);
  } else if (a_method == LoadBalanceMethod::Knapsack) {
    a_dmap = amrex::DistributionMapping::makeKnapSack(
      a_costs, currentEfficiency, testEfficiency,
      knapsackMaxBoxes(a_costs.size()), true, root);
  } else if (a_method == LoadBalanceMethod::RoundRobin) {
    // As makeSFC and makeKnapSack do: built on the root, unsorted (sorting
    // takes a collective), then broadcast
    amrex::Vector<amrex::Real> rcost(a_costs.size());
    amrex::ParallelDescriptor::GatherLayoutDataToVector(a_costs, rcost, root);
    amrex::Vector<int> pmap(a_costs.size());
    if (isRoot) {
      amrex::DistributionMapping test_dmap;
      test_dmap.RoundRobinProcessorMap(
        amrex::DistributionMapping::ConvertCostRealToLong(rcost),
        amrex::ParallelDescriptor::NProcs(), false);
      amrex::DistributionMapping::ComputeDistributionMappingEfficiency(
        a_costs.DistributionMap(), rcost, &currentEfficiency);
      amrex::DistributionMapping::ComputeDistributionMappingEfficiency(
        test_dmap, rcost, &testEfficiency);
      pmap = test_dmap.ProcessorMap();
    }
    amrex::ParallelDescriptor::Bcast(pmap.data(), pmap.size(), root);
    a_dmap = amrex::DistributionMapping(std::move(pmap));
  } else {
    amrex::Abort("PeleLM::balancedDistributionMap: unknown method");
  }

  // The IO rank decides whether the new map is better enough
  int better = 0;
  if (isRoot && m_loadBalanceEffRatioThreshold > 0.0) {
    better = static_cast<int>(
      testEfficiency > m_loadBalanceEffRatioThreshold * currentEfficiency);
  }
  amrex::ParallelDescriptor::Bcast(&better, 1, root);

  if (m_verbose > a_verbose && better != 0) {
    amrex::Print() << " Current " << a_what
                   << " efficiency: " << currentEfficiency << "\n"
                   << " Test " << a_what << " efficiency: " << testEfficiency
                   << " \n";
  }
  return better != 0;
}

void
PeleLM::computeCosts(
  const int a_lev,
  amrex::LayoutData<amrex::Real>& a_costs,
  const int a_costMethod)
{
  switch (a_costMethod) {
  case LoadBalanceCost::Ncell: {
    for (amrex::MFIter mfi(a_costs, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = static_cast<amrex::Real>(mfi.validbox().numPts());
    }
    return;
  }
  case LoadBalanceCost::ChemFunctCallAvg: {
    amrex::MultiFab costMF(a_costs.boxArray(), a_costs.DistributionMap(), 1, 0);
    fillpatch_chemFunctCall(a_lev, m_cur_time, costMF, 0);
    for (amrex::MFIter mfi(costMF, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = costMF[mfi].sum<amrex::RunOn::Device>(mfi.validbox(), 0) /
                     static_cast<amrex::Real>(mfi.validbox().numPts());
    }
    return;
  }
  case LoadBalanceCost::ChemFunctCallMax: {
    amrex::MultiFab costMF(a_costs.boxArray(), a_costs.DistributionMap(), 1, 0);
    fillpatch_chemFunctCall(a_lev, m_cur_time, costMF, 0);
    for (amrex::MFIter mfi(costMF, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = costMF[mfi].max<amrex::RunOn::Device>(mfi.validbox(), 0);
    }
    return;
  }
  case LoadBalanceCost::ChemFunctCallSum: {
    amrex::MultiFab costMF(a_costs.boxArray(), a_costs.DistributionMap(), 1, 0);
    fillpatch_chemFunctCall(a_lev, m_cur_time, costMF, 0);
    for (amrex::MFIter mfi(costMF, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = costMF[mfi].sum<amrex::RunOn::Device>(mfi.validbox(), 0);
    }
    return;
  }
  case LoadBalanceCost::UserDefinedDerivedAvg: {
    amrex::MultiFab costMF(a_costs.boxArray(), a_costs.DistributionMap(), 1, 0);
    costMF.setVal(0.0);
    std::unique_ptr<amrex::MultiFab> mf;
    mf = derive("derUserDefined", m_cur_time, a_lev, 0);
    costMF.ParallelCopy(*mf, 0, 0, 1);
    for (amrex::MFIter mfi(costMF, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = costMF[mfi].sum<amrex::RunOn::Device>(mfi.validbox(), 0) /
                     static_cast<amrex::Real>(mfi.validbox().numPts());
    }
    return;
  }
  case LoadBalanceCost::UserDefinedDerivedSum: {
    amrex::MultiFab costMF(a_costs.boxArray(), a_costs.DistributionMap(), 1, 0);
    costMF.setVal(0.0);
    std::unique_ptr<amrex::MultiFab> mf;
    mf = derive("derUserDefined", m_cur_time, a_lev, 0);
    costMF.ParallelCopy(*mf, 0, 0, 1);
    for (amrex::MFIter mfi(costMF, false); mfi.isValid(); ++mfi) {
      a_costs[mfi] = costMF[mfi].sum<amrex::RunOn::Device>(mfi.validbox(), 0);
    }
    return;
  }
  default:
    amrex::Abort(" Unknown cost estimate method !");
  }
}

void
PeleLM::computeCosts(const int a_lev)
{
  computeCosts(a_lev, *m_costs[a_lev], m_loadBalanceCost);
}

void
PeleLM::resetMacProjector()
{
  // If nothing has changed, just go back
  if ((m_macProjNeedReset == 0) && (m_macProjOldSize == finest_level + 1)) {
    return;
  }

  // MacProj
#ifdef AMREX_USE_EB
  macproj = std::make_unique<Hydro::MacProjector>(
    Geom(0, finest_level),
    amrex::MLMG::Location::FaceCentroid, // Location of mac velocity
    amrex::MLMG::Location::FaceCentroid, // Location of beta
    amrex::MLMG::Location::CellCenter);  // Location of solution variable phi
#else
  macproj = std::make_unique<Hydro::MacProjector>(Geom(0, finest_level));
#endif

  // Store the old MacProj size and switch off reset flag
  m_macProjOldSize = finest_level + 1;
  m_macProjNeedReset = 0;
}

void
PeleLM::regridFromGridFile(
  const int lbase, const amrex::Real time, const bool /*initial*/)
{
  const int new_finest = static_cast<int>(m_regrid_ba.size());
  amrex::Vector<amrex::BoxArray> new_grids(finest_level + 2);
  BL_ASSERT(new_finest <= finest_level + 1);

  bool coarse_ba_changed = false;
  for (int lev = lbase + 1; lev <= new_finest; ++lev) {
    new_grids[lev] = m_regrid_ba[lev - 1];
    if (lev <= finest_level) { // an old level
      bool ba_changed = (new_grids[lev] != grids[lev]);
      if (ba_changed || coarse_ba_changed) {
        amrex::BoxArray level_grids = grids[lev];
        amrex::DistributionMapping level_dmap = dmap[lev];
        if (ba_changed) {
          level_grids = new_grids[lev];
          level_dmap = amrex::DistributionMapping(level_grids);
        }
        const auto old_num_setdm = num_setdm;
        RemakeLevel(lev, time, level_grids, level_dmap);
        SetBoxArray(lev, level_grids);
        if (old_num_setdm == num_setdm) {
          SetDistributionMap(lev, level_dmap);
        }
      }
      coarse_ba_changed = ba_changed;
      ;
    } else { // a new level
      amrex::DistributionMapping new_dmap(new_grids[lev]);
      const auto old_num_setdm = num_setdm;
      MakeNewLevelFromCoarse(lev, time, new_grids[lev], new_dmap);
      SetBoxArray(lev, new_grids[lev]);
      if (old_num_setdm == num_setdm) {
        SetDistributionMap(lev, new_dmap);
      }
    }
  }
  for (int lev = new_finest + 1; lev <= finest_level; ++lev) {
    ClearLevel(lev);
    ClearBoxArray(lev);
    ClearDistributionMap(lev);
  }

  finest_level = new_finest;
}
