#include <PeleLMeX.H>
#include <PeleLMeX_DiffusionOp.H>
#include <AMReX_ParmParse.H>
#include <AMReX_String.H>
#include <AMReX_VisMF.H>
#include <AMReX_GMRES_MLMG.H>
#include <string>
#include <type_traits>
#include <utility>
#ifdef AMREX_USE_HYPRE
#include <AMReX_HypreMLABecLap.H>
#endif

#ifdef AMREX_USE_EB
#include <AMReX_EB_Redistribution.H>
#include <AMReX_EBFArrayBox.H>
#endif

namespace {
// MLCellLinOp's coarse/fine limiter (bound-preserving coarse/fine ghost
// values: setCFLimiter, computeCFLimiter, tightenCFLimiter) is recent in
// AMReX: detect it so that PeleLMeX still builds against an AMReX without it.
template <typename Op, typename = void>
struct HasCFLimiter : std::false_type
{
};
template <typename Op>
struct HasCFLimiter<
  Op,
  std::void_t<
    decltype(std::declval<Op&>().setCFLimiter(true)),
    decltype(std::declval<Op&>().hasCFLimiter()),
    decltype(std::declval<Op&>().computeCFLimiter(
      std::declval<const amrex::Vector<const amrex::MultiFab*>&>())),
    decltype(std::declval<Op&>().tightenCFLimiter(
      std::declval<const amrex::Vector<const amrex::MultiFab*>&>()))>>
  : std::true_type
{
};

// Turn the limiter on; returns false if the operator does not provide it.
template <typename Op>
bool
enableCFLimiter(Op& a_op)
{
  if constexpr (HasCFLimiter<Op>::value) {
    a_op.setCFLimiter(true);
    return true;
  } else {
    amrex::ignore_unused(a_op);
    return false;
  }
}

template <typename Op>
bool
cfLimiterOn(const Op& a_op)
{
  if constexpr (HasCFLimiter<Op>::value) {
    return a_op.hasCFLimiter();
  } else {
    amrex::ignore_unused(a_op);
    return false;
  }
}

// The operator holds the limiter weights, and only these calls change them.
// Set them from a_sol: the largest that keep the coarse/fine ghost values of
// a_sol between the coarse value and the first fine value.
template <typename Op>
void
cfLimiterCompute(Op& a_op, const amrex::Vector<amrex::MultiFab>& a_sol)
{
  if constexpr (HasCFLimiter<Op>::value) {
    if (a_op.hasCFLimiter()) {
      a_op.computeCFLimiter(amrex::GetVecOfConstPtrs(a_sol));
    }
  } else {
    amrex::ignore_unused(a_op, a_sol);
  }
}

// Decrease the weights where they do not bound the ghost values of a_sol;
// returns the number decreased (0: the operator is unchanged).
template <typename Op>
amrex::Long
cfLimiterTighten(Op& a_op, const amrex::Vector<amrex::MultiFab>& a_sol)
{
  if constexpr (HasCFLimiter<Op>::value) {
    if (a_op.hasCFLimiter()) {
      return a_op.tightenCFLimiter(amrex::GetVecOfConstPtrs(a_sol));
    }
  } else {
    amrex::ignore_unused(a_op, a_sol);
  }
  return 0;
}

// Map an input bottom_solver name onto MLMG's BottomSolver; aborts on an
// unknown name so that typos are not silently ignored.
amrex::MLMG::BottomSolver
parseBottomSolver(const std::string& name, const std::string& prefix)
{
  using BS = amrex::MLMG::BottomSolver;
  if (name == "smoother") {
    return BS::smoother;
  }
  if (name == "bicgstab" || name == "bicg") {
    return BS::bicgstab;
  }
  if (name == "cg") {
    return BS::cg;
  }
  if (name == "bicgcg") {
    return BS::bicgcg;
  }
  if (name == "cgbicg") {
    return BS::cgbicg;
  }
  if (name == "hypre") {
#ifdef AMREX_USE_HYPRE
    return BS::hypre;
#else
    amrex::Abort(
      prefix + ".bottom_solver = hypre requires PeleLMeX built with hypre "
               "(GNU make USE_HYPRE = TRUE, CMake PELE_ENABLE_HYPRE = ON)");
#endif
  }
  if (name == "petsc") {
#ifdef AMREX_USE_PETSC
    return BS::petsc;
#else
    amrex::Abort(
      prefix + ".bottom_solver = petsc requires PeleLMeX built with PETSc "
               "(GNU make USE_PETSC = TRUE)");
#endif
  }
  if (name == "algmg") {
    return BS::algmg;
  }
  amrex::Abort(
    prefix + ".bottom_solver: unknown value '" + name +
    "' (smoother, bicgstab, cg, bicgcg, cgbicg, hypre, petsc, algmg)");
  return BS::Default; // not reached; amrex::Abort is not [[noreturn]]
}

// Bottom solvers that assemble a matrix: single-component systems only
bool
isMatrixBottomSolver(amrex::MLMG::BottomSolver bs)
{
  using BS = amrex::MLMG::BottomSolver;
  return bs == BS::hypre || bs == BS::petsc || bs == BS::algmg;
}

// Apply the user-selected bottom solver; an empty name keeps the default
void
setBottomSolver(
  amrex::MLMG& mlmg,
  const std::string& name,
  const std::string& prefix,
  const std::string& hypre_namespace,
  const amrex::Real bottom_rtol)
{
  if (name.empty()) {
    return;
  }
  mlmg.setBottomSolver(parseBottomSolver(name, prefix));
#ifdef AMREX_USE_HYPRE
  if (mlmg.getBottomSolver() == amrex::MLMG::BottomSolver::hypre) {
    mlmg.setHypreOptionsNamespace(hypre_namespace);
  }
#else
  amrex::ignore_unused(hypre_namespace);
#endif
  if (bottom_rtol > 0.0) {
    mlmg.setBottomTolerance(bottom_rtol);
  }
}
} // namespace

//---------------------------------------------------------------------------------------
// Diffusion Operator

DiffusionOp::DiffusionOp(
  PeleLM* a_pelelm, const int ncomp, const bool a_bounded_fields)
  : m_pelelm(a_pelelm), m_ncomp(ncomp)
{
  BL_PROFILE("DiffusionOp::DiffusionOp()");
  readParameters();

  // The matrix-based solvers handle single-component systems only: solve
  // the components of a multi-component operator (species) one at a time.
  // Not in the initializer list: useMatrixSolver needs readParameters first
  // NOLINTNEXTLINE(cppcoreguidelines-prefer-member-initializer)
  m_ncomp_solve = useMatrixSolver() ? 1 : m_ncomp;

  // Solve LPInfo
  amrex::LPInfo info_solve;
  info_solve.setAgglomeration(true);
  info_solve.setConsolidation(true);
  info_solve.setMaxCoarseningLevel(m_mg_max_coarsening_level);

  // Apply LPInfo (no coarsening)
  amrex::LPInfo info_apply;
  info_apply.setMaxCoarseningLevel(0);

#ifdef AMREX_USE_EB
  // Get vector of EB Factory
  amrex::Vector<amrex::EBFArrayBoxFactory const*> ebfactVec;
  for (int lev = 0; lev <= m_pelelm->finestLevel(); ++lev) {
    ebfactVec.push_back(&(m_pelelm->EBFactory(lev)));
  }
#endif

  // Scalar apply op.
#ifdef AMREX_USE_EB
  m_scal_apply_op = std::make_unique<amrex::MLEBABecLap>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_apply,
    ebfactVec, m_ncomp);
#else
  const amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>&
    empty_factory = {};
  m_scal_apply_op = std::make_unique<amrex::MLABecLaplacian>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_apply,
    empty_factory, m_ncomp);
#endif
  m_scal_apply_op->setMaxOrder(m_mg_maxorder);

  // Scalar solve op.
#ifdef AMREX_USE_EB
  m_scal_solve_op = std::make_unique<amrex::MLEBABecLap>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_solve,
    ebfactVec, m_ncomp_solve);
#else
  m_scal_solve_op = std::make_unique<amrex::MLABecLaplacian>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_solve,
    empty_factory, m_ncomp_solve);
#endif
  m_scal_solve_op->setMaxOrder(m_mg_maxorder);

  // Operators for bounded fields (species mass fractions, auxiliary
  // scalars): optionally keep the coarse/fine ghost values between the coarse
  // value and the first fine value, which prevents the high-order coarse/fine
  // stencil from driving them negative.
  if (m_cf_limit != 0 && a_bounded_fields) {
    const bool ok =
      enableCFLimiter(*m_scal_apply_op) && enableCFLimiter(*m_scal_solve_op);
    if (!ok) {
      amrex::Abort(
        "diffusion.cf_limit requires an AMReX with "
        "MLCellLinOp::setCFLimiter");
    }
  }

  // Gradient op. : scalar/coefficient already preset
#ifdef AMREX_USE_EB
  m_gradient_op = std::make_unique<amrex::MLEBABecLap>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_apply,
    ebfactVec, m_ncomp);
#else
  m_gradient_op = std::make_unique<amrex::MLABecLaplacian>(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_apply,
    empty_factory, m_ncomp);
#endif
  m_gradient_op->setMaxOrder(m_mg_maxorder);
  m_gradient_op->setScalars(0.0, 1.0);
  for (int lev = 0; lev <= m_pelelm->finestLevel(); ++lev) {
    m_gradient_op->setBCoeffs(lev, -1.0);
  }
}

void
DiffusionOp::diffuse_scalar(
  amrex::Vector<amrex::MultiFab*> const& a_phi,
  const int phi_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_rhs,
  const int rhs_comp,
  amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const& a_flux,
  const int flux_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_acoeff,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
  const int bcoeff_comp,
  amrex::Vector<amrex::BCRec> a_bcrec,
  const int ncomp,
  const int isPoissonSolve,
  const amrex::Real a_dt,
  amrex::Vector<amrex::MultiFab const*> const& a_boundary,
  const std::string& a_label)
{
  BL_PROFILE("DiffusionOp::diffuse_scalar()");

  //----------------------------------------------------------------
  // What are we dealing with ?
  const int have_density = (a_density.empty()) ? 0 : 1;
  const int have_fluxes = (a_flux.empty()) ? 0 : 1;
  const int have_acoeff = (a_acoeff.empty()) ? 0 : 1;
  const int have_bcoeff = (a_bcoeff.empty()) ? 0 : 1;
  const int have_boundary = (a_boundary.empty()) ? 0 : 1;

  //----------------------------------------------------------------
  // Checks
  AMREX_ASSERT(m_ncomp == 1 || m_ncomp == ncomp);
  AMREX_ASSERT(a_phi[0]->nComp() >= phi_comp + ncomp);
  AMREX_ASSERT(a_rhs[0]->nComp() >= rhs_comp + ncomp);
  if (have_fluxes != 0) {
    AMREX_ASSERT(a_flux[0][0]->nComp() >= flux_comp + ncomp);
  }
  if (have_bcoeff != 0) {
    AMREX_ASSERT(a_bcoeff[0]->nComp() >= bcoeff_comp + ncomp);
    AMREX_ASSERT(a_bcrec.size() >= ncomp);
  }

  const int finest_level = m_pelelm->finestLevel();

  //----------------------------------------------------------------
  // Duplicate phi_old to include rho scaling
  // include 1 ghost cell to provide levelBC
  // NOTE: this is a bit weird for species: since we already updated the density
  // after adv., when we divide by \rho, it is inconsistent. But it only matters
  // if it screws up the ghost cell values 'cause interiors are just an initial
  // solution for the solve.
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), ncomp, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
  }
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(
        phi[lev], *a_phi[lev], phi_comp, 0, ncomp, phi[lev].nGrowVect());
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      auto const& phi_ma = phi[lev].arrays();
      amrex::ParallelFor(
        phi[lev], phi[lev].nGrowVect(), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          amrex::Array4<amrex::Real const> a_phi_arr(
            a_phi_ma[box_no], phi_comp);
          phi_ma[box_no](i, j, k, n) =
            a_phi_arr(i, j, k, n) / a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }
  //----------------------------------------------------------------
  // Setup solve LinearOp coefficients
  // LinOp is \alpha A \phi - \beta \nabla \cdot B \nabla \phi = rhs
  // => \alpha = 1.0, A is a_acoeff if provided, 1.0 otherwise
  // => \beta = a_dt, B face centered diffusivity bcoeff^{np1,k}
  //
  // Under mesh mapping: the equivalent operator in Xi-space is
  //     alpha A . J . phi - beta div_Xi . (B . J/fac^2 grad_Xi phi) = J . rhs
  // so we scale A by detJ_cc, B on face i by J/fac_i^2, and rhs by detJ_cc.

  const bool mesh_mapping = m_pelelm->hasMeshMapping();
  auto* mm = mesh_mapping ? m_pelelm->meshMap() : nullptr;

  // Build scaled A-coeff scratch (only when mesh_mapping).  Carries
  // either (a_acoeff . detJ) or (detJ) depending on whether the caller
  // provided an A-coefficient MF.
  amrex::Vector<amrex::MultiFab> acoeff_scaled;
  if (mesh_mapping) {
    acoeff_scaled.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
      acoeff_scaled[lev].define(
        a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), 1, 0,
        amrex::MFInfo(), a_phi[lev]->Factory());
      if (have_acoeff != 0) {
        amrex::MultiFab::Copy(acoeff_scaled[lev], *a_acoeff[lev], 0, 0, 1, 0);
      } else {
        acoeff_scaled[lev].setVal(1.0);
      }
      amrex::MultiFab::Multiply(
        acoeff_scaled[lev], mm->detJ_cc(lev), 0, 0, 1, 0);
    }
  }

  const amrex::Real alpha = (isPoissonSolve != 0) ? 0.0 : 1.0;
  const amrex::Real beta = a_dt;
  m_scal_solve_op->setScalars(alpha, beta);
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (mesh_mapping) {
      m_scal_solve_op->setACoeffs(lev, acoeff_scaled[lev]);
    } else if (have_acoeff != 0) {
      m_scal_solve_op->setACoeffs(lev, *a_acoeff[lev]);
    } else {
      m_scal_solve_op->setACoeffs(lev, 1.0);
    }
  }

  //----------------------------------------------------------------
  // Solve and get fluxes on a m_ncomp_solve component basis
  for (int comp = 0; comp < ncomp; comp += m_ncomp_solve) {

    // Aliases
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> fluxes(
      finest_level + 1);
    amrex::Vector<amrex::MultiFab> component;
    amrex::Vector<amrex::MultiFab> rhs;
    amrex::Vector<amrex::MultiFab> boundary;
    // Face diffusivities of all levels (the composite hypre solve needs them)
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> bcoeff_lev(
      finest_level + 1);

    // Allow for component specific LinOp BC
    m_scal_solve_op->setDomainBC(
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec[comp]),
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec[comp]));

    // Set aliases and bcoeff comp
    for (int lev = 0; lev <= finest_level; ++lev) {
      if (have_fluxes != 0) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          fluxes[lev][idim] = new amrex::MultiFab(
            *a_flux[lev][idim], amrex::make_alias, flux_comp + comp,
            m_ncomp_solve);
        }
      }

      if (have_bcoeff != 0) {
        constexpr int doZeroVisc = 1;
        constexpr int addTurbContrib = 1;
        amrex::Vector<amrex::BCRec> subBCRec = {
          a_bcrec.begin() + comp, a_bcrec.begin() + comp + m_ncomp_solve};
        bcoeff_lev[lev] = m_pelelm->getDiffusivity(
          lev, bcoeff_comp + comp, m_ncomp_solve, doZeroVisc, subBCRec,
          *a_bcoeff[lev], addTurbContrib);
        auto& bcoeff_ec = bcoeff_lev[lev];
        if (mesh_mapping) {
          // bcoeff_i -> (J/fac_i^2) . bcoeff on face i
          for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
            const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
            const auto& b_ma = bcoeff_ec[idim].arrays();
            const int nc = idim;
            amrex::ParallelFor(
              bcoeff_ec[idim], amrex::IntVect(0), m_ncomp_solve,
              [=] AMREX_GPU_DEVICE(
                int box_no, int i, int j, int k, int n) noexcept {
                const amrex::Real f = fac_ma[box_no](i, j, k, nc);
                const amrex::Real dJ = detJ_ma[box_no](i, j, k);
                b_ma[box_no](i, j, k, n) *= dJ / (f * f);
              });
          }
          amrex::Gpu::streamSynchronize();
        }
#ifdef AMREX_USE_EB
        m_scal_solve_op->setBCoeffs(
          lev, GetArrOfConstPtrs(bcoeff_ec),
          amrex::MLMG::Location::FaceCentroid);
#else
        m_scal_solve_op->setBCoeffs(lev, GetArrOfConstPtrs(bcoeff_ec));
#endif
      } else {
        m_scal_solve_op->setBCoeffs(lev, 1.0);
      }

      component.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp_solve);
      if (mesh_mapping) {
        // Scale rhs by detJ: rhs = a_rhs . J.  Use scratch to leave
        // the caller-owned a_rhs bit-exactly untouched.
        rhs.emplace_back(
          a_rhs[lev]->boxArray(), a_rhs[lev]->DistributionMap(), m_ncomp_solve,
          0, amrex::MFInfo(), a_rhs[lev]->Factory());
        amrex::MultiFab::Copy(
          rhs.back(), *a_rhs[lev], rhs_comp + comp, 0, m_ncomp_solve, 0);
        for (int n = 0; n < m_ncomp_solve; ++n) {
          amrex::MultiFab::Multiply(rhs.back(), mm->detJ_cc(lev), 0, n, 1, 0);
        }
      } else {
        rhs.emplace_back(
          *a_rhs[lev], amrex::make_alias, rhs_comp + comp, m_ncomp_solve);
      }
      if (have_boundary != 0) {
        boundary.emplace_back(
          *a_boundary[lev], amrex::make_alias, comp, m_ncomp_solve);
      } else {
        boundary.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp_solve);
      }
      m_scal_solve_op->setLevelBC(lev, &boundary[lev]);
    }

    // Setup linear solver
    amrex::MLMG mlmg(*m_scal_solve_op);

    const std::string& mg_variable = a_label;
    const bool is_species = (mg_variable == "Species");
    const bool is_temperature = (mg_variable == "Temperature");
    if (m_mg_verbose > 0) {
      if (!is_temperature) {
        amrex::Print() << "MLMG: " << mg_variable << " Diffusion\n";
      } else {
        amrex::Print() << "MLMG: DeltaT solve [" << m_pelelm->m_deltaTIter
                       << "]\n";
      }
    }

    // Maximum iterations for MultiGrid / ConjugateGradients may change for
    // debugging purposes
    int max_iter = m_mg_max_iter;
    if (m_pelelm->m_mlmg_fail_plt_residuals) {

      bool sdc_iters_met = (m_pelelm->m_sdcIter >= m_mg_fail_sdc_miniter);
      bool limit_max_iter = false;

      if (is_species) {
        // Species diffusion: only SDC iter matters
        if (
          sdc_iters_met && (m_mg_fail_species_maxiter_after_sdc_miniter > 0)) {
          limit_max_iter = true;
          max_iter = m_mg_fail_species_maxiter_after_sdc_miniter;
        }
      } else if (is_temperature) {
#ifndef USE_MANIFOLD_EOS
        // Temperature diffusion: check both SDC and deltaT iters
        bool dT_iters_met =
          (m_pelelm->m_deltaTIter >= m_mg_fail_deltaT_miniter);
        limit_max_iter = sdc_iters_met && dT_iters_met &&
                         (m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter > 0);
        if (limit_max_iter) {
          max_iter = m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter;
        }
#endif
      }

      // Print diagnostic message if limit was applied
      if (limit_max_iter) {
        if (is_species) {
          amrex::Print() << "      Limiting species diffusion MLMG max_iter to "
                         << max_iter << " (SDC iter [" << m_pelelm->m_sdcIter
                         << "] >= " << m_mg_fail_sdc_miniter << ")\n";
        } else {
          amrex::Print()
            << "      Limiting temperature diffusion MLMG max_iter to "
            << max_iter << " (SDC iter [" << m_pelelm->m_sdcIter
            << "] >= " << m_mg_fail_sdc_miniter << ", deltaT solve ["
            << m_pelelm->m_deltaTIter << "] >= " << m_mg_fail_deltaT_miniter
            << ")\n";
        }
      }
    }

    mlmg.setMaxIter(max_iter);
    mlmg.setMaxFmgIter(m_mg_max_fmg_iter);
    mlmg.setBottomMaxIter(m_mg_bottom_maxiter);
    setBottomSolver(
      mlmg, m_mg_bottom_solver, "diffusion", m_hypre_namespace,
      m_mg_bottom_rtol);
    mlmg.setMultigridType(m_mg_type);

    // Verbosity
    mlmg.setVerbose(m_mg_verbose);
    mlmg.setBottomVerbose(m_mg_bottom_verbose);

    mlmg.setPreSmooth(m_num_pre_smooth);
    mlmg.setPostSmooth(m_num_post_smooth);

    // The composite solve is for the diffusion (Helmholtz) solves; Poisson
    // solves (alpha = 0, e.g. the plasma electric field, which can be
    // singular and have beta < 0) stay with MLMG
    const bool use_composite = m_use_mlhypre && (isPoissonSolve == 0);
    amrex::ignore_unused(use_composite); // EB builds without hypre

    // One linear solve with the limiter weights the operator holds
    auto solve_once = [&]() {
      if (m_use_gmres) {
        // GMRES preconditioned by MLMG, e.g. for stretched meshes with AMR
        amrex::GMRESMLMG gmsolver(mlmg);
        gmsolver.setVerbose(m_mg_verbose);
        gmsolver.setMaxIters(max_iter);
        gmsolver.setPrecondNumIters(m_gmres_precond_iters);
        gmsolver.solve(
          GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol,
          m_mg_atol);
        if (m_mg_verbose > 0) {
          amrex::Print() << "GMRES(MLMG): " << mg_variable
                         << " diffusion: " << gmsolver.getNumIters()
                         << " iterations, residual "
                         << gmsolver.getResidualNorm() << "\n";
        }
        if (gmsolver.getGMRES().getStatus() != 0) {
          amrex::Abort(
            "GMRES(MLMG) for " + mg_variable + " diffusion failed to converge");
        }
        mlmg.prepareForFluxes(GetVecOfConstPtrs(component));
      } else if (!m_pelelm->m_mlmg_fail_plt_residuals) {
        mlmg.solve(
          GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol,
          m_mg_atol);
      } else {
        mlmg.setThrowException(true);
        mlmg.setConvergenceNormType(amrex::MLMGNormType::bnorm);

        try {
          mlmg.solve(
            GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol,
            m_mg_atol);
        } catch (const std::exception& e) {
          amrex::Print() << "\n"
                         << "  *** " << mg_variable
                         << " diffusion MLMG solve failed (non-EB)! ***\n"
                         << "  Error: " << e.what() << "\n"
                         << "  Dumping residuals for debugging...\n";
          const std::string m_solver_type =
            amrex::toLower(mg_variable + "_diffusion");
          m_pelelm->WriteMLMGResidual(
            mlmg, GetVecOfPtrs(component), GetVecOfConstPtrs(rhs),
            m_solver_type, m_pelelm->m_nstep);

          amrex::Abort("MLMG solve for scalar diffusion failed");
        }
      }
    };

    // Solve
#ifdef AMREX_USE_HYPRE
    if (use_composite) {
      // Composite (all AMR levels) solve with hypre, one component at a time
      amrex::Vector<amrex::MultiFab> ones;
      amrex::Vector<amrex::MultiFab const*> acoefs(finest_level + 1);
      amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>>
        bcoefs(finest_level + 1);
      amrex::Vector<amrex::MultiFab> rhs0; // rhs without ghost cells
      if (!mesh_mapping && have_acoeff == 0) {
        ones.resize(finest_level + 1);
      }
      for (int lev = 0; lev <= finest_level; ++lev) {
        if (mesh_mapping) {
          acoefs[lev] = &acoeff_scaled[lev];
        } else if (have_acoeff != 0) {
          acoefs[lev] = a_acoeff[lev];
        } else {
          ones[lev].define(
            phi[lev].boxArray(), phi[lev].DistributionMap(), 1, 0);
          ones[lev].setVal(1.0);
          acoefs[lev] = &ones[lev];
        }
        if (have_bcoeff == 0) {
          for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            bcoeff_lev[lev][idim].define(
              amrex::convert(
                phi[lev].boxArray(), amrex::IntVect::TheDimensionVector(idim)),
              phi[lev].DistributionMap(), 1, 0);
            bcoeff_lev[lev][idim].setVal(1.0);
          }
        }
        bcoefs[lev] = GetArrOfConstPtrs(bcoeff_lev[lev]);
        rhs0.emplace_back(
          rhs[lev].boxArray(), rhs[lev].DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(rhs0.back(), rhs[lev], 0, 0, 1, 0);
      }
      // The EB is a homogeneous Neumann boundary here (the Dirichlet EB
      // solves use the other overload)
      compositeSolve(
        compositeOp(false), alpha, beta, acoefs, bcoefs, a_bcrec[comp],
        GetVecOfConstPtrs(boundary), GetVecOfPtrs(component),
        GetVecOfConstPtrs(rhs0), max_iter, comp, mg_variable, mlmg);
    } else
#endif
    {
      // Coarse/fine limiter (diffusion.cf_limit): weights from the initial
      // solution, then tighten them from the solution and re-solve until
      // they bound its ghost values.  getFluxes below uses the final weights.
      const bool cf_on = cfLimiterOn(*m_scal_solve_op);
      cfLimiterCompute(*m_scal_solve_op, component);
      solve_once();
      bool cf_converged = !cf_on;
      for (int pass = 1; cf_on && pass <= m_cf_limit_max_outer; ++pass) {
        const amrex::Long ndec = cfLimiterTighten(*m_scal_solve_op, component);
        if (m_mg_verbose > 0) {
          amrex::Print() << "MLMG: " << mg_variable
                         << " coarse/fine limiter pass " << pass
                         << ", weights decreased at " << ndec
                         << " ghost values\n";
        }
        if (ndec == 0) {
          cf_converged = true;
          break;
        }
        solve_once();
      }
      // The last solve has not been checked: stop if its ghost values are
      // still out of bounds rather than return them
      if (!cf_converged) {
        const amrex::Long ndec = cfLimiterTighten(*m_scal_solve_op, component);
        if (ndec > 0) {
          amrex::Abort(
            "DiffusionOp: the coarse/fine limiter did not bound the " +
            mg_variable +
            " ghost values after diffusion.cf_limit_max_outer = " +
            std::to_string(m_cf_limit_max_outer) + " re-solves (" +
            std::to_string(ndec) +
            " weights still decrease); increase diffusion.cf_limit_max_outer");
        }
      }
    }

    // Need to get the fluxes
    if (have_fluxes != 0) {
#ifdef AMREX_USE_EB
      if (m_use_gmres || use_composite) {
        mlmg.getFluxes(
          fluxes, GetVecOfPtrs(component), amrex::MLMG::Location::FaceCentroid);
      } else {
        mlmg.getFluxes(fluxes, amrex::MLMG::Location::FaceCentroid);
      }
#else
      if (m_use_gmres || use_composite) {
        mlmg.getFluxes(
          fluxes, GetVecOfPtrs(component), amrex::MLMG::Location::FaceCenter);
      } else {
        mlmg.getFluxes(fluxes, amrex::MLMG::Location::FaceCenter);
      }
#endif

      for (int lev = 0; lev <= finest_level; ++lev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          delete fluxes[lev][idim];
        }
      }
    }
  }

  //----------------------------------------------------------------
  // Copy the results of the solve back into a_phi
  // Times rho{np1,kp1} if needed
  // Don't touch the ghost cells
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(*a_phi[lev], phi[lev], 0, phi_comp, ncomp, 0);
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->arrays();
      auto const& phi_ma = phi[lev].const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      amrex::ParallelFor(
        phi[lev], amrex::IntVect(0), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          a_phi_ma[box_no](i, j, k, phi_comp + n) =
            phi_ma[box_no](i, j, k, n) * a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }
}

#ifdef AMREX_USE_EB
void
DiffusionOp::diffuse_scalar(
  amrex::Vector<amrex::MultiFab*> const& a_phi,
  const int phi_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_phiEB,
  const int /*phiEB_comp*/,
  amrex::Vector<amrex::MultiFab const*> const& a_rhs,
  const int rhs_comp,
  amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const& a_flux,
  const int flux_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_acoeff,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
  const int bcoeff_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeffEB,
  const int /*bcoeffEB_comp*/,
  amrex::Vector<amrex::BCRec> a_bcrec,
  const int ncomp,
  const int isPoissonSolve,
  const amrex::Real a_dt,
  amrex::Vector<amrex::MultiFab const*> const& a_boundary,
  const std::string& a_label)
{
  BL_PROFILE("DiffusionOp::diffuse_scalar()");

  //----------------------------------------------------------------
  // What are we dealing with ?
  const int have_density = (a_density.empty()) ? 0 : 1;
  const int have_fluxes = (a_flux.empty()) ? 0 : 1;
  const int have_acoeff = (a_acoeff.empty()) ? 0 : 1;
  const int have_bcoeff = (a_bcoeff.empty()) ? 0 : 1;
  const int have_boundary = (a_boundary.empty()) ? 0 : 1;

  //----------------------------------------------------------------
  // Checks
  AMREX_ASSERT(m_ncomp == 1 || m_ncomp == ncomp);
  AMREX_ASSERT(a_phi[0]->nComp() >= phi_comp + ncomp);
  AMREX_ASSERT(a_rhs[0]->nComp() >= rhs_comp + ncomp);
  if (have_fluxes != 0) {
    AMREX_ASSERT(a_flux[0][0]->nComp() >= flux_comp + ncomp);
  }
  if (have_bcoeff != 0) {
    AMREX_ASSERT(a_bcoeff[0]->nComp() >= bcoeff_comp + ncomp);
    AMREX_ASSERT(a_bcrec.size() >= ncomp);
  }

  const int finest_level = m_pelelm->finestLevel();

  //----------------------------------------------------------------
  // Duplicate phi_old to include rho scaling
  // include 1 ghost cell to provide levelBC
  // NOTE: this is a bit weird for species: since we already updated the density
  // after adv., when we divide by \rho, it is inconsistent. But it only matters
  // if it screws up the ghost cell values 'cause interiors are just an initial
  // solution for the solve.
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), ncomp, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
  }
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(
        phi[lev], *a_phi[lev], phi_comp, 0, ncomp, phi[lev].nGrowVect());
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      auto const& phi_ma = phi[lev].arrays();
      amrex::ParallelFor(
        phi[lev], phi[lev].nGrowVect(), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          amrex::Array4<amrex::Real const> a_phi_arr(
            a_phi_ma[box_no], phi_comp);
          phi_ma[box_no](i, j, k, n) =
            a_phi_arr(i, j, k, n) / a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }
  //----------------------------------------------------------------
  // Setup solve LinearOp coefficients
  // LinOp is \alpha A \phi - \beta \nabla \cdot B \nabla \phi = rhs
  // => \alpha = 1.0, A is a_acoeff if provided, 1.0 otherwise
  // => \beta = a_dt, B face centered diffusivity bcoeff^{np1,k}

  const amrex::Real alpha = (isPoissonSolve != 0) ? 0.0 : 1.0;
  const amrex::Real beta = a_dt;
  m_scal_solve_op->setScalars(alpha, beta);
  if (have_acoeff != 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      m_scal_solve_op->setACoeffs(lev, *a_acoeff[lev]);
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      m_scal_solve_op->setACoeffs(lev, 1.0);
    }
  }

  //----------------------------------------------------------------
  // Solve and get fluxes on a m_ncomp_solve component basis
  for (int comp = 0; comp < ncomp; comp += m_ncomp_solve) {

    // Aliases
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> fluxes(
      finest_level + 1);
    amrex::Vector<amrex::MultiFab> component;
    amrex::Vector<amrex::MultiFab> rhs;
    amrex::Vector<amrex::MultiFab> boundary;
    // Face diffusivities of all levels (the composite hypre solve needs them)
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> bcoeff_lev(
      finest_level + 1);

    // Allow for component specific LinOp BC
    m_scal_solve_op->setDomainBC(
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec[comp]),
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec[comp]));

    // Set aliases and bcoeff comp
    for (int lev = 0; lev <= finest_level; ++lev) {
      if (have_fluxes != 0) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          fluxes[lev][idim] = new amrex::MultiFab(
            *a_flux[lev][idim], amrex::make_alias, flux_comp + comp,
            m_ncomp_solve);
        }
      }

      if (have_bcoeff != 0) {
        constexpr int doZeroVisc = 1;
        constexpr int addTurbContrib = 1;
        amrex::Vector<amrex::BCRec> subBCRec = {
          a_bcrec.begin() + comp, a_bcrec.begin() + comp + m_ncomp_solve};
        bcoeff_lev[lev] = m_pelelm->getDiffusivity(
          lev, bcoeff_comp + comp, m_ncomp_solve, doZeroVisc, subBCRec,
          *a_bcoeff[lev], addTurbContrib);
        m_scal_solve_op->setBCoeffs(
          lev, GetArrOfConstPtrs(bcoeff_lev[lev]),
          amrex::MLMG::Location::FaceCentroid);
      } else {
        m_scal_solve_op->setBCoeffs(lev, 1.0);
      }

      component.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp_solve);
      rhs.emplace_back(
        *a_rhs[lev], amrex::make_alias, rhs_comp + comp, m_ncomp_solve);
      if (have_boundary != 0) {
        boundary.emplace_back(
          *a_boundary[lev], amrex::make_alias, comp, m_ncomp_solve);
      } else {
        boundary.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp_solve);
      }
      m_scal_solve_op->setLevelBC(lev, &boundary[lev]);
      m_scal_solve_op->setEBDirichlet(lev, *a_phiEB[lev], *a_bcoeffEB[lev]);
    }

    // Setup linear solver
    amrex::MLMG mlmg(*m_scal_solve_op);

    const std::string& mg_variable = a_label;
    const bool is_species = (mg_variable == "Species");
    const bool is_temperature = (mg_variable == "Temperature");
    if (m_mg_verbose > 0) {
      if (!is_temperature) {
        amrex::Print() << "MLMG: " << mg_variable << " Diffusion\n";
      } else {
        amrex::Print() << "MLMG: DeltaT solve [" << m_pelelm->m_deltaTIter
                       << "]\n";
      }
    }

    // Maximum iterations for MultiGrid / ConjugateGradients may change for
    // debugging purposes
    int max_iter = m_mg_max_iter;
    if (m_pelelm->m_mlmg_fail_plt_residuals) {

      bool sdc_iters_met = (m_pelelm->m_sdcIter >= m_mg_fail_sdc_miniter);
      bool limit_max_iter = false;

      if (is_species) {
        // Species diffusion: only SDC iter matters
        if (
          sdc_iters_met && (m_mg_fail_species_maxiter_after_sdc_miniter > 0)) {
          limit_max_iter = true;
          max_iter = m_mg_fail_species_maxiter_after_sdc_miniter;
        }
      } else if (is_temperature) {
#ifndef USE_MANIFOLD_EOS
        // Temperature diffusion: check both SDC and deltaT iters
        bool dT_iters_met =
          (m_pelelm->m_deltaTIter >= m_mg_fail_deltaT_miniter);
        limit_max_iter = sdc_iters_met && dT_iters_met &&
                         (m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter > 0);
        if (limit_max_iter) {
          max_iter = m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter;
        }
#endif
      }

      // Print diagnostic message if limit was applied
      if (limit_max_iter) {
        if (is_species) {
          amrex::Print() << "      Limiting species diffusion MLMG max_iter to "
                         << max_iter << " (SDC iter [" << m_pelelm->m_sdcIter
                         << "] >= " << m_mg_fail_sdc_miniter << ")\n";
        } else {
          amrex::Print()
            << "      Limiting temperature diffusion MLMG max_iter to "
            << max_iter << " (SDC iter [" << m_pelelm->m_sdcIter
            << "] >= " << m_mg_fail_sdc_miniter << ", deltaT solve ["
            << m_pelelm->m_deltaTIter << "] >= " << m_mg_fail_deltaT_miniter
            << ")\n";
        }
      }
    }

    mlmg.setMaxIter(max_iter);
    mlmg.setMaxFmgIter(m_mg_max_fmg_iter);
    mlmg.setBottomMaxIter(m_mg_bottom_maxiter);
    setBottomSolver(
      mlmg, m_mg_bottom_solver, "diffusion", m_hypre_namespace,
      m_mg_bottom_rtol);
    mlmg.setMultigridType(m_mg_type);

    // Verbosity
    mlmg.setVerbose(m_mg_verbose);
    mlmg.setBottomVerbose(m_mg_bottom_verbose);

    mlmg.setPreSmooth(m_num_pre_smooth);
    mlmg.setPostSmooth(m_num_post_smooth);

    // The composite solve is for the diffusion (Helmholtz) solves; Poisson
    // solves stay with MLMG (see the other overload)
    const bool use_composite = m_use_mlhypre && (isPoissonSolve == 0);
    amrex::ignore_unused(use_composite); // EB builds without hypre

    // Solve
#ifdef AMREX_USE_HYPRE
    if (use_composite) {
      // Composite (all AMR levels) solve with hypre, one component at a time,
      // with the Dirichlet condition on the EB
      amrex::Vector<amrex::MultiFab> ones;
      amrex::Vector<amrex::MultiFab const*> acoefs(finest_level + 1);
      amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>>
        bcoefs(finest_level + 1);
      amrex::Vector<amrex::MultiFab> rhs0; // rhs without ghost cells
      if (have_acoeff == 0) {
        ones.resize(finest_level + 1);
      }
      for (int lev = 0; lev <= finest_level; ++lev) {
        if (have_acoeff != 0) {
          acoefs[lev] = a_acoeff[lev];
        } else {
          ones[lev].define(
            phi[lev].boxArray(), phi[lev].DistributionMap(), 1, 0);
          ones[lev].setVal(1.0);
          acoefs[lev] = &ones[lev];
        }
        if (have_bcoeff == 0) {
          for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            bcoeff_lev[lev][idim].define(
              amrex::convert(
                phi[lev].boxArray(), amrex::IntVect::TheDimensionVector(idim)),
              phi[lev].DistributionMap(), 1, 0);
            bcoeff_lev[lev][idim].setVal(1.0);
          }
        }
        bcoefs[lev] = GetArrOfConstPtrs(bcoeff_lev[lev]);
        rhs0.emplace_back(
          rhs[lev].boxArray(), rhs[lev].DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(rhs0.back(), rhs[lev], 0, 0, 1, 0);
      }
      auto& op = compositeOp(true);
      op.setEBDirichlet(a_phiEB, a_bcoeffEB);
      compositeSolve(
        op, alpha, beta, acoefs, bcoefs, a_bcrec[comp],
        GetVecOfConstPtrs(boundary), GetVecOfPtrs(component),
        GetVecOfConstPtrs(rhs0), max_iter, comp, mg_variable, mlmg);
    } else
#endif
      if (m_use_gmres) {
      // GMRES preconditioned by MLMG, e.g. for stretched meshes with AMR
      amrex::GMRESMLMG gmsolver(mlmg);
      gmsolver.setVerbose(m_mg_verbose);
      gmsolver.setMaxIters(max_iter);
      gmsolver.setPrecondNumIters(m_gmres_precond_iters);
      gmsolver.solve(
        GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol, m_mg_atol);
      if (m_mg_verbose > 0) {
        amrex::Print() << "GMRES(MLMG): " << mg_variable
                       << " diffusion: " << gmsolver.getNumIters()
                       << " iterations, residual " << gmsolver.getResidualNorm()
                       << "\n";
      }
      if (gmsolver.getGMRES().getStatus() != 0) {
        amrex::Abort(
          "GMRES(MLMG) for " + mg_variable + " diffusion failed to converge");
      }
      mlmg.prepareForFluxes(GetVecOfConstPtrs(component));
    } else if (!m_pelelm->m_mlmg_fail_plt_residuals) {
      mlmg.solve(
        GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol, m_mg_atol);
    } else {
      mlmg.setThrowException(true);
      mlmg.setConvergenceNormType(amrex::MLMGNormType::bnorm);

      try {
        mlmg.solve(
          GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_mg_rtol,
          m_mg_atol);
      } catch (const std::exception& e) {
        amrex::Print() << "\n"
                       << "  *** " << mg_variable
                       << " diffusion MLMG solve failed (EB)! ***\n"
                       << "  Error: " << e.what() << "\n"
                       << "  Dumping residuals for debugging...\n";
        const std::string m_solver_type =
          amrex::toLower(mg_variable + "_diffusion");
        m_pelelm->WriteMLMGResidual(
          mlmg, GetVecOfPtrs(component), GetVecOfConstPtrs(rhs), m_solver_type,
          m_pelelm->m_nstep);

        amrex::Abort("MLMG solve for scalar diffusion failed");
      }
    }

    // Need to get the fluxes
    if (have_fluxes != 0) {
      if (m_use_gmres || use_composite) {
        mlmg.getFluxes(
          fluxes, GetVecOfPtrs(component), amrex::MLMG::Location::FaceCentroid);
      } else {
        mlmg.getFluxes(fluxes, amrex::MLMG::Location::FaceCentroid);
      }

      for (int lev = 0; lev <= finest_level; ++lev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          delete fluxes[lev][idim];
        }
      }
    }
  }

  //----------------------------------------------------------------
  // Copy the results of the solve back into a_phi
  // Times rho{np1,kp1} if needed
  // Don't touch the ghost cells
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(*a_phi[lev], phi[lev], 0, phi_comp, ncomp, 0);
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->arrays();
      auto const& phi_ma = phi[lev].const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      amrex::ParallelFor(
        phi[lev], amrex::IntVect(0), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          a_phi_ma[box_no](i, j, k, phi_comp + n) =
            phi_ma[box_no](i, j, k, n) * a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }
}
#endif

#ifdef AMREX_USE_HYPRE
amrex::HypreMLABecLap&
DiffusionOp::compositeOp(const bool eb_dirichlet)
{
  const int finest_level = m_pelelm->finestLevel();
  // The hypre objects only depend on the grids (and the EB): keep them
  // across calls, rebuild them when the grids change
  auto grids = m_pelelm->boxArray(0, finest_level);
  auto dmaps = m_pelelm->DistributionMap(0, finest_level);
  if (grids != m_hmlabeclap_grids || dmaps != m_hmlabeclap_dmaps) {
    m_hmlabeclap.reset();
    m_hmlabeclap_ebd.reset();
    m_hmlabeclap_grids = grids;
    m_hmlabeclap_dmaps = dmaps;
  }
  auto& op = eb_dirichlet ? m_hmlabeclap_ebd : m_hmlabeclap;
  if (!op) {
#ifdef AMREX_USE_EB
    // The EB operator (the factories outlive this object: PeleLM owns them
    // and recreates the DiffusionOp on regrid), with the b coefficients at
    // the face centroids as the MLEBABecLap operators of this class
    amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*> factory;
    for (int lev = 0; lev <= finest_level; ++lev) {
      factory.push_back(&(m_pelelm->EBFactory(lev)));
    }
    op = std::make_unique<amrex::HypreMLABecLap>(
      m_pelelm->Geom(0, finest_level), grids, dmaps,
      amrex::HypreSolverID::BoomerAMG, factory, m_mlhypre_prefix);
    op->setBCoeffsOnCentroids(true);
#else
    op = std::make_unique<amrex::HypreMLABecLap>(
      m_pelelm->Geom(0, finest_level), grids, dmaps,
      amrex::HypreSolverID::BoomerAMG, m_mlhypre_prefix);
#endif
    op->setVerbose(m_mg_verbose);
  }
  return *op;
}

void
DiffusionOp::compositeSolve(
  amrex::HypreMLABecLap& op,
  const amrex::Real alpha,
  const amrex::Real beta,
  amrex::Vector<amrex::MultiFab const*> const& acoefs,
  amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>> const&
    bcoefs,
  amrex::BCRec const& bcrec,
  amrex::Vector<amrex::MultiFab const*> const& boundary,
  amrex::Vector<amrex::MultiFab*> const& sol,
  amrex::Vector<amrex::MultiFab const*> const& rhs,
  const int max_iter,
  const int comp,
  std::string const& mg_variable,
  amrex::MLMG& mlmg)
{
  op.setMaxIter(max_iter);
  // Update the matrix values in place and keep the solver setup, which is
  // redone for the first component of each call (reuse level 1)
  op.setReuseSolverSetup(m_mlhypre_reuse_setup > 0);
  if (comp == 0 && m_mlhypre_reuse_setup < 2) {
    op.resetSolverSetup();
  }
  op.setup(
    alpha, beta, acoefs, bcoefs,
    m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, bcrec),
    m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, bcrec), boundary);
  op.setThrowException(true);
  try {
    // HypreMLABecLap takes a relative tolerance only (its absolute tolerance
    // must be 0), so diffusion.atol does not apply here
    op.solve(sol, rhs, m_mg_rtol, 0.0);
  } catch (const std::exception& e) {
    amrex::Abort(
      "HypreMLABecLap solve for " + mg_variable +
      " diffusion failed: " + e.what());
  }
  if (m_mg_verbose > 0) {
    amrex::Print() << "HypreMLABecLap: " << mg_variable
                   << " diffusion: " << op.getNumIters()
                   << " iterations, relative residual "
                   << op.getFinalResidualNorm() << "\n";
  }
  // The MLMG operator provides the fluxes of the solution
  mlmg.prepareForFluxes(GetVecOfConstPtrs(sol));
}
#endif

void
DiffusionOp::computeDiffLap(
  amrex::Vector<amrex::MultiFab*> const& a_laps,
  const int lap_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_phi,
  const int phi_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
  const int bcoeff_comp,
  amrex::Vector<amrex::BCRec> a_bcrec,
  const int ncomp)
{
  BL_PROFILE("DiffusionOp::computeDiffLap()");

  //----------------------------------------------------------------
  // Checks
  AMREX_ASSERT(m_ncomp == 1 || m_ncomp == ncomp);
  AMREX_ASSERT(a_laps[0]->nComp() >= lap_comp + ncomp);
  AMREX_ASSERT(a_phi[0]->nComp() >= phi_comp + ncomp);
  AMREX_ASSERT(a_bcoeff[0]->nComp() >= bcoeff_comp + ncomp);
  AMREX_ASSERT(a_bcrec.size() >= ncomp);

  const int finest_level = m_pelelm->finestLevel();
  const bool mesh_mapping = m_pelelm->hasMeshMapping();
  auto* mm = mesh_mapping ? m_pelelm->meshMap() : nullptr;

  // Copy phi with 1 ghost cell
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), ncomp, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
    amrex::MultiFab::Copy(phi[lev], *a_phi[lev], phi_comp, 0, ncomp, 1);
  }

  // LinOp is \alpha A \phi - \beta \nabla \cdot B \nabla \phi
  // => \alpha = 0, A doesn't matter
  // => \beta = -1.0, B face centered diffusivity a_bcoeff

  // Set scalars \alpha & \beta
  amrex::Real alpha = 0.0;
  amrex::Real beta = -1.0;
  m_scal_apply_op->setScalars(alpha, beta);

  for (int comp = 0; comp < ncomp; comp += m_ncomp) {

    // Component based vector of data
    amrex::Vector<amrex::MultiFab> laps;
    amrex::Vector<amrex::MultiFab> component;

    // Allow for component specific LinOp BC
    m_scal_apply_op->setDomainBC(
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec[comp]),
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec[comp]));

    for (int lev = 0; lev <= finest_level; ++lev) {
      laps.emplace_back(
        *a_laps[lev], amrex::make_alias, lap_comp + comp, m_ncomp);
      component.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp);
      constexpr int doZeroVisc = 0;
      constexpr int addTurbContrib = 0;
      amrex::Vector<amrex::BCRec> subBCRec = {
        a_bcrec.begin() + comp, a_bcrec.begin() + comp + m_ncomp};
      amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> bcoeff_ec =
        m_pelelm->getDiffusivity(
          lev, bcoeff_comp + comp, m_ncomp, doZeroVisc, subBCRec,
          *a_bcoeff[lev], addTurbContrib);
      if (mesh_mapping) {
        // bcoeff_i -> (J/fac_i^2) . bcoeff on face i
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
          const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
          const auto& b_ma = bcoeff_ec[idim].arrays();
          const int nc = idim;
          amrex::ParallelFor(
            bcoeff_ec[idim], amrex::IntVect(0), m_ncomp,
            [=] AMREX_GPU_DEVICE(
              int box_no, int i, int j, int k, int n) noexcept {
              const amrex::Real f = fac_ma[box_no](i, j, k, nc);
              const amrex::Real dJ = detJ_ma[box_no](i, j, k);
              b_ma[box_no](i, j, k, n) *= dJ / (f * f);
            });
        }
        amrex::Gpu::streamSynchronize();
      }

#ifdef AMREX_USE_EB
      m_scal_apply_op->setBCoeffs(
        lev, GetArrOfConstPtrs(bcoeff_ec), amrex::MLMG::Location::FaceCentroid);
#else
      m_scal_apply_op->setBCoeffs(lev, GetArrOfConstPtrs(bcoeff_ec));
#endif
      m_scal_apply_op->setLevelBC(lev, &component[lev]);
    }

    // Limiter weights from the field the operator is applied to
    cfLimiterCompute(*m_scal_apply_op, component);
    amrex::MLMG mlmg(*m_scal_apply_op);
    mlmg.apply(GetVecOfPtrs(laps), GetVecOfPtrs(component));

    // Under mesh mapping the applied operator produces J . (physical laps).
    // Divide by J so the returned laps is in physical-space units.
    if (mesh_mapping) {
      for (int lev = 0; lev <= finest_level; ++lev) {
        for (int n = 0; n < m_ncomp; ++n) {
          amrex::MultiFab::Divide(laps[lev], mm->detJ_cc(lev), 0, n, 1, 0);
        }
      }
    }
  }
}

void
DiffusionOp::computeDiffFluxes(
  amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const& a_flux,
  const int flux_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_phi,
  const int phi_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
  const int bcoeff_comp,
  amrex::Vector<amrex::BCRec> a_bcrec,
  const int ncomp,
  const int do_avgDown,
  amrex::Vector<amrex::MultiFab const*> const& a_boundary)
{
  BL_PROFILE("DiffusionOp::computeDiffFluxes()");

  //----------------------------------------------------------------
  // Checks
  AMREX_ASSERT(m_ncomp == 1 || m_ncomp == ncomp);
  AMREX_ASSERT(a_flux[0][0]->nComp() >= flux_comp + ncomp);
  AMREX_ASSERT(a_phi[0]->nComp() >= phi_comp + ncomp);
  AMREX_ASSERT(a_bcoeff[0]->nComp() >= bcoeff_comp + ncomp);
  AMREX_ASSERT(a_bcrec.size() >= ncomp);

  const int finest_level = m_pelelm->finestLevel();
  const bool mesh_mapping = m_pelelm->hasMeshMapping();
  auto* mm = mesh_mapping ? m_pelelm->meshMap() : nullptr;

  const int have_density = (a_density.empty()) ? 0 : 1;
  const int have_boundary = (a_boundary.empty()) ? 0 : 1;

  // Duplicate phi since it is modified by the LinOp
  // and if have_density -> divide by density
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), ncomp, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
  }
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(
        phi[lev], *a_phi[lev], phi_comp, 0, ncomp, phi[lev].nGrowVect());
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      auto const& phi_ma = phi[lev].arrays();
      amrex::ParallelFor(
        phi[lev], phi[lev].nGrowVect(), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          amrex::Array4<amrex::Real const> a_phi_arr(
            a_phi_ma[box_no], phi_comp);
          phi_ma[box_no](i, j, k, n) =
            a_phi_arr(i, j, k, n) / a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }

  // LinOp is \alpha A \phi - \beta \nabla \cdot B \nabla \phi
  // => \alpha = 0, A doesn't matter
  // => \beta = -1.0, B face centered diffusivity a_bcoeff

  // Set scalars \alpha & \beta
  constexpr amrex::Real alpha = 0.0;
  constexpr amrex::Real beta = -1.0;
  m_scal_apply_op->setScalars(alpha, beta);

  // Get fluxes on a m_ncomp component(s) basis
  for (int comp = 0; comp < ncomp; comp += m_ncomp) {

    // Component based vector of data
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> fluxes(
      finest_level + 1);
    amrex::Vector<amrex::MultiFab> component;
    amrex::Vector<amrex::MultiFab> laps;
    amrex::Vector<amrex::MultiFab> boundary;

    // Allow for component specific LinOp BC
    m_scal_apply_op->setDomainBC(
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec[comp]),
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec[comp]));

    for (int lev = 0; lev <= finest_level; ++lev) {
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        fluxes[lev][idim] = new amrex::MultiFab(
          *a_flux[lev][idim], amrex::make_alias, flux_comp + comp, m_ncomp);
      }
      component.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp);
      if (have_boundary != 0) {
        boundary.emplace_back(
          *a_boundary[lev], amrex::make_alias, comp, m_ncomp);
      } else {
        boundary.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp);
      }

      constexpr int doZeroVisc = 1;
      constexpr int addTurbContrib = 1;
      amrex::Vector<amrex::BCRec> subBCRec = {
        a_bcrec.begin() + comp, a_bcrec.begin() + comp + m_ncomp};
      amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> bcoeff_ec =
        m_pelelm->getDiffusivity(
          lev, bcoeff_comp + comp, m_ncomp, doZeroVisc, subBCRec,
          *a_bcoeff[lev], addTurbContrib);
      if (mesh_mapping) {
        // bcoeff_i -> (J/fac_i^2) . bcoeff on face i; returned fluxes
        // live in Xi-space (consumers apply their own /J on the
        // divergence to recover physical-space terms).
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
          const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
          const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
          const auto& b_ma = bcoeff_ec[idim].arrays();
          const int nc = idim;
          amrex::ParallelFor(
            bcoeff_ec[idim], amrex::IntVect(0), m_ncomp,
            [=] AMREX_GPU_DEVICE(
              int box_no, int i, int j, int k, int n) noexcept {
              const amrex::Real f = fac_ma[box_no](i, j, k, nc);
              const amrex::Real dJ = detJ_ma[box_no](i, j, k);
              b_ma[box_no](i, j, k, n) *= dJ / (f * f);
            });
        }
        amrex::Gpu::streamSynchronize();
      }
      laps.emplace_back(
        a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), m_ncomp, 1,
        amrex::MFInfo(), a_phi[lev]->Factory());
#ifdef AMREX_USE_EB
      m_scal_apply_op->setBCoeffs(
        lev, GetArrOfConstPtrs(bcoeff_ec), amrex::MLMG::Location::FaceCentroid);
#else
      m_scal_apply_op->setBCoeffs(lev, GetArrOfConstPtrs(bcoeff_ec));
#endif
      m_scal_apply_op->setLevelBC(lev, &boundary[lev]);
    }

    // Limiter weights from the field the operator is applied to
    cfLimiterCompute(*m_scal_apply_op, component);
    amrex::MLMG mlmg(*m_scal_apply_op);
    mlmg.apply(GetVecOfPtrs(laps), GetVecOfPtrs(component));
#ifdef AMREX_USE_EB
    mlmg.getFluxes(
      fluxes, GetVecOfPtrs(component), amrex::MLMG::Location::FaceCentroid);
#else
    mlmg.getFluxes(
      fluxes, GetVecOfPtrs(component), amrex::MLMG::Location::FaceCenter);
#endif
    for (int lev = 0; lev <= finest_level; ++lev) {
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        delete fluxes[lev][idim];
      }
    }
  }

  // Average down if requested
  if (do_avgDown != 0) {
    avgDownFluxes(a_flux, flux_comp, ncomp);
  }
}

#ifdef AMREX_USE_EB
void
DiffusionOp::computeDiffFluxes(
  amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const& a_flux,
  const int flux_comp,
  amrex::Vector<amrex::MultiFab*> const& a_EBflux,
  const int ebflux_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_phi,
  const int phi_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
  const int bcoeff_comp,
  amrex::Vector<amrex::MultiFab const*> const& a_EBvalue,
  amrex::Vector<amrex::MultiFab const*> const& a_EBbcoeff,
  amrex::Vector<amrex::BCRec> a_bcrec,
  const int ncomp,
  const int do_avgDown,
  amrex::Vector<amrex::MultiFab const*> const& a_boundary)
{
  BL_PROFILE("DiffusionOp::computeDiffFluxes()");

  //----------------------------------------------------------------
  // Checks
  AMREX_ASSERT(m_ncomp == 1 || m_ncomp == ncomp);
  AMREX_ASSERT(a_flux[0][0]->nComp() >= flux_comp + ncomp);
  AMREX_ASSERT(a_phi[0]->nComp() >= phi_comp + ncomp);
  AMREX_ASSERT(a_bcoeff[0]->nComp() >= bcoeff_comp + ncomp);
  AMREX_ASSERT(a_bcrec.size() >= ncomp);

  const int finest_level = m_pelelm->finestLevel();

  const int have_density = (a_density.empty()) ? 0 : 1;
  const int have_boundary = (a_boundary.empty()) ? 0 : 1;

  // Duplicate phi since it is modified by the LinOp
  // and if have_density -> divide by density
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), ncomp, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
  }
  if (have_density == 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      amrex::MultiFab::Copy(
        phi[lev], *a_phi[lev], phi_comp, 0, ncomp, phi[lev].nGrowVect());
    }
  } else {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& a_phi_ma = a_phi[lev]->const_arrays();
      auto const& a_rho_ma = a_density[lev]->const_arrays();
      auto const& phi_ma = phi[lev].arrays();
      amrex::ParallelFor(
        phi[lev], phi[lev].nGrowVect(), ncomp,
        [a_phi_ma, a_rho_ma, phi_ma, phi_comp] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          amrex::Array4<amrex::Real const> a_phi_arr(
            a_phi_ma[box_no], phi_comp);
          phi_ma[box_no](i, j, k, n) =
            a_phi_arr(i, j, k, n) / a_rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }

  // LinOp is \alpha A \phi - \beta \nabla \cdot B \nabla \phi
  // => \alpha = 0, A doesn't matter
  // => \beta = -1.0, B face centered diffusivity a_bcoeff

  // Set scalars \alpha & \beta
  constexpr amrex::Real alpha = 0.0;
  constexpr amrex::Real beta = -1.0;
  m_scal_apply_op->setScalars(alpha, beta);

  // Get fluxes on a m_ncomp component(s) basis
  for (int comp = 0; comp < ncomp; comp += m_ncomp) {

    // Component based vector of data
    amrex::Vector<
      amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>>
      fluxes(finest_level + 1);
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> ebfluxes;
    amrex::Vector<amrex::MultiFab> component;
    amrex::Vector<amrex::MultiFab> laps;
    amrex::Vector<amrex::MultiFab> boundary;

    // Allow for component specific LinOp BC
    m_scal_apply_op->setDomainBC(
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec[comp]),
      m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec[comp]));

    for (int lev = 0; lev <= finest_level; ++lev) {
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        fluxes[lev][idim] = std::make_unique<amrex::MultiFab>(
          *a_flux[lev][idim], amrex::make_alias, flux_comp + comp, m_ncomp);
      }
      ebfluxes.push_back(
        std::make_unique<amrex::MultiFab>(
          *a_EBflux[lev], amrex::make_alias, ebflux_comp + comp, m_ncomp));
      component.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp);
      if (have_boundary != 0) {
        boundary.emplace_back(
          *a_boundary[lev], amrex::make_alias, comp, m_ncomp);
      } else {
        boundary.emplace_back(phi[lev], amrex::make_alias, comp, m_ncomp);
      }
      constexpr int doZeroVisc = 1;
      constexpr int addTurbContrib = 1;
      amrex::Vector<amrex::BCRec> subBCRec = {
        a_bcrec.begin() + comp, a_bcrec.begin() + comp + m_ncomp};
      amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> bcoeff_ec =
        m_pelelm->getDiffusivity(
          lev, bcoeff_comp + comp, m_ncomp, doZeroVisc, subBCRec,
          *a_bcoeff[lev], addTurbContrib);
      laps.emplace_back(
        a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), m_ncomp, 1,
        amrex::MFInfo(), a_phi[lev]->Factory());
      m_scal_apply_op->setBCoeffs(
        lev, GetArrOfConstPtrs(bcoeff_ec), amrex::MLMG::Location::FaceCentroid);
      m_scal_apply_op->setLevelBC(lev, &boundary[lev]);
      m_scal_apply_op->setEBDirichlet(lev, *a_EBvalue[lev], *a_EBbcoeff[lev]);
    }

    // Limiter weights from the field the operator is applied to
    cfLimiterCompute(*m_scal_apply_op, component);
    amrex::MLMG mlmg(*m_scal_apply_op);
    mlmg.apply(GetVecOfPtrs(laps), GetVecOfPtrs(component));
    mlmg.getFluxes(
      GetVecOfArrOfPtrs(fluxes), GetVecOfPtrs(component),
      amrex::MLMG::Location::FaceCentroid);
    mlmg.getEBFluxes(GetVecOfPtrs(ebfluxes), GetVecOfPtrs(component));
  }

  // Average down if requested
  if (do_avgDown != 0) {
    avgDownFluxes(a_flux, flux_comp, ncomp);
  }
}
#endif

void
DiffusionOp::computeGradient(
  const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>& a_grad,
  const amrex::Vector<amrex::MultiFab*>& a_laps,
  const amrex::Vector<amrex::MultiFab const*>& a_phi,
  const amrex::Vector<amrex::MultiFab const*>& a_boundary,
  const amrex::BCRec& a_bcrec,
  const int do_avgDown,
  const int comp) const
{
  BL_PROFILE("DiffusionOp::computeGradient()");

  // Do I need the Laplacian out ?
  const int need_laplacian = (a_laps.empty()) ? 0 : 1;
  // Force updating the operator
  for (int lev = 0; lev <= m_pelelm->finestLevel(); ++lev) {
    m_gradient_op->setBCoeffs(lev, -1.0);
  }

  // Checks: one components only and 1 ghost cell at least
  AMREX_ASSERT(a_phi[0]->nComp() > comp);
  AMREX_ASSERT(a_phi[0]->nGrow() >= 1);

  const int finest_level = m_pelelm->finestLevel();
  const int have_boundary = (a_boundary.empty()) ? 0 : 1;

  // Set domainBCs
  m_gradient_op->setDomainBC(
    m_pelelm->getDiffusionLinOpBC(amrex::Orientation::low, a_bcrec),
    m_pelelm->getDiffusionLinOpBC(amrex::Orientation::high, a_bcrec));

  // Duplicate phi since it is modified by the LinOp
  // and setup level BCs
  amrex::Vector<amrex::MultiFab> phi;
  phi.reserve(finest_level + 1);
  amrex::Vector<amrex::MultiFab> boundary;
  boundary.reserve(finest_level + 1);
  amrex::Vector<amrex::MultiFab> laps;
  for (int lev = 0; lev <= finest_level; ++lev) {
    phi.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), 1, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());
    boundary.emplace_back(
      a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), 1, 1,
      amrex::MFInfo(), a_phi[lev]->Factory());

    amrex::MultiFab::Copy(phi[lev], *a_phi[lev], comp, 0, 1, 1);

    if (have_boundary != 0) {
      amrex::MultiFab::Copy(boundary[lev], *a_boundary[lev], 0, 0, 1, 1);
    } else {
      amrex::MultiFab::Copy(boundary[lev], *a_phi[lev], comp, 0, 1, 1);
    }

    m_gradient_op->setLevelBC(lev, &boundary[lev]);
    if (need_laplacian != 0) {
      laps.emplace_back(*a_laps[lev], amrex::make_alias, 0, 1);
    } else {
      laps.emplace_back(
        a_phi[lev]->boxArray(), a_phi[lev]->DistributionMap(), 1, 1,
        amrex::MFInfo(), a_phi[lev]->Factory());
    }
  }

  amrex::MLMG mlmg(*m_gradient_op);
  mlmg.apply(GetVecOfPtrs(laps), GetVecOfPtrs(phi));
#ifdef AMREX_USE_EB
  mlmg.getFluxes(
    a_grad, GetVecOfPtrs(phi), amrex::MLMG::Location::FaceCentroid);
#else
  mlmg.getFluxes(a_grad, GetVecOfPtrs(phi), amrex::MLMG::Location::FaceCenter);
#endif
  if (do_avgDown != 0) {
    avgDownFluxes(a_grad, 0, 1);
  }
}

void
DiffusionOp::avgDownFluxes(
  const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>& a_fluxes,
  const int flux_comp,
  const int ncomp) const
{

  const int finest_level = m_pelelm->finestLevel();

  for (int lev = finest_level; lev > 0; --lev) {
    // Get the requested components only
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> flux_fine;
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> flux_crse;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
      flux_fine[idim] = new amrex::MultiFab(
        *a_fluxes[lev][idim], amrex::make_alias, flux_comp, ncomp);
      flux_crse[idim] = new amrex::MultiFab(
        *a_fluxes[lev - 1][idim], amrex::make_alias, flux_comp, ncomp);
    }
#ifdef AMREX_USE_EB
    EB_average_down_faces(
      GetArrOfConstPtrs(flux_fine), flux_crse, m_pelelm->refRatio(lev - 1),
      flux_crse[0]->nGrow());
#else
    average_down_faces(
      GetArrOfConstPtrs(flux_fine), flux_crse, m_pelelm->refRatio(lev - 1),
      flux_crse[0]->nGrow());
#endif
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
      delete flux_fine[idim];
      delete flux_crse[idim];
    }
  }
}

void
DiffusionOp::readParameters()
{
  amrex::ParmParse pp("diffusion");

  m_mg_verbose = amrex::max<int>(m_pelelm->getVerbose() - 2, m_mg_verbose);
  pp.query("verbose", m_mg_verbose);
  pp.query("atol", m_mg_atol);
  pp.query("rtol", m_mg_rtol);
  pp.query("max_iter", m_mg_max_iter);
  pp.query("bottom_solver", m_mg_bottom_solver);
  pp.query("bottom_rtol", m_mg_bottom_rtol);
  pp.query("bottom_verbose", m_mg_bottom_verbose);
  pp.query("hypre_namespace", m_hypre_namespace);
  pp.query("mg_max_coarsening_level", m_mg_max_coarsening_level);
  pp.query("max_order", m_mg_maxorder);
  pp.query("cf_limit", m_cf_limit);
  pp.query("cf_limit_max_outer", m_cf_limit_max_outer);
#ifdef AMREX_USE_EB
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    m_cf_limit == 0, "diffusion.cf_limit is not supported with EB");
#endif
  pp.query("use_gmres", m_use_gmres);
  pp.query("use_mlhypre", m_use_mlhypre);
  pp.query("mlhypre_prefix", m_mlhypre_prefix);
  pp.query("mlhypre_reuse_setup", m_mlhypre_reuse_setup);
#ifndef AMREX_USE_HYPRE
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !m_use_mlhypre, "diffusion.use_mlhypre requires hypre");
#endif
  if (m_use_mlhypre) {
    // One object, set up repeatedly: needs HypreMLABecLap's IJ mode
    amrex::ParmParse pph(m_mlhypre_prefix);
    std::string backend;
    pph.query("backend", backend);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      pph.contains("hypre_solver") || backend == "algmg",
      "diffusion.use_mlhypre needs " + m_mlhypre_prefix +
        ".hypre_solver (e.g. FlexGMRES) or " + m_mlhypre_prefix +
        ".backend = algmg");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !(m_use_mlhypre && m_use_gmres),
    "diffusion.use_mlhypre and diffusion.use_gmres are exclusive");
  // HypreMLABecLap solves without MLMG, so its fluxes would not match the
  // limited MLMG operators
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !m_use_mlhypre || m_cf_limit == 0,
    "diffusion.cf_limit is not supported with diffusion.use_mlhypre");
  if (m_use_mlhypre && m_mg_maxorder > 3) {
    // HypreMLABecLap uses order-3 boundary stencils; the MLMG operators
    // used for the fluxes and the deltaT residuals must match
    amrex::Print() << "diffusion: max_order lowered from " << m_mg_maxorder
                   << " to 3 for diffusion.use_mlhypre\n";
    m_mg_maxorder = 3;
  }
  pp.query("gmres_precond_iters", m_gmres_precond_iters);
  pp.query_enum_case_insensitive("multigrid_type", m_mg_type);
#ifdef AMREX_USE_EB
  if (useMatrixSolver() && m_mg_maxorder > 3) {
    // With EB, MLMG lowers the solve operator's order to 3 for the
    // matrix-based solvers; the apply operators must match or the deltaT
    // iterations stall.
    amrex::Print() << "diffusion: max_order lowered from " << m_mg_maxorder
                   << " to 3 for the matrix-based solver\n";
    m_mg_maxorder = 3;
  }
#endif
  pp.query("mlmg_fail_sdc_miniter", m_mg_fail_sdc_miniter);
  pp.query("mlmg_fail_deltaT_miniter", m_mg_fail_deltaT_miniter);
  pp.query(
    "mlmg_fail_species_maxiter_after_sdc_miniter",
    m_mg_fail_species_maxiter_after_sdc_miniter);
  pp.query(
    "mlmg_fail_temp_maxiter_after_sdc_deltaT_miniter",
    m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter);
}

bool
DiffusionOp::useMatrixSolver() const
{
  return m_use_mlhypre || m_mg_type != amrex::MultigridType::geometric ||
         (!m_mg_bottom_solver.empty() && isMatrixBottomSolver(parseBottomSolver(
                                           m_mg_bottom_solver, "diffusion")));
}

//---------------------------------------------------------------------------------------
// Tensor Operator

DiffusionTensorOp::DiffusionTensorOp(PeleLM* a_pelelm) : m_pelelm(a_pelelm)
{

  readParameters();

  const int finest_level = m_pelelm->finestLevel();

  auto bcRecVel = m_pelelm->fetchBCRecArray(VELX, AMREX_SPACEDIM);

  // Solve LPInfo
  amrex::LPInfo info_solve;
  info_solve.setMaxCoarseningLevel(m_mg_max_coarsening_level);

#ifdef AMREX_USE_EB
  // Get vector of EB Factory
  amrex::Vector<amrex::EBFArrayBoxFactory const*> ebfactVec;
  for (int lev = 0; lev <= finest_level; ++lev) {
    ebfactVec.push_back(&(m_pelelm->EBFactory(lev)));
  }
#endif

#ifdef AMREX_USE_EB
  m_solve_op = std::make_unique<amrex::MLEBTensorOp>(
    m_pelelm->Geom(0, finest_level), m_pelelm->boxArray(0, finest_level),
    m_pelelm->DistributionMap(0, finest_level), info_solve, ebfactVec);
#else
  m_solve_op = std::make_unique<amrex::MLTensorOp>(
    m_pelelm->Geom(0, finest_level), m_pelelm->boxArray(0, finest_level),
    m_pelelm->DistributionMap(0, finest_level), info_solve);
#endif
  m_solve_op->setMaxOrder(m_mg_maxorder);
  m_solve_op->setDomainBC(
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::low, bcRecVel),
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::high, bcRecVel));

  // Apply LPInfo (no coarsening)
  amrex::LPInfo info_apply;
  info_apply.setMaxCoarseningLevel(0);

#ifdef AMREX_USE_EB
  m_apply_op = std::make_unique<amrex::MLEBTensorOp>(
    m_pelelm->Geom(0, finest_level), m_pelelm->boxArray(0, finest_level),
    m_pelelm->DistributionMap(0, finest_level), info_apply, ebfactVec);
#else
  m_apply_op = std::make_unique<amrex::MLTensorOp>(
    m_pelelm->Geom(0, finest_level), m_pelelm->boxArray(0, finest_level),
    m_pelelm->DistributionMap(0, finest_level), info_apply);
#endif
  m_apply_op->setMaxOrder(m_mg_maxorder);
  m_apply_op->setDomainBC(
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::low, bcRecVel),
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::high, bcRecVel));
}

void
DiffusionTensorOp::computeGradientTensor(
  amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
    a_velgrad,
  amrex::Vector<amrex::MultiFab const*> const& a_vel)
{
  // This function returns the velocity gradient tensor at faces
  //
  // The derivatives are put in the array with the following order:
  // component: 0    ,  1    ,  2    ,  3    ,  4    , 5    ,  6    ,  7    ,  8
  // in 2D:     dU/dx,  dV/dx,  dU/dy,  dV/dy
  // in 3D:     dU/dx,  dV/dx,  dW/dx,  dU/dy,  dV/dy, dW/dy,  dU/dz,  dV/dz,
  // dW/dz

  const int finest_level = m_pelelm->finestLevel();

  // Duplicate vel since it may be modified by the TensorOp
  amrex::Vector<amrex::MultiFab> vel;
  vel.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    vel.emplace_back(
      a_vel[lev]->boxArray(), a_vel[lev]->DistributionMap(), AMREX_SPACEDIM, 1,
      amrex::MFInfo(), a_vel[lev]->Factory());
    amrex::MultiFab::Copy(vel[lev], *a_vel[lev], 0, 0, AMREX_SPACEDIM, 1);
  }

  // Set up some parameters
  m_apply_op->setMaxOrder(m_mg_maxorder);
  m_apply_op->setScalars(0.0, 1.0);
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_apply_op->setShearViscosity(lev, 0.0);
#ifdef AMREX_USE_EB
    m_apply_op->setEBShearViscosity(lev, 0.0);
#endif
    m_apply_op->setLevelBC(lev, &vel[lev]);
  }

  // Dummy variable for applying MLMG operator
  amrex::Vector<amrex::MultiFab> divtau;
  for (int lev = 0; lev <= finest_level; ++lev) {
    divtau.emplace_back(
      a_vel[lev]->boxArray(), a_vel[lev]->DistributionMap(), AMREX_SPACEDIM, 1,
      amrex::MFInfo(), a_vel[lev]->Factory());
  }

  // Create MLMG object and apply to setup BCs, etc
  amrex::MLMG mlmg(*m_apply_op);
  mlmg.apply(GetVecOfPtrs(divtau), GetVecOfPtrs(vel));

  // Compute the velocity gradient on faces
  for (int lev = 0; lev <= finest_level; ++lev) {
    m_apply_op->compVelGrad(
      lev, a_velgrad[lev], vel[lev], amrex::MLLinOp::Location::FaceCentroid);
  }
}

void
DiffusionTensorOp::compute_divtau(
  amrex::Vector<amrex::MultiFab*> const& a_divtau,
  amrex::Vector<amrex::MultiFab const*> const& a_vel,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_beta,
  const amrex::BCRec& a_bcrec,
  const amrex::Real scale)
{
  const int finest_level = m_pelelm->finestLevel();

  const int have_density = (a_density.empty()) ? 0 : 1;
  const bool mesh_mapping = m_pelelm->hasMeshMapping();

  // Duplicate vel since it is modified by the TensorOp
  amrex::Vector<amrex::MultiFab> vel;
  vel.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    vel.emplace_back(
      a_vel[lev]->boxArray(), a_vel[lev]->DistributionMap(), AMREX_SPACEDIM, 2,
      amrex::MFInfo(), a_vel[lev]->Factory());
    amrex::MultiFab::Copy(vel[lev], *a_vel[lev], 0, 0, AMREX_SPACEDIM, 2);
  }

#ifdef AMREX_USE_EB
  // Need a temporary divTau to apply redistribution
  amrex::Vector<amrex::MultiFab> divtau_tmp;
  divtau_tmp.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    divtau_tmp.emplace_back(
      a_divtau[lev]->boxArray(), a_divtau[lev]->DistributionMap(),
      AMREX_SPACEDIM, 2, amrex::MFInfo(), a_divtau[lev]->Factory());
    divtau_tmp[lev].setVal(0.0);
  }

  m_apply_op->setScalars(0.0, -scale);
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (have_density != 0) { // alpha being zero, not sure that this does
                             // anything.
      m_apply_op->setACoeffs(lev, *a_density[lev]);
    }
    constexpr int doZeroVisc = 0;
    constexpr int addTurbContrib = 1;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> beta_ec =
      m_pelelm->getDiffusivity(
        lev, 0, 1, doZeroVisc, {a_bcrec}, *a_beta[lev], addTurbContrib);
    m_apply_op->setShearViscosity(
      lev, GetArrOfConstPtrs(beta_ec), amrex::MLMG::Location::FaceCentroid);
    if (m_pelelm->m_useEBinflow != 0) {
      m_apply_op->setEBShearViscosityWithInflow(
        lev, *a_beta[lev],
        *(m_pelelm->getEBState(
          lev, VELX, AMREX_SPACEDIM, m_pelelm->AmrOldTime)));
    } else {
      m_apply_op->setEBShearViscosity(lev, *a_beta[lev]);
    }
    m_apply_op->setLevelBC(lev, &vel[lev]);
  }

  amrex::MLMG mlmg(*m_apply_op);
  mlmg.apply(GetVecOfPtrs(divtau_tmp), GetVecOfPtrs(vel));

  // Flux redistribute explicit diffusion fluxes into outgoing a_divtau
  for (int lev = 0; lev <= finest_level; ++lev) {
    amrex::single_level_redistribute(
      divtau_tmp[lev], *a_divtau[lev], 0, AMREX_SPACEDIM, m_pelelm->Geom(lev));
  }

#else
  m_apply_op->setScalars(0.0, -scale);
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (have_density != 0) { // alpha being zero, not sure that this does
                             // anything.
      m_apply_op->setACoeffs(lev, *a_density[lev]);
    }
    constexpr int doZeroVisc = 0;
    constexpr int addTurbContrib = 1;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> beta_ec =
      m_pelelm->getDiffusivity(
        lev, 0, 1, doZeroVisc, {a_bcrec}, *a_beta[lev], addTurbContrib);
    if (mesh_mapping) {
      // beta_i -> (J/fac_i^2) . beta on face i
      auto* mm = m_pelelm->meshMap();
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
        const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
        const auto& b_ma = beta_ec[idim].arrays();
        const int nc = idim;
        amrex::ParallelFor(
          beta_ec[idim],
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
            const amrex::Real f = fac_ma[box_no](i, j, k, nc);
            const amrex::Real dJ = detJ_ma[box_no](i, j, k);
            b_ma[box_no](i, j, k) *= dJ / (f * f);
          });
      }
      amrex::Gpu::streamSynchronize();
#if defined(AMREX_MLTENSOROP_HAS_MAPPING_FACTORS) && !defined(AMREX_USE_EB)
      // The scaled face viscosity handles the normal-derivative part; the
      // transpose and bulk (cross) terms need the per-direction factors.
      // (m_apply_op is an MLEBTensorOp with EB, which has no mapping API;
      // mesh mapping is rejected at runtime with EB anyway.)
      m_apply_op->setMappingFactors(
        lev, {AMREX_D_DECL(
               &mm->fac_fc(lev, 0), &mm->fac_fc(lev, 1), &mm->fac_fc(lev, 2))});
#endif
    }
    m_apply_op->setShearViscosity(lev, GetArrOfConstPtrs(beta_ec));
    m_apply_op->setLevelBC(lev, &vel[lev]);
  }

  amrex::MLMG mlmg(*m_apply_op);
  mlmg.apply(a_divtau, GetVecOfPtrs(vel));
#endif

  // Under mesh mapping the apply operator produces J . (physical divTau).
  // Divide by J to recover the physical-space viscous force.
  if (mesh_mapping) {
    auto* mm = m_pelelm->meshMap();
    for (int lev = 0; lev <= finest_level; ++lev) {
      for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        amrex::MultiFab::Divide(*a_divtau[lev], mm->detJ_cc(lev), 0, n, 1, 0);
      }
    }
  }

  if (have_density != 0) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      auto const& divtau_ma = a_divtau[lev]->arrays();
      auto const& rho_ma = a_density[lev]->const_arrays();
      amrex::ParallelFor(
        *a_divtau[lev], amrex::IntVect(0), AMREX_SPACEDIM,
        [divtau_ma, rho_ma] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          divtau_ma[box_no](i, j, k, n) /= rho_ma[box_no](i, j, k);
        });
    }
    amrex::Gpu::streamSynchronize();
  }
}

void
DiffusionTensorOp::diffuse_velocity(
  amrex::Vector<amrex::MultiFab*> const& a_vel,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_beta,
  const amrex::BCRec& a_bcrec,
  const amrex::Real a_dt)
{

  const int finest_level = m_pelelm->finestLevel();

  const int have_density = (a_density.empty()) ? 0 : 1;

  AMREX_ASSERT(
    (!m_pelelm->m_incompressible && have_density) ||
    (m_pelelm->m_incompressible && !have_density));

  const bool mesh_mapping = m_pelelm->hasMeshMapping();
  auto* mm = mesh_mapping ? m_pelelm->meshMap() : nullptr;

  // Under mesh mapping we need a cell-centered A-coeff of rho . J
  // (density . detJ).  Build scratch MFs that live as long as the solve.
  amrex::Vector<amrex::MultiFab> a_coeff_scaled;
  if (mesh_mapping) {
    a_coeff_scaled.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
      a_coeff_scaled[lev].define(
        a_vel[lev]->boxArray(), a_vel[lev]->DistributionMap(), 1, 0,
        amrex::MFInfo(), a_vel[lev]->Factory());
      if (have_density != 0) {
        amrex::MultiFab::Copy(a_coeff_scaled[lev], *a_density[lev], 0, 0, 1, 0);
      } else {
        a_coeff_scaled[lev].setVal(m_pelelm->m_rho);
      }
      amrex::MultiFab::Multiply(
        a_coeff_scaled[lev], mm->detJ_cc(lev), 0, 0, 1, 0);
    }
  }

  m_solve_op->setScalars(1.0, a_dt);
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (mesh_mapping) {
      m_solve_op->setACoeffs(lev, a_coeff_scaled[lev]);
    } else if (have_density != 0) {
      m_solve_op->setACoeffs(lev, *a_density[lev]);
    } else {
      m_solve_op->setACoeffs(lev, m_pelelm->m_rho);
    }
    constexpr int doZeroVisc = 0;
    constexpr int addTurbContrib = 1;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> beta_ec =
      m_pelelm->getDiffusivity(
        lev, 0, 1, doZeroVisc, {a_bcrec}, *a_beta[lev], addTurbContrib);
    if (mesh_mapping) {
      // beta_i -> (J/fac_i^2) . beta on face i
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
        const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
        const auto& b_ma = beta_ec[idim].arrays();
        const int nc = idim;
        amrex::ParallelFor(
          beta_ec[idim],
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
            const amrex::Real f = fac_ma[box_no](i, j, k, nc);
            const amrex::Real dJ = detJ_ma[box_no](i, j, k);
            b_ma[box_no](i, j, k) *= dJ / (f * f);
          });
      }
      amrex::Gpu::streamSynchronize();
#if defined(AMREX_MLTENSOROP_HAS_MAPPING_FACTORS) && !defined(AMREX_USE_EB)
      // The scaled face viscosity handles the normal-derivative part; the
      // transpose and bulk (cross) terms need the per-direction factors.
      m_solve_op->setMappingFactors(
        lev, {AMREX_D_DECL(
               &mm->fac_fc(lev, 0), &mm->fac_fc(lev, 1), &mm->fac_fc(lev, 2))});
#endif
    }
#ifdef AMREX_USE_EB
    m_solve_op->setShearViscosity(
      lev, GetArrOfConstPtrs(beta_ec), amrex::MLMG::Location::FaceCentroid);
    if (m_pelelm->m_useEBinflow != 0) {
      m_solve_op->setEBShearViscosityWithInflow(
        lev, *a_beta[lev],
        *(m_pelelm->getEBState(
          lev, VELX, AMREX_SPACEDIM, m_pelelm->AmrOldTime)));
    } else {
      m_solve_op->setEBShearViscosity(lev, *a_beta[lev]);
    }
#else
    m_solve_op->setShearViscosity(lev, GetArrOfConstPtrs(beta_ec));
#endif
    m_solve_op->setLevelBC(lev, a_vel[lev]);
  }

  amrex::Vector<amrex::MultiFab> rhs;
  rhs.reserve(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    rhs.emplace_back(
      a_vel[lev]->boxArray(), a_vel[lev]->DistributionMap(), AMREX_SPACEDIM, 0);
  }
  for (int lev = 0; lev <= finest_level; ++lev) {
    auto const& rhs_ma = rhs[lev].arrays();
    auto const& vel_ma = a_vel[lev]->const_arrays();
    if (m_pelelm->m_incompressible == 0) {
      auto const& rho_ma = a_density[lev]->const_arrays();
      amrex::ParallelFor(
        rhs[lev], amrex::IntVect(0), AMREX_SPACEDIM,
        [rhs_ma, vel_ma, rho_ma] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          rhs_ma[box_no](i, j, k, n) =
            rho_ma[box_no](i, j, k) * vel_ma[box_no](i, j, k, n);
        });
    } else {
      amrex::ParallelFor(
        rhs[lev], amrex::IntVect(0), AMREX_SPACEDIM,
        [rhs_ma, vel_ma, rho = m_pelelm->m_rho] AMREX_GPU_DEVICE(
          int box_no, int i, int j, int k, int n) noexcept {
          rhs_ma[box_no](i, j, k, n) = rho * vel_ma[box_no](i, j, k, n);
        });
    }
  }
  amrex::Gpu::streamSynchronize();

  // Under mesh mapping, rhs = rho . u -> rho . J . u  (to match the
  // A-coeff scaling above so the implicit operator remains consistent).
  if (mesh_mapping) {
    for (int lev = 0; lev <= finest_level; ++lev) {
      for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        amrex::MultiFab::Multiply(rhs[lev], mm->detJ_cc(lev), 0, n, 1, 0);
      }
    }
  }

  amrex::MLMG mlmg(*m_solve_op);

  if (m_mg_verbose > 0) {
    amrex::Print() << "MLMG: Velocity Diffusion\n";
  }

  // Maximum iterations for / ConjugateGradients may change for debugging
  // purposes
  int max_iter = m_mg_max_iter;
  if (m_pelelm->m_mlmg_fail_plt_residuals) {

    bool sdc_iters_met = (m_pelelm->m_sdcIter >= m_mg_fail_sdc_miniter);

    // Only check SDC iter
    if (sdc_iters_met && (m_mg_fail_maxiter_after_sdc_miniter > 0)) {
      max_iter = m_mg_fail_maxiter_after_sdc_miniter;
      amrex::Print() << "      Limiting velocity diffusion MLMG max_iter to "
                     << max_iter << " (SDC iter [" << m_pelelm->m_sdcIter
                     << "] >= " << m_mg_fail_sdc_miniter << ")\n";
    }
  }

  mlmg.setMaxIter(max_iter);
  mlmg.setMaxFmgIter(m_mg_max_fmg_iter);
  mlmg.setBottomMaxIter(m_mg_bottom_maxiter);
  setBottomSolver(mlmg, m_mg_bottom_solver, "tensor_diffusion", "", -1.0);

  // Verbosity for MultiGrid / ConjugateGradients
  mlmg.setVerbose(m_mg_verbose);
  mlmg.setBottomVerbose(m_mg_bottom_verbose);

  mlmg.setPreSmooth(m_num_pre_smooth);
  mlmg.setPostSmooth(m_num_post_smooth);

  // Solve
#ifdef AMREX_USE_HYPRE
  if (m_use_mlhypre) {
    diffuse_velocity_composite(
      a_vel, a_density, a_beta, a_bcrec, a_dt, rhs, max_iter);
  } else
#endif
    if (m_use_gmres) {
    // GMRES preconditioned by MLMG: robust where plain MLMG converges too
    // slowly, e.g. on strongly stretched meshes
    amrex::GMRESMLMG gmsolver(mlmg);
    gmsolver.setVerbose(m_mg_verbose);
    gmsolver.setMaxIters(max_iter);
    gmsolver.setPrecondNumIters(m_gmres_precond_iters);
    if (m_gmres_restart > 0) {
      gmsolver.getGMRES().setRestartLength(m_gmres_restart);
    }
    gmsolver.solve(a_vel, GetVecOfConstPtrs(rhs), m_mg_rtol, m_mg_atol);
    if (m_mg_verbose > 0) {
      amrex::Print() << "GMRES(MLMG): Velocity Diffusion: "
                     << gmsolver.getNumIters() << " iterations, residual "
                     << gmsolver.getResidualNorm() << "\n";
    }
    if (gmsolver.getGMRES().getStatus() != 0) {
      amrex::Abort(
        "GMRES(MLMG) for velocity diffusion failed to converge after " +
        std::to_string(gmsolver.getNumIters()) + " iterations");
    }
  } else if (!m_pelelm->m_mlmg_fail_plt_residuals) {
    mlmg.solve(a_vel, GetVecOfConstPtrs(rhs), m_mg_rtol, m_mg_atol);
  } else {
    mlmg.setThrowException(true);
    mlmg.setConvergenceNormType(amrex::MLMGNormType::bnorm);

    try {
      mlmg.solve(a_vel, GetVecOfConstPtrs(rhs), m_mg_rtol, m_mg_atol);
    } catch (const std::exception& e) {
      amrex::Print() << "\n"
                     << "  *** Velocity diffusion MLMG solve failed! ***\n"
                     << "  Error: " << e.what() << "\n"
                     << "  Dumping residuals for debugging...\n";
      m_pelelm->WriteMLMGResidual(
        mlmg, a_vel, GetVecOfConstPtrs(rhs), "vel_diffusion",
        m_pelelm->m_nstep);

      amrex::Abort("MLMG solve for velocity diffusion failed");
    }
  }
}

void
DiffusionTensorOp::readParameters()
{
  amrex::ParmParse pp("tensor_diffusion");

  m_mg_verbose = amrex::max<int>(m_pelelm->getVerbose() - 2, m_mg_verbose);
  pp.query("verbose", m_mg_verbose);
  pp.query("atol", m_mg_atol);
  pp.query("rtol", m_mg_rtol);
  pp.query("max_iter", m_mg_max_iter);
  pp.query("bottom_solver", m_mg_bottom_solver);
  if (
    !m_mg_bottom_solver.empty() && isMatrixBottomSolver(parseBottomSolver(
                                     m_mg_bottom_solver, "tensor_diffusion"))) {
    amrex::Abort(
      "tensor_diffusion.bottom_solver = " + m_mg_bottom_solver +
      " is not supported: MLTensorOp has no matrix assembly");
  }
  pp.query("mg_max_coarsening_level", m_mg_max_coarsening_level);
  pp.query("max_order", m_mg_maxorder);
  pp.query("use_gmres", m_use_gmres);
  pp.query("gmres_precond_iters", m_gmres_precond_iters);
  pp.query("gmres_restart", m_gmres_restart);
  pp.query("use_mlhypre", m_use_mlhypre);
  pp.query("mlhypre_prefix", m_mlhypre_prefix);
  pp.query("mlhypre_reuse_setup", m_mlhypre_reuse_setup);
  pp.query("mlhypre_max_outer", m_mlhypre_max_outer);
  pp.query("mlhypre_outer_rtol", m_mlhypre_outer_rtol);
#ifndef AMREX_USE_HYPRE
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !m_use_mlhypre, "tensor_diffusion.use_mlhypre requires hypre");
#endif
  if (m_use_mlhypre) {
    // One object per component, set up repeatedly: needs HypreMLABecLap's
    // IJ mode
    amrex::ParmParse pph(m_mlhypre_prefix);
    std::string backend;
    pph.query("backend", backend);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      pph.contains("hypre_solver") || backend == "algmg",
      "tensor_diffusion.use_mlhypre needs " + m_mlhypre_prefix +
        ".hypre_solver (e.g. FlexGMRES) or " + m_mlhypre_prefix +
        ".backend = algmg");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    !(m_use_mlhypre && m_use_gmres),
    "tensor_diffusion.use_mlhypre and tensor_diffusion.use_gmres are "
    "exclusive");
  if (m_use_mlhypre && m_mg_maxorder != 3) {
    // HypreMLABecLap uses order-3 boundary stencils; the operators that
    // evaluate the lagged terms must match
    amrex::Print() << "tensor_diffusion: max_order changed from "
                   << m_mg_maxorder
                   << " to 3 for tensor_diffusion.use_mlhypre\n";
    m_mg_maxorder = 3;
  }
  pp.query("mg_max_fmg_iter", m_mg_max_fmg_iter);
  pp.query("num_pre_smooth", m_num_pre_smooth);
  pp.query("num_post_smooth", m_num_post_smooth);
  pp.query("mlmg_fail_sdc_miniter", m_mg_fail_sdc_miniter);
  pp.query(
    "mlmg_maxiter_after_sdc_miniter", m_mg_fail_maxiter_after_sdc_miniter);
}

#ifdef AMREX_USE_HYPRE
// The tensor equation rho u - dt div(tau(u)) = rhs, with
// tau = mu (grad u + grad u^T) - (2/3) mu div(u) I, is split per component
// n into the scalar operator S_n(u_n) = rho u_n - dt div(b_n grad u_n), with
// b_n = mu except 4/3 mu in direction n (the diagonal part of the transpose
// and divergence terms), and the cross-component remainder, which is lagged:
//     S_n(u_n^k) = rhs_n + dt [div(tau(u^{k-1})) - div(b grad u^{k-1})]_n
// so that the fixed point solves the tensor equation.  For a constant mu
// each outer iteration reduces the error by at least a factor ~7 (2D) or ~5
// (3D).  The remainder is evaluated with the tensor operator (div tau) and
// the scalar operator (same discretization as the composite matrix, up to the
// coarse/fine cut cells of the EB operator), and each S_n is solved with its
// own HypreMLABecLap, whose matrix is set up once per call and whose solver
// setup is kept across the outer iterations (and across calls with reuse
// level 2).
void
DiffusionTensorOp::diffuse_velocity_composite(
  amrex::Vector<amrex::MultiFab*> const& a_vel,
  amrex::Vector<amrex::MultiFab const*> const& a_density,
  amrex::Vector<amrex::MultiFab const*> const& a_beta,
  const amrex::BCRec& a_bcrec,
  const amrex::Real a_dt,
  amrex::Vector<amrex::MultiFab> const& a_rhs,
  const int max_iter)
{
  BL_PROFILE("DiffusionTensorOp::diffuse_velocity_composite()");
  const int finest_level = m_pelelm->finestLevel();
  const int nlev = finest_level + 1;
  const int have_density = (a_density.empty()) ? 0 : 1;
  const bool mesh_mapping = m_pelelm->hasMeshMapping();
  auto* mm = mesh_mapping ? m_pelelm->meshMap() : nullptr;
  auto bcRecVel = m_pelelm->fetchBCRecArray(VELX, AMREX_SPACEDIM);
  const auto lobc =
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::low, bcRecVel);
  const auto hibc =
    m_pelelm->getDiffusionTensorOpBC(amrex::Orientation::high, bcRecVel);

  // The composite solvers and the scalar apply operator, for these grids
  auto grids = m_pelelm->boxArray(0, finest_level);
  auto dmaps = m_pelelm->DistributionMap(0, finest_level);
  if (grids != m_hmlabeclap_grids || dmaps != m_hmlabeclap_dmaps) {
    m_hmlabeclap.clear();
    m_scal_apply_op.reset();
    m_hmlabeclap_grids = grids;
    m_hmlabeclap_dmaps = dmaps;
  }
  if (m_hmlabeclap.empty()) {
    m_hmlabeclap.resize(AMREX_SPACEDIM);
#ifdef AMREX_USE_EB
    amrex::Vector<amrex::EBFArrayBoxFactory const*> ebfactVec;
    amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*> factory;
    for (int lev = 0; lev < nlev; ++lev) {
      ebfactVec.push_back(&(m_pelelm->EBFactory(lev)));
      factory.push_back(&(m_pelelm->EBFactory(lev)));
    }
#endif
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
#ifdef AMREX_USE_EB
      m_hmlabeclap[n] = std::make_unique<amrex::HypreMLABecLap>(
        m_pelelm->Geom(0, finest_level), grids, dmaps,
        amrex::HypreSolverID::BoomerAMG, factory, m_mlhypre_prefix);
      m_hmlabeclap[n]->setBCoeffsOnCentroids(true);
#else
      m_hmlabeclap[n] = std::make_unique<amrex::HypreMLABecLap>(
        m_pelelm->Geom(0, finest_level), grids, dmaps,
        amrex::HypreSolverID::BoomerAMG, m_mlhypre_prefix);
#endif
      m_hmlabeclap[n]->setVerbose(m_mg_verbose);
    }
    amrex::LPInfo info_apply;
    info_apply.setMaxCoarseningLevel(0);
#ifdef AMREX_USE_EB
    m_scal_apply_op = std::make_unique<amrex::MLEBABecLap>(
      m_pelelm->Geom(0, finest_level), grids, dmaps, info_apply, ebfactVec,
      AMREX_SPACEDIM);
#else
    m_scal_apply_op = std::make_unique<amrex::MLABecLaplacian>(
      m_pelelm->Geom(0, finest_level), grids, dmaps, info_apply,
      amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>{},
      AMREX_SPACEDIM);
#endif
    m_scal_apply_op->setMaxOrder(m_mg_maxorder);
    m_scal_apply_op->setDomainBC(lobc, hibc);
  }

  // Coefficients: a = rho (times J under mesh mapping); the face viscosity,
  // scaled under mesh mapping as in diffuse_velocity, with the 4/3 factor in
  // the component's own direction (without mesh mapping, whose cross terms
  // carry their own factors)
  amrex::Vector<amrex::MultiFab> acoef(nlev);
  amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> beta_lev(nlev);
  amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> bface(nlev);
  for (int lev = 0; lev < nlev; ++lev) {
    acoef[lev].define(
      grids[lev], dmaps[lev], 1, 0, amrex::MFInfo(), a_vel[lev]->Factory());
    if (have_density != 0) {
      amrex::MultiFab::Copy(acoef[lev], *a_density[lev], 0, 0, 1, 0);
    } else {
      acoef[lev].setVal(m_pelelm->m_rho);
    }
    if (mesh_mapping) {
      amrex::MultiFab::Multiply(acoef[lev], mm->detJ_cc(lev), 0, 0, 1, 0);
    }
    constexpr int doZeroVisc = 0;
    constexpr int addTurbContrib = 1;
    beta_lev[lev] = m_pelelm->getDiffusivity(
      lev, 0, 1, doZeroVisc, {a_bcrec}, *a_beta[lev], addTurbContrib);
    auto& beta_ec = beta_lev[lev];
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
      if (mesh_mapping) {
        const auto& fac_ma = mm->fac_fc(lev, idim).const_arrays();
        const auto& detJ_ma = mm->detJ_fc(lev, idim).const_arrays();
        const auto& b_ma = beta_ec[idim].arrays();
        const int nc = idim;
        amrex::ParallelFor(
          beta_ec[idim],
          [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
            const amrex::Real f = fac_ma[box_no](i, j, k, nc);
            const amrex::Real dJ = detJ_ma[box_no](i, j, k);
            b_ma[box_no](i, j, k) *= dJ / (f * f);
          });
        amrex::Gpu::streamSynchronize();
      }
      bface[lev][idim].define(
        beta_ec[idim].boxArray(), beta_ec[idim].DistributionMap(),
        AMREX_SPACEDIM, 0, amrex::MFInfo(), beta_ec[idim].Factory());
      for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        amrex::MultiFab::Copy(bface[lev][idim], beta_ec[idim], 0, n, 1, 0);
        if (n == idim && !mesh_mapping) {
          bface[lev][idim].mult(4.0 / 3.0, n, 1, 0);
        }
      }
    }
  }

  // The tensor operator for div(tau) and the scalar operator for
  // div(b grad u) of the lagged velocity, and the right-hand side of the
  // component solves
  amrex::Vector<amrex::MultiFab> vel_k;
  amrex::Vector<amrex::MultiFab> divtau;
  amrex::Vector<amrex::MultiFab> divb;
  amrex::Vector<amrex::MultiFab> rhs_k;
  vel_k.reserve(nlev);
  divtau.reserve(nlev);
  divb.reserve(nlev);
  rhs_k.reserve(nlev);
  for (int lev = 0; lev < nlev; ++lev) {
    // One ghost cell: the operators fill the interior ones; the physical
    // boundary values come from a_vel's first ghost layer, as for MLMG
    vel_k.emplace_back(
      grids[lev], dmaps[lev], AMREX_SPACEDIM, 1, amrex::MFInfo(),
      a_vel[lev]->Factory());
    divtau.emplace_back(
      grids[lev], dmaps[lev], AMREX_SPACEDIM, 0, amrex::MFInfo(),
      a_vel[lev]->Factory());
    divb.emplace_back(
      grids[lev], dmaps[lev], AMREX_SPACEDIM, 0, amrex::MFInfo(),
      a_vel[lev]->Factory());
    rhs_k.emplace_back(
      grids[lev], dmaps[lev], AMREX_SPACEDIM, 0, amrex::MFInfo(),
      a_vel[lev]->Factory());
#ifdef AMREX_USE_EB
    // The covered cells hold a marker value: zero them in the initial
    // guess, as MLMG does
    amrex::EB_set_covered(*a_vel[lev], 0.0);
#endif
  }
  m_apply_op->setScalars(0.0, -1.0); // apply: +div(tau)
  m_scal_apply_op->setScalars(0.0, -1.0);
  for (int lev = 0; lev < nlev; ++lev) {
    m_apply_op->setACoeffs(lev, acoef[lev]);
    m_scal_apply_op->setACoeffs(lev, acoef[lev]);
    // The tensor operator takes the plain viscosity (the 4/3 is only in
    // the scalar part's own-direction coefficient)
    auto const& beta_ec = beta_lev[lev];
#ifdef AMREX_USE_EB
    m_apply_op->setShearViscosity(
      lev, GetArrOfConstPtrs(beta_ec), amrex::MLMG::Location::FaceCentroid);
    m_scal_apply_op->setBCoeffs(
      lev, GetArrOfConstPtrs(bface[lev]), amrex::MLMG::Location::FaceCentroid);
    if (m_pelelm->m_useEBinflow != 0) {
      auto const& ebvel = *(
        m_pelelm->getEBState(lev, VELX, AMREX_SPACEDIM, m_pelelm->AmrOldTime));
      m_apply_op->setEBShearViscosityWithInflow(lev, *a_beta[lev], ebvel);
      m_scal_apply_op->setEBDirichlet(lev, ebvel, *a_beta[lev]);
    } else {
      m_apply_op->setEBShearViscosity(lev, *a_beta[lev]);
      m_scal_apply_op->setEBHomogDirichlet(lev, *a_beta[lev]);
    }
#else
    m_apply_op->setShearViscosity(lev, GetArrOfConstPtrs(beta_ec));
    m_scal_apply_op->setBCoeffs(lev, GetArrOfConstPtrs(bface[lev]));
#if defined(AMREX_MLTENSOROP_HAS_MAPPING_FACTORS)
    if (mesh_mapping) {
      m_apply_op->setMappingFactors(
        lev, {AMREX_D_DECL(
               &mm->fac_fc(lev, 0), &mm->fac_fc(lev, 1), &mm->fac_fc(lev, 2))});
    }
#endif
#endif
  }
  amrex::MLMG mlmg_tensor(*m_apply_op);
  amrex::MLMG mlmg_scal(*m_scal_apply_op);

  // The composite solvers: one setup per component per call (the matrix
  // does not change across the outer iterations, only the right-hand
  // side does); the solver setup is kept across them, and across calls
  // with reuse level 2
  for (int n = 0; n < AMREX_SPACEDIM; ++n) {
    auto& op = *m_hmlabeclap[n];
    op.setMaxIter(max_iter);
    op.setReuseSolverSetup(m_mlhypre_reuse_setup > 0);
    if (m_mlhypre_reuse_setup < 2) {
      op.resetSolverSetup();
    }
    // This component's coefficients and boundary data (the ghost cells of
    // a_vel; setup copies them)
    amrex::Vector<amrex::MultiFab const*> acoefs(nlev);
    amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>> bcoefs(
      nlev);
    amrex::Vector<amrex::MultiFab> bface_n;
    amrex::Vector<amrex::MultiFab> bndry_n;
    bface_n.reserve(nlev * AMREX_SPACEDIM);
    bndry_n.reserve(nlev);
    for (int lev = 0; lev < nlev; ++lev) {
      acoefs[lev] = &acoef[lev];
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        bface_n.emplace_back(bface[lev][idim], amrex::make_alias, n, 1);
        bcoefs[lev][idim] = &bface_n.back();
      }
      bndry_n.emplace_back(*a_vel[lev], amrex::make_alias, n, 1);
    }
#ifdef AMREX_USE_EB
    amrex::Vector<amrex::MultiFab const*> eb_beta(a_beta.begin(), a_beta.end());
    if (m_pelelm->m_useEBinflow != 0) {
      amrex::Vector<amrex::MultiFab> ebvel_n;
      ebvel_n.reserve(nlev);
      for (int lev = 0; lev < nlev; ++lev) {
        ebvel_n.emplace_back(
          *(m_pelelm->getEBState(
            lev, VELX, AMREX_SPACEDIM, m_pelelm->AmrOldTime)),
          amrex::make_alias, n, 1);
      }
      op.setEBDirichlet(GetVecOfConstPtrs(ebvel_n), eb_beta);
    } else {
      op.setEBHomogDirichlet(eb_beta);
    }
#endif
    op.setup(
      1.0, a_dt, acoefs, bcoefs, lobc[n], hibc[n], GetVecOfConstPtrs(bndry_n));
    op.setThrowException(true);
  }

  // Outer iterations from the initial guess in a_vel
  const amrex::Real rtol =
    (m_mlhypre_outer_rtol > 0.0) ? m_mlhypre_outer_rtol : m_mg_rtol;
  int total_iters = 0;
  int outer = 0;
  amrex::Real change = 0.0;
  bool converged = false;
  for (outer = 1; outer <= m_mlhypre_max_outer; ++outer) {
    // The lagged terms of u^{k-1}
    for (int lev = 0; lev < nlev; ++lev) {
      amrex::MultiFab::Copy(vel_k[lev], *a_vel[lev], 0, 0, AMREX_SPACEDIM, 1);
#ifdef AMREX_USE_EB
      amrex::EB_set_covered(
        vel_k[lev], 0, AMREX_SPACEDIM, vel_k[lev].nGrow(), 0.0);
#endif
      // setLevelBC copies the boundary values at the call: after the fill
      m_apply_op->setLevelBC(lev, &vel_k[lev]);
      m_scal_apply_op->setLevelBC(lev, &vel_k[lev]);
      // The applies leave the coarse cells under a finer level (and the
      // covered cells) alone: clear them first
      divtau[lev].setVal(0.0);
      divb[lev].setVal(0.0);
    }
    mlmg_tensor.apply(GetVecOfPtrs(divtau), GetVecOfPtrs(vel_k));
    mlmg_scal.apply(GetVecOfPtrs(divb), GetVecOfPtrs(vel_k));
    for (int lev = 0; lev < nlev; ++lev) {
      amrex::MultiFab::Copy(rhs_k[lev], a_rhs[lev], 0, 0, AMREX_SPACEDIM, 0);
      amrex::MultiFab::Saxpy(
        rhs_k[lev], a_dt, divtau[lev], 0, 0, AMREX_SPACEDIM, 0);
      amrex::MultiFab::Saxpy(
        rhs_k[lev], -a_dt, divb[lev], 0, 0, AMREX_SPACEDIM, 0);
    }
    // The composite solves, one component at a time
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
      amrex::Vector<amrex::MultiFab> sol_n;
      amrex::Vector<amrex::MultiFab> rhs_n;
      for (int lev = 0; lev < nlev; ++lev) {
        sol_n.emplace_back(*a_vel[lev], amrex::make_alias, n, 1);
        rhs_n.emplace_back(rhs_k[lev], amrex::make_alias, n, 1);
      }
      try {
        m_hmlabeclap[n]->solve(
          GetVecOfPtrs(sol_n), GetVecOfConstPtrs(rhs_n), m_mg_rtol, 0.0);
      } catch (const std::exception& e) {
        amrex::Abort(
          "HypreMLABecLap solve for velocity diffusion (component " +
          std::to_string(n) + ") failed: " + e.what());
      }
      total_iters += m_hmlabeclap[n]->getNumIters();
    }
    // Convergence of the outer iteration: the change of the velocity
    change = 0.0;
    amrex::Real unorm = 0.0;
    for (int lev = 0; lev < nlev; ++lev) {
      amrex::MultiFab::Subtract(
        vel_k[lev], *a_vel[lev], 0, 0, AMREX_SPACEDIM, 0);
      for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        change = amrex::max(change, vel_k[lev].norm0(n, 0, false, true));
        unorm = amrex::max(unorm, a_vel[lev]->norm0(n, 0, false, true));
      }
    }
    if (m_mg_verbose > 1) {
      amrex::Print() << "HypreMLABecLap: Velocity diffusion: outer iteration "
                     << outer << ", max change " << change << " (max |u| "
                     << unorm << ")\n";
    }
    if (change <= rtol * unorm + m_mg_atol) {
      converged = true;
      break;
    }
  }
  if (m_mg_verbose > 0) {
    amrex::Print() << "HypreMLABecLap: Velocity diffusion: "
                   << amrex::min(outer, m_mlhypre_max_outer)
                   << " outer iterations, " << total_iters
                   << " hypre iterations in all, max change " << change << "\n";
  }
  if (!converged) {
    amrex::Abort(
      "HypreMLABecLap velocity diffusion: the outer iteration did not "
      "converge in " +
      std::to_string(m_mlhypre_max_outer) + " iterations (max change " +
      std::to_string(change) + ")");
  }
  // As MLMG: the coarse cells under a finer level hold the average of the
  // fine solution
  for (int lev = finest_level - 1; lev >= 0; --lev) {
#ifdef AMREX_USE_EB
    amrex::EB_average_down(
      *a_vel[lev + 1], *a_vel[lev], 0, AMREX_SPACEDIM, m_pelelm->refRatio(lev));
#else
    amrex::average_down(
      *a_vel[lev + 1], *a_vel[lev], 0, AMREX_SPACEDIM, m_pelelm->refRatio(lev));
#endif
  }
}
#endif
