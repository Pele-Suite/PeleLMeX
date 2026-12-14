#include <PeleLMeX.H>
#include <PeleLMeX_MLMGUtils.H>
#include <PrecondOp.H>
#include <AMReX_ParmParse.H>

//---------------------------------------------------------------------------------------
// Preconditioner Operator
PrecondOp::PrecondOp(PeleLM* a_pelelm) : m_pelelm(a_pelelm)
{
  readParameters();

  // Solve LPInfo
  amrex::LPInfo info_diff;
  info_diff.setMaxCoarseningLevel(m_mg_max_coarsening_level_diff);
  amrex::LPInfo info_Stilda;
  info_Stilda.setMaxCoarseningLevel(m_mg_max_coarsening_level_Stilda);

  // Apply LPInfo (no coarsening)
  amrex::LPInfo info_apply;
  info_apply.setMaxCoarseningLevel(0);

  // Diff/Drift Op
  m_diff.reset(new amrex::MLABecLapDrift(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_diff));
  m_diff->setMaxOrder(m_mg_maxorder);

  // Drift Op
  m_drift.reset(new amrex::MLABecLaplacian(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_apply));
  m_drift->setMaxOrder(m_mg_maxorder);

  // Stilda Op
  m_Stilda.reset(new amrex::MLABecLaplacian(
    m_pelelm->Geom(0, m_pelelm->finestLevel()),
    m_pelelm->boxArray(0, m_pelelm->finestLevel()),
    m_pelelm->DistributionMap(0, m_pelelm->finestLevel()), info_Stilda));
  m_Stilda->setMaxOrder(m_mg_maxorder);

  // MLMGs
  m_mlmg_diff = std::make_unique<amrex::MLMG>(*m_diff);
  setMLMGOptions(
    *m_mlmg_diff, m_diff_verbose, m_diff_bottom_solver,
    "ef.precond.diff_bottom_solver");
  // The smoothing options are the electron solve's only, as before
  m_mlmg_diff->setPreSmooth(m_num_pre_smooth);
  m_mlmg_diff->setPostSmooth(m_num_post_smooth);
  m_mlmg_drift = std::make_unique<amrex::MLMG>(*m_drift);
  m_mlmg_drift->setVerbose(m_drift_verbose);
  m_mlmg_Stilda = std::make_unique<amrex::MLMG>(*m_Stilda);
  setMLMGOptions(
    *m_mlmg_Stilda, m_Stilda_verbose, m_Stilda_bottom_solver,
    "ef.precond.Stilda_bottom_solver");
  m_mlmg_Stilda->setMultigridType(m_Stilda_mg_type);
}

void
PrecondOp::setMLMGOptions(
  amrex::MLMG& a_mlmg,
  int a_verbose,
  const std::string& a_bottom_solver,
  const std::string& a_prefix) const
{
  a_mlmg.setVerbose(a_verbose);
  a_mlmg.setBottomVerbose(m_bottom_verbose);
  a_mlmg.setMaxIter(m_mg_max_iter);
  a_mlmg.setBottomMaxIter(m_mg_bottom_maxiter);
  if (m_fixed_mg_it > 0) {
    a_mlmg.setFixedIter(m_fixed_mg_it);
  }
  MLMGUtils::setBottomSolver(
    a_mlmg, a_bottom_solver, a_prefix, m_hypre_namespace, m_mg_bottom_rtol);
}

void
PrecondOp::setDiffOpScalars(
  const amrex::Real& aScal, const amrex::Real& bScal, const amrex::Real& cScal)
{
  m_diff->setScalars(aScal, bScal, cScal);
}

void
PrecondOp::setDiffOpRelaxation(const amrex::Real& a_omega)
{
  m_diff->setDriftRelaxation(a_omega);
}

void
PrecondOp::setDriftOpScalars(const amrex::Real& aScal, const amrex::Real& bScal)
{
  m_drift->setScalars(aScal, bScal);
}

void
PrecondOp::setStildaOpScalars(
  const amrex::Real& aScal, const amrex::Real& bScal)
{
  m_Stilda->setScalars(aScal, bScal);
}

void
PrecondOp::setDiffOpBCs(const amrex::BCRec& a_bcrec)
{
  m_diff_lobc = getOpBC(amrex::Orientation::low, a_bcrec);
  m_diff_hibc = getOpBC(amrex::Orientation::high, a_bcrec);
  m_diff->setDomainBC(m_diff_lobc, m_diff_hibc);
}

void
PrecondOp::setDriftOpBCs(const amrex::BCRec& a_bcrec)
{
  m_drift->setDomainBC(
    getOpBC(amrex::Orientation::low, a_bcrec),
    getOpBC(amrex::Orientation::high, a_bcrec));
}

void
PrecondOp::setStildaOpBCs(const amrex::BCRec& a_bcrec)
{
  m_Stilda->setDomainBC(
    getOpBC(amrex::Orientation::low, a_bcrec),
    getOpBC(amrex::Orientation::high, a_bcrec));
}

void
PrecondOp::setDiffOpLevelBC(int lev, amrex::MultiFab* a_MF)
{
  m_diff->setLevelBC(lev, a_MF);
}

void
PrecondOp::setDriftOpLevelBC(int lev, amrex::MultiFab* a_MF)
{
  m_drift->setLevelBC(lev, a_MF);
}

void
PrecondOp::setStildaOpLevelBC(int lev, amrex::MultiFab* a_MF)
{
  m_Stilda->setLevelBC(lev, a_MF);
}

void
PrecondOp::setDiffOpACoeff(int lev, const amrex::Real& acoeff)
{
  m_diff->setACoeffs(lev, acoeff);
}

void
PrecondOp::setDiffOpBCoeff(
  int lev, const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_bCoeff)
{
  m_diff->setBCoeffs(lev, a_bCoeff);
}

void
PrecondOp::setDiffOpCCoeff(
  int lev, const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_cCoeff)
{
  // MLABecLapDrift rejects a drift entering through a Neumann face, where the
  // ghost cell is the cell itself. Electrons can drift back in through an
  // outflow, so the preconditioner drops that inflow; the Newton residual
  // keeps the full flux, so only the convergence rate can change.
  // setDiffOpBCs must come first.
  const amrex::Box& domain = m_pelelm->Geom(lev).Domain();
  amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> cCoeff;
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    const amrex::MultiFab& c_in = *a_cCoeff[idim];
    cCoeff[idim].define(
      c_in.boxArray(), c_in.DistributionMap(), c_in.nComp(), 0);
    amrex::MultiFab::Copy(cCoeff[idim], c_in, 0, 0, c_in.nComp(), 0);
    const bool lo_neumann = m_diff_lobc[idim] == amrex::LinOpBCType::Neumann;
    const bool hi_neumann = m_diff_hibc[idim] == amrex::LinOpBCType::Neumann;
    if (!lo_neumann && !hi_neumann) {
      continue;
    }
    const amrex::Box lo_face = amrex::bdryLo(domain, idim);
    const amrex::Box hi_face = amrex::bdryHi(domain, idim);
    const int ncomp = c_in.nComp();
    for (amrex::MFIter mfi(cCoeff[idim]); mfi.isValid(); ++mfi) {
      const amrex::Box& vbx = mfi.validbox();
      const auto& c = cCoeff[idim].array(mfi);
      // Inflow is c > 0 through a low face and c < 0 through a high one
      if (lo_neumann && vbx.intersects(lo_face)) {
        amrex::ParallelFor(
          vbx & lo_face, ncomp,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
            c(i, j, k, n) = amrex::min(c(i, j, k, n), amrex::Real(0.0));
          });
      }
      if (hi_neumann && vbx.intersects(hi_face)) {
        amrex::ParallelFor(
          vbx & hi_face, ncomp,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
            c(i, j, k, n) = amrex::max(c(i, j, k, n), amrex::Real(0.0));
          });
      }
    }
  }
  m_diff->setDriftCoeffs(lev, amrex::GetArrOfConstPtrs(cCoeff));
}

void
PrecondOp::getDiffOpDiagonal(int lev, amrex::MultiFab& a_diffOpDiag)
{
  // normalize divides by the diagonal of the operator. The coefficients have
  // just been set: update() applies the RZ metric to a and b (the drift's is
  // applied by setDriftCoeffs) and averages them down, as a solve would first
  if (m_diff->needsUpdate()) {
    m_diff->update();
  }
  a_diffOpDiag.setVal(1.0);
  m_diff->normalize(lev, 0, a_diffOpDiag);
  a_diffOpDiag.invert(1.0, 0);
  // In RZ that is the diagonal of the r-weighted operator, r D. The Schur
  // complement wants D itself: the Stilda operator applies r to its own
  // coefficients
  m_diff->unapplyMetricTerm(lev, 0, a_diffOpDiag);
}

void
PrecondOp::setDriftOpBCoeff(
  int lev, const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_bCoeff)
{
  m_drift->setBCoeffs(lev, a_bCoeff);
}

void
PrecondOp::setStildaOpBCoeff(
  int lev, const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_bCoeff)
{
  m_Stilda->setBCoeffs(lev, a_bCoeff);
}

void
PrecondOp::diffOpSolve(
  const amrex::Vector<amrex::MultiFab*>& a_sol,
  const amrex::Vector<const amrex::MultiFab*>& a_rhs)
{
  m_mlmg_diff->solve(a_sol, a_rhs, m_mg_rtol, m_mg_atol);
}

void
PrecondOp::StildaOpSolve(
  const amrex::Vector<amrex::MultiFab*>& a_sol,
  const amrex::Vector<const amrex::MultiFab*>& a_rhs)
{
  m_mlmg_Stilda->solve(a_sol, a_rhs, m_mg_rtol, m_mg_atol);
}

void
PrecondOp::driftOpApply(
  const amrex::Vector<amrex::MultiFab*>& a_Ax,
  const amrex::Vector<amrex::MultiFab*>& a_x)
{
  m_mlmg_drift->apply(a_Ax, a_x);
}

amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM>
PrecondOp::getOpBC(amrex::Orientation::Side a_side, const amrex::BCRec& a_bc)
{
  amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> r;
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    if (m_pelelm->Geom(0).isPeriodic(idim)) {
      r[idim] = amrex::LinOpBCType::Periodic;
    } else {
      auto amrexbc =
        (a_side == amrex::Orientation::low) ? a_bc.lo(idim) : a_bc.hi(idim);
      if (amrexbc == amrex::BCType::ext_dir) {
        r[idim] = amrex::LinOpBCType::Dirichlet;
      } else if (
        amrexbc == amrex::BCType::foextrap ||
        amrexbc == amrex::BCType::hoextrap ||
        amrexbc == amrex::BCType::reflect_even) {
        r[idim] = amrex::LinOpBCType::Neumann;
      } else if (amrexbc == amrex::BCType::reflect_odd) {
        r[idim] = amrex::LinOpBCType::reflect_odd;
      } else {
        r[idim] = amrex::LinOpBCType::bogus;
      }
    }
  }
  return r;
}

void
PrecondOp::readParameters()
{
  amrex::ParmParse pp("ef.precond");

  pp.query("diff_verbose", m_diff_verbose);
  pp.query("drift_verbose", m_drift_verbose);
  pp.query("Stilda_verbose", m_Stilda_verbose);
  pp.query("bottom_verbose", m_bottom_verbose);
  pp.query("fixedIter", m_fixed_mg_it);
  pp.query("rtol", m_mg_rtol);
  pp.query("atol", m_mg_atol);
  pp.query("max_iter", m_mg_max_iter);
  pp.query("bottom_maxiter", m_mg_bottom_maxiter);
  pp.query("bottom_rtol", m_mg_bottom_rtol);
  pp.query("max_order", m_mg_maxorder);
  pp.query("max_coarsening_level_diff", m_mg_max_coarsening_level_diff);
  pp.query("max_coarsening_level_Stilda", m_mg_max_coarsening_level_Stilda);
  pp.query("num_pre_smooth", m_num_pre_smooth);
  pp.query("num_post_smooth", m_num_post_smooth);
  pp.query("diff_bottom_solver", m_diff_bottom_solver);
  pp.query("Stilda_bottom_solver", m_Stilda_bottom_solver);
  pp.query("hypre_namespace", m_hypre_namespace);
  pp.query_enum_case_insensitive("Stilda_multigrid_type", m_Stilda_mg_type);

  // The electron drift-diffusion operator is not symmetric: CG-based bottom
  // solvers do not apply, and the matrix ones do not take the drift
  if (!m_diff_bottom_solver.empty()) {
    const auto bs = MLMGUtils::parseBottomSolver(
      m_diff_bottom_solver, "ef.precond.diff_bottom_solver");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      bs == amrex::MLMG::BottomSolver::smoother ||
        bs == amrex::MLMG::BottomSolver::bicgstab,
      "ef.precond.diff_bottom_solver: the electron drift-diffusion operator "
      "is not symmetric and takes smoother or bicgstab only");
  }

  // Left-preconditioned GMRES (not flexible) needs a fixed linear
  // preconditioner. A fixed number of MLMG cycles from a zero guess is one
  // only if the bottom solve is linear too: the smoother, by default here,
  // not a Krylov solver. Without fixedIter, MLMG solves to rtol, close
  // enough to the operator's inverse.
  if ((m_pelelm->m_ef_GMRES_left_precond != 0) && (m_fixed_mg_it > 0)) {
    for (auto* bs : {&m_diff_bottom_solver, &m_Stilda_bottom_solver}) {
      if (bs->empty()) {
        *bs = "smoother";
      } else if (*bs != "smoother") {
        amrex::Print()
          << "WARNING: ef.precond bottom solver '" << *bs
          << "' with ef.precond.fixedIter makes the preconditioner nonlinear, "
             "which left-preconditioned GMRES does not allow; use the "
             "smoother or gmres.left_precond = 0 (flexible GMRES)\n";
      }
    }
  }
}
