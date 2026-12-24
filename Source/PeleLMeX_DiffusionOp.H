#ifndef DIFFUSION_OP_H
#define DIFFUSION_OP_H

#include <AMReX_MLMG.H>
#ifdef AMREX_USE_HYPRE
#include <AMReX_HypreMLABecLap.H>
#endif
#include <AMReX_BC_TYPES.H>

#ifdef AMREX_USE_EB
#include <AMReX_MLEBABecLap.H>
#include <AMReX_MLEBTensorOp.H>
#define COVERED_VAL 1.0e40
#endif
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLTensorOp.H>

class PeleLM;

// The LES turbulent coefficient PeleLM::getDiffusivity adds to the molecular
// one. Callers state it: it cannot be told from the component range, as a
// matrix-based solver takes the species one component at a time.
enum class TurbContrib {
  None,      // molecular coefficient only
  Viscosity, // + mu_t (one component)
  Thermal,   // + lambda_t (one component)
  Scalar     // + mu_t / Sc_t on every component (species, auxiliaries)
};

class DiffusionOp
{
public:
  // Methods

  // a_bounded_fields: the operator diffuses bounded fields (species,
  // auxiliary scalars), to which diffusion.cf_limit applies
  DiffusionOp(PeleLM* a_pelelm, int ncomp = 1, bool a_bounded_fields = false);

  // a_label names the solved variable in the solver output; "Species" and
  // "Temperature" also select the debug max_iter limits of that solve
  void diffuse_scalar(
    amrex::Vector<amrex::MultiFab*> const& a_phi,
    const int phi_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_rhs,
    const int rhs_comp,
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_fluxes,
    const int flux_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_acoeff,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
    const int bcoeff_comp,
    const TurbContrib a_turb,
    amrex::Vector<amrex::BCRec> a_bcrec,
    const int ncomp,
    const int isPoissonSolve,
    const amrex::Real dt,
    amrex::Vector<amrex::MultiFab const*> const& a_boundary,
    const std::string& a_label);

#ifdef AMREX_USE_EB
  void diffuse_scalar(
    amrex::Vector<amrex::MultiFab*> const& a_phi,
    const int phi_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_phiEB,
    const int phiEB_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_rhs,
    const int rhs_comp,
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_fluxes,
    const int flux_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_acoeff,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
    const int bcoeff_comp,
    const TurbContrib a_turb,
    amrex::Vector<amrex::MultiFab const*> const& a_bcoeffEB,
    const int bcoeffEB_comp,
    amrex::Vector<amrex::BCRec> a_bcrec,
    const int ncomp,
    const int isPoissonSolve,
    const amrex::Real dt,
    amrex::Vector<amrex::MultiFab const*> const& a_boundary,
    const std::string& a_label);
#endif

  void computeDiffLap(
    amrex::Vector<amrex::MultiFab*> const& laps,
    const int lap_comp,
    amrex::Vector<amrex::MultiFab const*> const& phi,
    const int phi_comp,
    amrex::Vector<amrex::MultiFab const*> const& bcoeff,
    const int bcoeff_comp,
    amrex::Vector<amrex::BCRec> a_bcrec,
    const int ncomp);

  void computeDiffFluxes(
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_fluxes,
    const int flux_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_phi,
    const int phi_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
    const int bcoeff_comp,
    const TurbContrib a_turb,
    amrex::Vector<amrex::BCRec> a_bcrec,
    const int ncomp,
    const int do_avgDown,
    amrex::Vector<amrex::MultiFab const*> const& a_boundary);

#ifdef AMREX_USE_EB
  void computeDiffFluxes(
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_fluxes,
    const int flux_comp,
    amrex::Vector<amrex::MultiFab*> const& a_EBflux,
    const int ebflux_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_phi,
    const int phi_comp,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_bcoeff,
    const int bcoeff_comp,
    const TurbContrib a_turb,
    amrex::Vector<amrex::MultiFab const*> const& a_EBvalue,
    amrex::Vector<amrex::MultiFab const*> const& a_EBbcoeff,
    amrex::Vector<amrex::BCRec> a_bcrec,
    const int ncomp,
    const int do_avgDown,
    amrex::Vector<amrex::MultiFab const*> const& a_boundary);
#endif

  void computeGradient(
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>& a_grad,
    const amrex::Vector<amrex::MultiFab*>& a_laps,
    const amrex::Vector<amrex::MultiFab const*>& a_phi,
    const amrex::Vector<amrex::MultiFab const*>& a_boundary,
    const amrex::BCRec& a_bcrec,
    const int do_avgDown,
    int comp = 0) const;

  void avgDownFluxes(
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_fluxes,
    const int flux_comp,
    const int ncomp) const;

  void readParameters();
  // hypre, PETSc or AlgMG solves (bottom, level 0 or composite)
  [[nodiscard]] bool useMatrixSolver() const;

  // Data and parameters
  PeleLM* m_pelelm;

#ifdef AMREX_USE_EB
  using ScalOp = amrex::MLEBABecLap;
#else
  using ScalOp = amrex::MLABecLaplacian;
#endif
  // Scalar diffusion apply operator (no coarsening). Null when the solve
  // operator serves for the applies too: see applyOp
  std::unique_ptr<ScalOp> m_scal_apply_op;

  // Scalar diffusion solve operator
  std::unique_ptr<ScalOp> m_scal_solve_op;

  // Poisson-like operator for gradients, built on first use
  mutable std::unique_ptr<ScalOp> m_gradient_op;

  [[nodiscard]] std::unique_ptr<ScalOp>
  makeOp(const amrex::LPInfo& a_info, int a_ncomp) const;

  // The operator for applies (fluxes, Laplacians). An operator solving all
  // its components at once uses its solve operator: an apply sets every
  // coefficient it reads and uses only the first multigrid level, which both
  // operators share; a second operator would hold the face coefficients
  // twice. With EB the 1-component operator keeps its own, as the EB
  // Dirichlet data it may be given (temperature) persist in an operator.
  ScalOp& applyOp()
  {
    return m_scal_apply_op ? *m_scal_apply_op : *m_scal_solve_op;
  }

  int m_ncomp = 1;

  // Components per linear solve: m_ncomp, or 1 for the matrix-based solvers
  // (see useMatrixSolver), which handle single-component systems only
  int m_ncomp_solve = 1;

  // Options to control MLMG behavior
  int m_mg_verbose = 0;
  int m_mg_bottom_verbose = 0;
  int m_mg_max_iter = 100;
  int m_mg_bottom_maxiter = 100;
  int m_mg_max_fmg_iter = 0;
  int m_mg_max_coarsening_level = 100;
  int m_mg_maxorder = 4;
  // Bound-preserving coarse/fine limiter on the multi-component (species,
  // auxiliary scalar) operators: AMReX MLCellLinOp::setCFLimiter
  int m_cf_limit = 0;
  int m_cf_limit_max_outer = 10;

  int m_num_pre_smooth = 2;
  int m_num_post_smooth = 2;

  amrex::Real m_mg_rtol = 1.0e-11;
  amrex::Real m_mg_atol = 1.0e-14;

  // Empty: keep the operator's default bottom solver
  std::string m_mg_bottom_solver;
  amrex::MultigridType m_mg_type = amrex::MultigridType::geometric;
  amrex::Real m_mg_bottom_rtol = -1.0;
  std::string m_hypre_namespace = "diffusion_hypre";

  // Solve with GMRES preconditioned by MLMG instead of MLMG alone
  bool m_use_gmres = false;
  int m_gmres_precond_iters = 1;

  // Composite (all AMR levels) solve with hypre (HypreMLABecLap), one
  // component at a time; options under m_mlhypre_prefix
  bool m_use_mlhypre = false;
  std::string m_mlhypre_prefix = "diffusion_mlhypre";
  // Reuse of the hypre solver setup. 0: no reuse, 1: within a solve call, 2:
  // across calls (AMReX redoes the setup when a solve with the reused setup
  // does not converge)
  int m_mlhypre_reuse_setup = 1;
#ifdef AMREX_USE_HYPRE
  // Kept across calls; rebuilt when the grids change. With EB, the solves
  // with a Dirichlet EB (setEBDirichlet, isothermal EB) use a second object:
  // the EB boundary condition type must not change under the setup reuse
  std::unique_ptr<amrex::HypreMLABecLap> m_hmlabeclap;
  std::unique_ptr<amrex::HypreMLABecLap> m_hmlabeclap_ebd;
  amrex::Vector<amrex::BoxArray> m_hmlabeclap_grids;
  amrex::Vector<amrex::DistributionMapping> m_hmlabeclap_dmaps;
  // The composite solver for the current grids (constructed when needed; with
  // EB, its EB operator with the b coefficients at the face centroids)
  amrex::HypreMLABecLap& compositeOp(bool eb_dirichlet);
  // Set up and solve one component with the composite solver: the matrix
  // values are updated in place and the solver setup is kept according to
  // m_mlhypre_reuse_setup (redone for the first component of a call below
  // level 2); mlmg is prepared for the fluxes of the solution
  void compositeSolve(
    amrex::HypreMLABecLap& op,
    amrex::Real alpha,
    amrex::Real beta,
    amrex::Vector<amrex::MultiFab const*> const& acoefs,
    amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>> const&
      bcoefs,
    amrex::BCRec const& bcrec,
    amrex::Vector<amrex::MultiFab const*> const& boundary,
    amrex::Vector<amrex::MultiFab*> const& sol,
    amrex::Vector<amrex::MultiFab const*> const& rhs,
    int max_iter,
    int comp,
    std::string const& mg_variable,
    amrex::MLMG& mlmg);
#endif

  // MLMG failure debugging options
  int m_mg_fail_sdc_miniter = -1;
  int m_mg_fail_deltaT_miniter = -1;
  int m_mg_fail_species_maxiter_after_sdc_miniter = -1;
  int m_mg_fail_temp_maxiter_after_sdc_deltaT_miniter = -1;
};

class DiffusionTensorOp
{
public:
  DiffusionTensorOp(PeleLM* a_pelelm);

  void compute_divtau(
    amrex::Vector<amrex::MultiFab*> const& a_divtau,
    amrex::Vector<amrex::MultiFab const*> const& a_vel,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_beta,
    const amrex::BCRec& a_bcrec,
    const amrex::Real scale);

  void diffuse_velocity(
    amrex::Vector<amrex::MultiFab*> const& a_vel,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_beta,
    const amrex::BCRec& a_bcrec,
    const amrex::Real dt,
    amrex::Vector<amrex::MultiFab const*> const& a_extSource = {});

  void computeGradientTensor(
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> const&
      a_velgrad,
    amrex::Vector<amrex::MultiFab const*> const& a_vel);

#ifdef AMREX_USE_HYPRE
  // The composite velocity solve of diffuse_velocity (public for the CUDA
  // extended lambdas)
  void diffuse_velocity_composite(
    amrex::Vector<amrex::MultiFab*> const& a_vel,
    amrex::Vector<amrex::MultiFab const*> const& a_density,
    amrex::Vector<amrex::MultiFab const*> const& a_beta,
    const amrex::BCRec& a_bcrec,
    amrex::Real a_dt,
    amrex::Vector<amrex::MultiFab> const& a_rhs,
    int max_iter);
#endif

private:
  void readParameters();

  // Data and parameters
  PeleLM* m_pelelm;

#ifdef AMREX_USE_EB
  using TensorOp = amrex::MLEBTensorOp;
#else
  using TensorOp = amrex::MLTensorOp;
#endif
  // Solve operator, also used for the applies (divTau, velocity gradients).
  // As computeGradientTensor resets its scalars, shear viscosity and level
  // BCs, and getDiffusivity with LES can call it (the turbulent viscosity at
  // t = 0), the solve and divTau set the scalars after their coefficient loop
  std::unique_ptr<TensorOp> m_solve_op;

  // Options to control MLMG behavior
  int m_mg_verbose = 0;
  int m_mg_bottom_verbose = 0;
  int m_mg_max_iter = 100;
  int m_mg_bottom_maxiter = 100;
  int m_mg_max_fmg_iter = 0;
  int m_mg_max_coarsening_level = 100;
  int m_mg_maxorder = 2;

  int m_num_pre_smooth = 2;
  int m_num_post_smooth = 2;

  amrex::Real m_mg_rtol = 1.0e-11;
  amrex::Real m_mg_atol = 1.0e-14;

  // Empty: keep the operator's default bottom solver
  std::string m_mg_bottom_solver;

  // Solve with GMRES preconditioned by MLMG instead of MLMG alone
  bool m_use_gmres = false;
  int m_gmres_precond_iters = 1;
  int m_gmres_restart = -1; // <= 0: GMRES default

  // Composite (all AMR levels) solve with hypre (HypreMLABecLap): the
  // velocity components are solved one at a time with the scalar part of
  // the tensor operator (a = rho, b = mu, 4/3 mu in the component's own
  // direction), the cross-component part lagged and iterated to
  // convergence (see diffuse_velocity_composite); options under
  // m_mlhypre_prefix
  bool m_use_mlhypre = false;
  std::string m_mlhypre_prefix = "diffusion_mlhypre";
  // Reuse of the hypre solver setup: 0 none, 1 within a call (across the
  // outer iterations), 2 across calls
  int m_mlhypre_reuse_setup = 1;
  int m_mlhypre_max_outer = 50;
  amrex::Real m_mlhypre_outer_rtol = -1.0; // <= 0: the solve rtol
#ifdef AMREX_USE_HYPRE
  // One composite solver per velocity component (the b coefficients and
  // the boundary conditions differ), kept across calls; rebuilt when the
  // grids change
  amrex::Vector<std::unique_ptr<amrex::HypreMLABecLap>> m_hmlabeclap;
  amrex::Vector<amrex::BoxArray> m_hmlabeclap_grids;
  amrex::Vector<amrex::DistributionMapping> m_hmlabeclap_dmaps;
  // The scalar part of the tensor operator (apply only, AMREX_SPACEDIM
  // components)
#ifdef AMREX_USE_EB
  std::unique_ptr<amrex::MLEBABecLap> m_scal_apply_op;
#else
  std::unique_ptr<amrex::MLABecLaplacian> m_scal_apply_op;
#endif
#endif

  // MLMG failure debugging options
  int m_mg_fail_sdc_miniter = -1;
  int m_mg_fail_maxiter_after_sdc_miniter = -1;
};

#endif
