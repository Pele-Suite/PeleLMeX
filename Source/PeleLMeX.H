#ifndef PeleLMeX_H
#define PeleLMeX_H

// PeleLMeX includes
#include <limits>
#include <map>
#include <tuple>
#include <utility>

#include "PeleLMeX_UserKeys.H"
#include "PeleLMeX_Index.H"
#include "PeleLMeX_Derive.H"
#include "pelelmex_prob.H"
#include "PeleLMeX_DiffusionOp.H"
#include "DiagBase.H"
#include "PeleLMeX_FlowControllerData.H"
#include "PeleLMeX_BPatch.H"
#include "PeleLMeX_MeshMap.H"
#include "PeleLMeX_MeshMappedCellConsInterp.H"

#ifdef AMREX_USE_ASCENT
#include <AMReX_Conduit_Blueprint.H>
#include <ascent.hpp>
#include "PeleLMeX_Ascent.H"
#endif

#ifdef PELE_USE_PLASMA
#include "PrecondOp.H"
#endif

// PelePhysics lib
#include <mechanism.H>
#include <PelePhysics.H>
#include <PMFData.H>
#include <PltFileManager.H>
#include <ReactorBase.H>
#include <TurbForcing.H>
#include <Utilities.H>

// AMReX-Hydro lib
#include <hydro_MacProjector.H>
#include <hydro_NodalProjector.H>
#include <hydro_godunov_ppm.H>

// AMReX lib
#include <AMReX_AmrCore.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_BC_TYPES.H>
#include <AMReX_ErrorList.H>
#include <AMReX_VisMF.H>

#ifdef PELE_USE_RADIATION
#include <PeleLMRad.H>
#endif

// Forward declarations
#ifdef PELE_USE_SPRAY
class SprayParticleContainer;
#endif

#ifdef PELE_USE_SOOT
class SootModel;
#endif

const std::string PrettyLine = " " + std::string(78, '=') + "\n";

namespace pele::physics::turbinflow {
struct TurbInflow;
} // namespace pele::physics::turbinflow

// State inflow, on top of TurbInflow (PeleLMeX_BCfill.H)
struct StateInflow;
struct StateInflowData;

// Per-box covered flags from PeleLM::coveredBoxes(): is_covered[box_no] is
// nonzero for a fully EB-covered box. Without EB, a compile-time 0.
struct CoveredBoxFlags
{
#ifdef AMREX_USE_EB
  const int* flags = nullptr;
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
  operator[](int a_box) const noexcept
  {
    return flags[a_box];
  }
#else
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
  operator[](int /*a_box*/) const noexcept
  {
    return 0;
  }
#endif
};

class PeleLM : public amrex::AmrCore
{

public:
  enum TimeStamp : std::uint8_t { AmrOldTime, AmrHalfTime, AmrNewTime };

  // constructor
  PeleLM();

  // destructor
  ~PeleLM() override;

  PeleLM(const PeleLM&) = delete;
  PeleLM& operator=(const PeleLM&) = delete;
  PeleLM(PeleLM&&) = delete;
  PeleLM& operator=(PeleLM&&) = delete;

  // Setup function
  void Setup();

  // Init function
  void Init();

  // Simulation function
  void Evolve();

#ifdef AMREX_USE_ASCENT
  void doInSituViz();
#endif

  // Unit Test function
  void Evaluate();

  // Time advance function
  void Advance(const int is_init);

  //-----------------------------------------------------------------------------
  // Virtual AmrCore functions
  void regrid(
    const int lbase,
    const amrex::Real time,
    const bool initial = false) override;

  void MakeNewLevelFromScratch(
    const int lev,
    const amrex::Real time,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm) override;

  void ErrorEst(
    const int lev,
    amrex::TagBoxArray& tags,
    const amrex::Real time,
    const int ng) override;

  void MakeNewLevelFromCoarse(
    const int lev,
    const amrex::Real time,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm) override;

  void RemakeLevel(
    const int lev,
    const amrex::Real time,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm) override;

  void ClearLevel(const int lev) override;

  /**
   * \brief Distribution map for a new BoxArray on a given level. With EB and
   * load balancing on, balanced on the cell count weighted by box type;
   * otherwise the AmrCore default.
   */
  [[nodiscard]] amrex::DistributionMapping
  MakeDistributionMap(int lev, amrex::BoxArray const& ba) override;
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // SETUP

  // ReadParameters
  void readParameters();
  void setupExtSourcesSDC();

  // ReadIOParameters
  void readIOParameters();

  // ReadProblemParameters
  void readProbParm();
  void freeProbParm();

  // ReadGridFile
  void readGridFile(
    const std::string& grid_file, amrex::Vector<amrex::BoxArray>& input_ba);

#ifdef PELE_USE_SPRAY
  // ReadSprayParameters
  void SprayReadParameters();

  // SpraySetup
  void SpraySetup();

  // SprayCreateData
  void SprayCreateData();

  // SprayInit
  void SprayInit();
#endif

  // VariablesSetup
  void variablesSetup();

  // DerivedSetup
  void derivedSetup();

  // EvaluateSetup
  void evaluateSetup();

  // TaggingSetup
  void taggingSetup();

  // ResizeArray
  void resizeArray();
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  /**
   * \brief Data container for the state data and long lived derived data
   */
  struct LevelData
  {
    LevelData() = default;
    LevelData(
      amrex::BoxArray const& ba,
      amrex::DistributionMapping const& dm,
      amrex::FabFactory<amrex::FArrayBox> const& factory,
      const int a_incompressible,
      const int a_has_divu,
      const int a_nAux,
      const int a_nGrowState,
      const int a_use_soret,
      const int a_do_les,
      const LevelData* a_shareDiffusivity = nullptr);

    // cell-centered state multifabs
    amrex::MultiFab
      state; // State data: velocity, density, rhoYs, rhoH, Temp, RhoRT
    amrex::MultiFab auxiliaries; // Auxiliary variables (passive scalars and
                                 // others) (dim:m_nAux)
    amrex::MultiFab gp;          // pressure gradient (dim:AMREX_SPACEDIM)
    amrex::MultiFab divu;        // Velocity divergence constraint

    // node-centered state multifabs
    amrex::MultiFab press; // nodal pressure (dim:1)

    // cell-centered transport multifabs
    amrex::MultiFab visc_cc; // Viscosity (dim:1)
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>
      visc_turb_fc; // Turbulent Viscosity (dim:)
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>
      lambda_turb_fc; // Turbulent thermal conductivity (dim:)
    // Diffusivities. The old-time level data aliases the new-time ones (see
    // a_shareDiffusivity): the old-time values are read only at the start
    // of a step, before calcDiffusivity(AmrNewTime) would overwrite them
    amrex::MultiFab diff_cc;     // Diffusivity (dim:NUM_SPECIES+2)
    amrex::MultiFab diff_aux_cc; // Diffusivity of auxiliaries (dim:m_nAux)
#ifdef PELE_USE_PLASMA
    amrex::MultiFab diffE_cc; // Electron diffusivity (dim:1)
    amrex::MultiFab mobE_cc;  // Electron mobility (dim:1)
    amrex::MultiFab mob_cc;   // Species mobility (dim:NUM_IONS)
#endif
  };

  /**
   * \brief Data container for reaction data
   */
  struct LevelDataReact
  {
    LevelDataReact() = default;
    LevelDataReact(
      const amrex::BoxArray& ba,
      const amrex::DistributionMapping& dm,
      const amrex::FabFactory<amrex::FArrayBox>& factory);
    amrex::MultiFab I_R;    // Species reaction rates
    amrex::MultiFab functC; // Implicit integrator function call count
#ifdef PELE_USE_PLASMA
    amrex::MultiFab I_RnE; // Electron number density reaction term
#endif
  };
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  /**
   * \brief Advance function data container for diffusion term
   */
  struct AdvanceDiffData
  {
    AdvanceDiffData() = default;
    AdvanceDiffData(
      const int a_finestLevel,
      const amrex::Vector<amrex::BoxArray>& ba,
      const amrex::Vector<amrex::DistributionMapping>& dm,
      const amrex::Vector<std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>>>&
        factory,
      const int a_use_wbar,
      const int a_use_soret,
      const int a_nAux,
      const int is_init = 0,
      const bool a_ext_sources_SDC = false,
      const int a_nGrowExt = 0);
    // The diffusion terms have no ghost cells: they are computed and read on
    // valid cells only
    amrex::Vector<amrex::MultiFab> Dn;   // Diffusion term t^n
    amrex::Vector<amrex::MultiFab> Dnp1; // Diffusion term t^(n+1,k)
    amrex::Vector<amrex::MultiFab> Dhat; // Diffusion term t^(n+1,k+1)

    amrex::Vector<amrex::MultiFab> Dn_aux; // Diffusion term t^n for auxiliaries
    amrex::Vector<amrex::MultiFab>
      Dnp1_aux; // Diffusion term t^(n+1,k) for auxiliaries
    amrex::Vector<amrex::MultiFab>
      Dhat_aux; // Diffusion term t^(n+1,k+1) for auxiliaries

    amrex::Vector<amrex::MultiFab> Dwbar; // Diffusion term of Wbar
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>
      wbar_fluxes;                     // Wbar flux correction
    amrex::Vector<amrex::MultiFab> DT; // Diffusion term of T (soret flux)
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>
      soret_fluxes; // Soret flux correction

    // ext_sources_SDC only: external sources at t^n and t^(n+1,k), and the
    // part of S^n held frozen over the step (spray, soot, radiation)
    amrex::Vector<amrex::MultiFab> extSrc_n;
    amrex::Vector<amrex::MultiFab> extSrc_np1;
    amrex::Vector<amrex::MultiFab> extSrc_frozen;
  };
  /**
   * \brief Advance function data container for advection term
   */
  struct AdvanceAdvData
  {
    AdvanceAdvData() = default;
    AdvanceAdvData(
      const int a_finestLevel,
      const amrex::Vector<amrex::BoxArray>& ba,
      const amrex::Vector<amrex::DistributionMapping>& dm,
      const amrex::Vector<std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>>>&
        factory,
      const int a_incompressible,
      const int a_nAux,
      const int a_nGrowAdv,
      const int a_nGrowMAC);
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>
      umac; // MAC face velocity
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>
      umac_pred; // Predicted (unprojected) umac, kept over the SDC iterations
    amrex::Vector<amrex::MultiFab> AofS; // Scalar advection term at t^(n+1/2)
    amrex::Vector<amrex::MultiFab>
      AofS_aux; // Scalar advection term for auxiliaries at t^(n+1/2)
    amrex::Vector<amrex::MultiFab> chi; // Thermodynamic constraint
    amrex::Vector<amrex::MultiFab>
      Forcing; // Scalar forcing for both advection and diffusion
    amrex::Vector<amrex::MultiFab>
      Forcing_aux; // Scalar forcing for auxiliaries for both advection and
                   // diffusion
    amrex::Vector<amrex::MultiFab> mac_divu; // divu used in MAC projection
#ifdef PELE_USE_PLASMA
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>>
      uDrift; // ions drift face velocity
#endif
  };
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // INIT

  /**
   * \brief Top level initialization function
   */
  void initData();

  /**
   * \brief Fill the initial level data container
   * using the user defined init function
   * \param lev the target level index
   */
  void initLevelData(const int lev);

  /**
   * \brief Fill the initial level data container
   * using the data from a pltfile
   * \param a_pltFile path to PeleLMeX plot file
   */
  void initLevelDataFromPlt(const int a_lev, const std::string& a_dataPltFile);

  /**
   * \brief Compute level shift for multi-level mapping when coarsening from a
   * plotfile. Currently only supports 2x coarsening and returns 1 when enabled.
   * \param pltData reference to PltFileManager
   * \return level shift (0 if no coarsening, 1 for 2x)
   */
  int computeLevelShift(pele::physics::pltfilemanager::PltFileManager& pltData);

  /**
   * \brief Coarsen level data from plotfile using conservative averaging
   * \param a_lev target level index
   * \param pltData reference to PltFileManager
   * \param coarsen_ratio refinement ratio for coarsening
   */
  void coarsenLevelFromPlt(
    const int a_lev,
    pele::physics::pltfilemanager::PltFileManager& pltData,
    const amrex::IntVect& coarsen_ratio);

  /**
   * \brief Adds the velocity level data to state
   * data using the velocities from a pltfile
   * \param a_velPltFile path to PeleLMeX plot file
   */
  void addLevelVelocityDataFromPlt(int a_lev, const std::string& a_velPltFile);

  /**
   * \brief Project the initial solution velocity field,
   * initializing the reaction term and providing a first
   * estimate of the time step size
   */
  void projectInitSolution();

  /**
   * \brief Iterate the advance function to provide an
   * initial pressure field.
   */
  void initialIterations();

  // initFromGridFile
  void InitFromGridFile(const amrex::Real time);

  // regridFromFile
  void regridFromGridFile(
    const int lbase, const amrex::Real time, const bool initial);

  /**
   * \brief Check the consistency of the run
   * parameters.
   */
  void checkRunParams();
  void checkSetupParams();

  //-----------------------------------------------------------------------------
  // REGRID / LOAD BALANCE

  /**
   * \brief Compute load balancing cost estimate on a given level
   * filling the PeleLM class LayoutData with default method
   * \param a_lev target level
   */
  void computeCosts(const int a_lev);

  /**
   * \brief Compute load balancing cost estimate on a given level
   * \param a_lev target level
   * \param a_costs LayoutData holding the cost for each box
   * \param a_costMethod cost method
   * \param a_ebWeights with EB, weight the ncell cost by box type
   * (m_loadBalanceEBWeights): true for the flow, false for the chemistry
   */
  void computeCosts(
    const int a_lev,
    amrex::LayoutData<amrex::Real>& a_costs,
    int a_costMethod,
    bool a_ebWeights);

  /**
   * \brief A load-balanced DistributionMapping of the boxes of \p a_costs,
   *        and whether it is better enough than theirs to use
   *
   * The IO rank builds it (\p a_method: SFC, Knapsack or RoundRobin) and
   * broadcasts it, and decides from the two efficiencies (mean cost per rank
   * over the largest) against load_balancing_efficiency_threshold. With no
   * cost on any box (chemistry function calls before the first step) it
   * keeps the current map.
   * \param a_costs LayoutData holding the cost for each box, on its current
   *        DistributionMapping
   * \param a_method load balancing method
   * \param a_dmap the balanced DistributionMapping, on every rank
   * \param a_what what is balanced, for the verbose output
   * \param a_verbose the verbosity above which the efficiencies are printed
   * \return whether to use \p a_dmap, on every rank
   */
  bool balancedDistributionMap(
    const amrex::LayoutData<amrex::Real>& a_costs,
    int a_method,
    amrex::DistributionMapping& a_dmap,
    const std::string& a_what,
    int a_verbose);

  /**
   * \brief The DistributionMapping \p a_method makes of the boxes of \p
   * a_costs, on every rank, and on the IO rank the efficiencies (mean cost
   * per rank over the largest) of the current and the new map
   */
  amrex::DistributionMapping makeBalancedDMap(
    const amrex::LayoutData<amrex::Real>& a_costs,
    int a_method,
    amrex::Real& a_currentEff,
    amrex::Real& a_newEff);

  /**
   * \brief Most boxes one rank takes in a knapsack balance of \p a_nboxes
   *        boxes: m_loadBalanceKSfactor times the mean, rounded, and at least
   *        the mean
   */
  [[nodiscard]] int knapsackMaxBoxes(amrex::Long a_nboxes) const;

  /**
   * \brief Distribution map for a BoxArray balanced with the flow load
   * balancing method, the boxes costed with a_costMethod
   * \param a_lev target level
   * \param a_ba BoxArray to distribute
   * \param a_costMethod cost method
   */
  amrex::DistributionMapping makeLoadBalancedDMap(
    const int a_lev, const amrex::BoxArray& a_ba, const int a_costMethod);

#ifdef AMREX_USE_EB
  /**
   * \brief EB cell flags of level \p a_lev on any BoxArray, straight from the
   * EB index space: the level need not exist yet
   */
  [[nodiscard]] amrex::FabArray<amrex::EBCellFlagFab> makeEBCellFlags(
    int a_lev,
    const amrex::BoxArray& a_ba,
    const amrex::DistributionMapping& a_dm,
    int a_ng) const;

  /**
   * \brief Drop the fully EB-covered boxes of the new grids of levels
   * a_lbase+1 to a_newFinest, to save memory. A box goes only if it stays
   * covered grown by m_nGrowState cells, and none of the next finer level's
   * grids needs it for nesting or for filling ghost cells, including across
   * a periodic boundary.
   * \param a_lbase finest level kept as is
   * \param a_newFinest new finest level
   * \param a_grids new grids, edited in place
   */
  void removeCoveredGrids(
    const int a_lbase,
    const int a_newFinest,
    amrex::Vector<amrex::BoxArray>& a_grids);
#endif

  /**
   * \brief Whether the cells of the MFIter's box, grown by a_ng, are all
   * EB-covered (never without EB). A face-centered box counts by the cells
   * it encloses.
   * \param a_ebref MultiFab built with the level's EB factory, on the
   * MFIter's BoxArray (any centering) and DistributionMapping
   * \param a_mfi iterator over a FabArray of that layout
   * \param a_ng ghost cells the kernel covers
   */
  [[nodiscard]] static bool isCoveredBox(
    const amrex::MultiFab& a_ebref,
    const amrex::MFIter& a_mfi,
    const amrex::IntVect& a_ng = amrex::IntVect(0));

  /**
   * \brief Per-box flags of a MultiFab's local boxes: is_covered[box_no] is
   * nonzero if that box is entirely EB-covered (see isCoveredBox), for
   * kernels to skip fully covered boxes. Index it with the box_no of a
   * MultiFab ParallelFor and capture it by value. The flags are cached per
   * layout and ghost width until the grids change. Without EB it is a
   * compile-time 0, so the kernels' checks fold away.
   * \param a_mf MultiFab the kernel runs over
   * \param a_ng ghost cells the kernel covers
   * \param a_ebref MultiFab giving the EB flags when a_mf has no EB
   * factory: same layout as a_mf
   */
  [[nodiscard]] CoveredBoxFlags coveredBoxes(
    const amrex::MultiFab& a_mf,
    const amrex::IntVect& a_ng,
    const amrex::MultiFab* a_ebref = nullptr);

  /**
   * \brief Drop the cached covered-box flags (on any grid change)
   */
  void clearCoveredBoxesCache()
  {
#ifdef AMREX_USE_EB
    m_coveredBoxesCache.clear();
#endif
  }

  /**
   * \brief Set the fully EB-covered boxes of a MultiFab (valid and ghost
   * cells) to a value, so that kernels may skip those boxes and leave it
   * there. No-op without EB.
   * \param a_mf MultiFab, built with the level's EB factory
   * \param a_val value
   */
  static void setCoveredBoxes(amrex::MultiFab& a_mf, amrex::Real a_val);

  /**
   * \brief Create/update the DMap used for chemistry on all levels
   */
  void loadBalanceChem();

  /**
   * \brief Create/update the DMap used for chemistry on a given level
   * \param a_lev level of interest
   */
  void loadBalanceChemLev(const int a_lev);

  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // NODAL PROJECTION

  /**
   * \brief Initial velocity projection. The pressure and
   * pressure gradient are reset to zero after the projection.
   * Sigma is 1/rho instead of dt/rho.
   */
  void initialProjection();

  /**
   * \brief Initial velocity projection considering zero
   * velocity divergence (no cell-centered RHS) to establish
   * the isostatic pressure when using gravity
   * Sigma is 1/rho instead of dt/rho.
   */
  void initialPressProjection();

  /**
   * \brief Advance function velocity projection.
   * \param is_init flag initial iteration calls
   * \param a_rhoTime time used to fill sigma
   * \param a_dt time time step size
   */
  void velocityProjection(
    const int is_init,
    const PeleLM::TimeStamp a_rhoTime,
    const amrex::Real a_dt);

  /**
   * \brief Actual nodal projection call function.
   * \param a_vel vector of velocity MultiFabs
   * \param a_sigma vector of variable coefficient
   * \param rhs_cc vector of cell-centered projection RHS (can be empty)
   * \param rhs_cc vector of node-centered projection RHS (can be empty)
   * \param increment_gp flag incremental projection (where vel is U^{np1*} -
   * U^{n}) \param scaling_factor used for constant coefficient projection
   */
  void doNodalProject(
    const amrex::Vector<amrex::MultiFab*>& a_vel,
    const amrex::Vector<amrex::MultiFab*>& a_sigma,
    const amrex::Vector<amrex::MultiFab*>& rhs_cc,
    const amrex::Vector<const amrex::MultiFab*>& rhs_nd,
    const int incremental,
    const amrex::Real scaling_factor);
#if AMREX_SPACEDIM == 2
  /**
   * \brief For 2D-RZ, scale multifab components by radius
   * including 1 ghost cell on Dirichlet BC
   * \param a_lev level index
   * \param a_mf  MultiFab to act upon
   */
  void scaleProj_RZ(const int a_lev, amrex::MultiFab& a_mf);

  /**
   * \brief For 2D-RZ, unscale multifab components by radius
   * \param a_lev level index
   * \param a_mf  MultiFab to act upon
   */
  void unscaleProj_RZ(const int a_lev, amrex::MultiFab& a_mf);
#endif
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // MAC PROJECTION

  /**
   * \brief Re-create the MAC projector (reset the std::unique_ptr)
   * if the circonstances require it
   */
  void resetMacProjector();

  /**
   * \brief Use Godunov to obtain face-centered velocities
   * from cell-centered ones
   * \param advData container for the face-centered velocity umac
   */
  void predictVelocity(const std::unique_ptr<AdvanceAdvData>& advData);

  /**
   * \brief Create MAC projection RHS by fillpatching divU
   *  between old and new time
   * \param advData container for mac_divu
   */
  void createMACRHS(const std::unique_ptr<AdvanceAdvData>& advData);

  /**
   * \brief Create MAC projection RHS by fillpatching divU
   *  between old and new time
   * \param a_sdcIter current SDC iteration index
   * \param a_time time stamp to access thermodynamic pressure
   * \param advData container for chi and incremented mac_divu
   */
  void addChiIncrement(
    const int a_sdcIter,
    const PeleLM::TimeStamp a_time,
    const std::unique_ptr<AdvanceAdvData>& advData);

  /**
   * \brief Perform MAC projection to obtained divergence constrained
   * face-centered (MAC) velocities
   * \param a_time time stamp to access the density used in the projection
   * \param advData container for the face-centered velocities umac
   * \param a_divu velocity divergence constraint (can be empty)
   * \param a_updateBeta false to keep the projector's coefficients from the
   * previous call (same density and dt)
   */
  void macProject(
    const PeleLM::TimeStamp a_time,
    const std::unique_ptr<AdvanceAdvData>& advData,
    const amrex::Vector<amrex::MultiFab*>& a_divu,
    const bool a_updateBeta = true);

  /**
   * \brief Fill the projected face velocities ghost faces, ensuring
   * that the ghost cell velocities are constrained by the ghost cell
   * divergence constraint
   * \param a_lev target level
   * \param a_nGrow number of ghost faces
   * \param crse_geom pointer to the geometry of the next coarser level
   * \param fine_geom pointer to the geometry of the current level
   * \param u_mac_crse face-centered umac of the next coarser level
   * \param u_mac_fine face-centered umac of the current level (those updated by
   * the function) \param divu pointer to the current level divU \param
   * crse_ratio refinement ratio with the next coarser level
   */
  void create_constrained_umac_grown(
    const int a_nGrow,
    const amrex::Geometry* crse_geom,
    const amrex::Geometry* fine_geom,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& u_mac_crse,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& u_mac_fine,
    const amrex::IntVect& crse_ratio);

  /**
   * \brief Setup the linear operator boundary condition for the
   * MAC projection in a given direction
   * \param a_side an AMReX orientation object
   */
  amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM>
  getMACProjectionBC(amrex::Orientation::Side a_side);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // DIFFUSION

  /**
   * \brief Compute the cell-centered viscosity on all levels
   * filling the specified container of Old or New LevelData
   * \param a_time either Old or New stamp
   */
  void calcViscosity(const PeleLM::TimeStamp a_time);
  //! Copy the viscosity calcDiffusivity stored in diff_cc into visc_cc
  //! (low-Mach only; saves a second transport evaluation)
  void setViscosityFromDiffusivity(const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute the face-centered turbulent viscosity on all levels
   * filling the specified container of Old or New LevelData
   * \param a_time either Old or New stamp
   */
  void calcTurbViscosity(const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute the cell-centereds diffusivity on all levels
   * filling the specified container of Old or New LevelData
   * \param a_time either Old or New stamp
   */
  void calcDiffusivity(const PeleLM::TimeStamp a_time);

  // get edge-centered diffusivity on a per level / per comp basis
  /**
   * \brief Compute face-averaged diffusivity (or else) from
   * cell-centered data, accounting for Dirichlet BCs, allowing
   * to call user-defined zero_visc() function and possibly adding
   * a turbulent contribution
   * \param lev target level
   * \param beta_comp first component to use in a_diff_cc MultiFab
   * \param ncomp number of components of the outgoing data
   * \param doZeroVisc zero_visc() call trigger
   * \param a_bcrec boundary conditions for the required components
   * \param a_diff_cc cell-centered data
   * \param a_turb LES turbulent coefficient to add
   */
  amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> getDiffusivity(
    const int lev,
    const int beta_comp,
    const int ncomp,
    const int doZeroVisc,
    const amrex::Vector<amrex::BCRec>& bcrec,
    const amrex::MultiFab& beta_cc,
    const TurbContrib a_turb = TurbContrib::None);

  /**
   * \brief Compute the explicit face-centered diffusion fluxes on all levels
   * for species and enthalpy (NUM_SPECIES+2 components) using Old or
   * New state/coefficient data from the LevelData container
   * \param a_time either Old or New stamp
   * \param a_fluxes outgoing fluxes container, the first NUM_SPECIES components
   * filled \param a_EBfluxes optional EB fluxes container \param a_wbarfluxes
   * optional Wbar fluxes container \param a_soretfluxes optional Soret fluxes
   * container
   */
  void computeDifferentialDiffusionFluxes(
    const PeleLM::TimeStamp a_time,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    const amrex::Vector<amrex::MultiFab*>& a_EBfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_wbarfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_soretfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_auxfluxes);

  /**
   * \brief Species boundary data for the diffusion operators with Soret and
   * isothermal domain walls: Y in the ghost cells, except on isothermal walls
   * where they hold the normal gradients that cancel the wall species fluxes
   * (inhomogeneous Neumann). Empty when there are no such walls.
   * \param a_time state time
   * \param a_soretfluxes Soret fluxes at a_time
   * \param a_wbarfluxes lagged Wbar fluxes, or empty to use the Wbar flux of
   *        the imposed gradients themselves (isothermalWallGradients)
   */
  amrex::Vector<amrex::MultiFab> isothermalSpeciesBoundary(
    const PeleLM::TimeStamp a_time,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_soretfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_wbarfluxes);

  /**
   * \brief Compute the explicit cell-centered diffusion term on all levels
   * by computing the divergence of the diffusion fluxes at Old or New time,
   * filling the proper container in diffData
   * \param a_time either Old or New stamp
   * \param diffData container for the returning diffusion terms
   * \param is_init initial computation flag
   */
  void computeDifferentialDiffusionTerms(
    const PeleLM::TimeStamp a_time,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    const int is_init = 0,
    const amrex::Real flux_tracking_factor = 0.0);

  /**
   * \brief Add the Wbar contribution to the face-centered species diffusion
   * fluxes on all levels optionally returning that contribution in a separate
   * container
   * \param a_fluxes diffusion fluxes to be updated
   * \param a_wbarfluxes optional container to return the Wbar contribution
   * \param a_spec species rhoYs state data on all levels
   * \param a_rho density state data on all levels
   * \param a_beta cell-centered species diffusivity on all levels
   */
  void addWbarTerm(
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_spfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_spwbarfluxes,
    amrex::Vector<amrex::MultiFab const*> const& a_spec,
    amrex::Vector<amrex::MultiFab const*> const& a_rho,
    amrex::Vector<amrex::MultiFab const*> const& a_beta,
    amrex::Vector<amrex::MultiFab const*> const& a_boundary);

  /**
   * \brief Add the Soret contribution to the face-centered species diffusion
   * fluxes on all levels optionally returning that contribution in a separate
   * container \param a_fluxes diffusion fluxes to be updated \param
   * a_soretfluxes optional container to return the Soret contribution \param
   * a_spec species rhoYs state data on all levels \param a_rho density state
   * data on all levels \param a_temp temperature state data on all levels
   * \param a_beta cell-centered species diffusivity on all levels
   */
  void addSoretTerm(
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_spfluxes,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_spsoretfluxes,
    amrex::Vector<amrex::MultiFab const*> const& a_temp,
    amrex::Vector<amrex::MultiFab const*> const& a_beta);

  /**
   * \brief Modify the species diffusion fluxes by computing a correction
   * velocity, ensuring they sum up to zero. \param a_fluxes diffusion fluxes to
   * be updated \param a_spec species rhoYs state data on all levels
   */
  template <typename EOSType>
  void adjustSpeciesFluxes(
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_spfluxes,
    amrex::Vector<amrex::MultiFab const*> const& a_spec);

  /**
   * \brief Compute the enthalpy flux due to species differential diffusion,
   * filling the NUM_SPECIES+1 component of a_fluxes
   * \param a_fluxes outgoing fluxes container, filled on the NUM_SPECIES+1
   * component \param a_temp temperature state data on all levels
   */
  void computeSpeciesEnthalpyFlux(
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    amrex::Vector<amrex::MultiFab const*> const& a_temp);

  /**
   * \brief Implicit diffusion solves
   * \param advData container for the external forcing of the linear solve
   * \param diffData container for the returning implicit diffusion term
   */
  void differentialDiffusionUpdate(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const std::unique_ptr<AdvanceDiffData>& diffData);

  /**
   * \brief Setup the implicit deltaT linear solve
   * \param a_rhs outgoing RHS for the linear solve
   * \param a_Tsave outgoing temporary container for temperature while solving
   * for deltaT \param a_rhoCp outgoing linear solve coefficient \param advData
   * container for external forcing used to build RHS \param diffData container
   * for diffusion forcing used to build RHS
   */
  void deltaTIter_prepare(
    const amrex::Vector<amrex::MultiFab*>& a_rhs,
    const amrex::Vector<amrex::MultiFab*>& a_Tsave,
    const amrex::Vector<amrex::MultiFab*>& a_rhoCp,
    const std::unique_ptr<AdvanceAdvData>& advData,
    const std::unique_ptr<AdvanceDiffData>& diffData);

  /**
   * \brief Restore state, update enthalpy and compute fluxes after deltaT
   * linear solve within the deltaT iteration scheme \param a_dtiter deltaT
   * iteration index \param a_fluxes diffusion fluxes, with updated Fourier and
   * differential species fluxes \param a_ebfluxes optional temperature fluxes
   * at the EB \param a_Tsave temporary container to restore state temperature
   * \param diffData container for diffusion forcing used to build RHS
   * \param a_deltaT_norm norm of deltaT residual
   */
  void deltaTIter_update(
    const int a_dtiter,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    const amrex::Vector<amrex::MultiFab*>& a_ebfluxes,
    const amrex::Vector<amrex::MultiFab const*>& a_Tsave,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    amrex::Real& a_deltaT_norm);

  /**
   * \brief Compute the viscous force term in the momentum equation using AMReX
   * TensorOp
   * \param a_time state time for velocity, density and viscosity, either Old or
   * New \param a_divtau outgoing divTau term \param use_density flag to scale
   * divTau by 1/rho \param scale prefactor of divTau, used to weight by num.
   * scheme property (e.g. 0.5 for Crank Nicholson)
   */
  //! Under mesh mapping, divide a Xi-space flux divergence by J so that it
  //! is in physical units (no-op without mapping).
  void unscaleMappedDivergence(
    const amrex::Vector<amrex::MultiFab*>& a_div, int a_comp, int a_ncomp);

  //! Under mesh mapping, scale face diffusivities by J/fac_i^2 so that a
  //! hand-assembled beta . grad_Xi flux is a Xi-space flux (no-op without
  //! mapping).
  void scaleFaceDiffusivityMapped(
    int a_lev, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& a_beta_ec);

  void computeDivTau(
    const PeleLM::TimeStamp a_time,
    const amrex::Vector<amrex::MultiFab*>& a_divtau,
    const int use_density,
    const amrex::Real scale = 1.0);

  /**
   * \brief Implicit diffusion of the of velocity field using AMReX
   * TensorOp. Always act on New time data and include Crank Nicholson factor
   */
  void diffuseVelocity();

  /**
   * \brief Return LinOpBC for the scalar diffusion operator
   * \param a_side AMReX orientation
   * \param a_bc BCRec for the scalar of interest
   */
  amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> getDiffusionLinOpBC(
    amrex::Orientation::Side a_side, const amrex::BCRec& a_bc);

  /**
   * \brief Return AMReX_SPACEDIM LinOpBC vector for the velocity tensor
   * operator \param a_side AMReX orientation \param a_bc BCRec for all the
   * velocity components
   */
  amrex::Vector<amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM>>
  getDiffusionTensorOpBC(
    const amrex::Orientation::Side a_side,
    const amrex::Vector<amrex::BCRec>& a_bc);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // REACTION

  /**
   * \brief Top-level reaction solve function, performing the chemistry
   * integration on all the AMR levels. \param advData container for Forcing,
   * the advection/diffusion component of the advance function in the SDC
   * context
   */
  void advanceChemistry(
    const std::unique_ptr<AdvanceAdvData>& advData, bool a_check_negY = true);

  /**
   * \brief Performing the chemistry integration on a given level, for a fixed
   * step length and relying on AmrCore BoxArray/DMap, not masking fine-covered
   * regions \param lev level of interest \param a_dt integration length \param
   * a_extForcing advection/diffusion forcing
   */
  void advanceChemistry(
    const int lev, const amrex::Real a_dt, amrex::MultiFab& a_extForcing);

  /**
   * \brief Performing the chemistry integration on a given level, for a fixed
   * step length and using the BoxArray/DMap masking fine-covered region and
   * specifically load balanced for reaction
   * \param lev level of interest
   * \param a_dt integration length
   * \param a_extForcing advection/diffusion forcing
   */
  void advanceChemistryBAChem(
    const int lev, const amrex::Real a_dt, amrex::MultiFab& a_extForcing);

  /**
   * \brief Top-level instantaneous reaction rate function, acting on all levels
   * \param a_I_R outgoing multi-level container inst. RR container
   * \param a_time state time used to compute RR, either Old or New
   */
  void computeInstantaneousReactionRate(
    const amrex::Vector<amrex::MultiFab*>& a_I_R,
    const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute instantaneous reaction rate on a given level
   * \param lev level of interest
   * \param a_time state time used to compute RR, either Old or New
   * \param a_I_R outgoing MultiFab for inst. RR container
   */
  void computeInstantaneousReactionRate(
    const int lev, const PeleLM::TimeStamp a_time, amrex::MultiFab* a_I_R);

  /**
   * \brief Compute the heat release rate on a given level, using the
   * LevelDataReact I_R data
   * \param lev level of interest
   * \param a_HR outgoing MultiFab
   */
  void getHeatRelease(const int lev, amrex::MultiFab* a_HR);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // Time step size

  /**
   * \brief Compute the time step across all levels and processes.
   * \param is_init flag to trigger init-only dt factors
   * \param a_time state time to work on, either Old or New
   */
  amrex::Real computeDt(const int is_init, const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute the CFL step size
   * \param a_time state time to work on, either Old or New
   */
  amrex::Real estConvectiveDt(const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute the divU step size
   * \param a_time state time to work on, either Old or New
   */
  amrex::Real estDivUDt(const PeleLM::TimeStamp a_time);
  void checkDt(const PeleLM::TimeStamp a_time, const amrex::Real a_dt);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // FORCES

  void getVelForces(
    const PeleLM::TimeStamp a_time,
    const amrex::Vector<amrex::MultiFab*>& a_divTau,
    const amrex::Vector<amrex::MultiFab*>& a_velForce,
    const int nGrowForce,
    const int add_gradP,
    const amrex::Real a_extRhoExplicit = 1.0);

  void getVelForces(
    const PeleLM::TimeStamp a_time,
    const int lev,
    amrex::MultiFab* a_divTau,
    amrex::MultiFab* a_velForce,
    const int add_gradP,
    const amrex::Real a_extRhoExplicit = 1.0);

  //! Add the spark power at the time of \p a_time (a point value: the
  //! scalar update takes 0.5 (S^n + S^{n+1}) with ext_sources_SDC).
  //! An energy input is a fixed power density; a temperature input heats at
  //! a fixed rate per unit mass, so its power density follows the density.
  //! The t^n call of a regular step (\p a_is_initIter == 0) also freezes the
  //! enthalpy rise of a temperature input and accumulates the
  //! deposited-energy diagnostic.
  void addSpark(const PeleLM::TimeStamp a_time, const int a_is_initIter = 0);

  //! Freeze the spark ramp widths and shorten \p a_dt so a step lands on
  //! each end of the linear power ramps.
  amrex::Real limitDtForSparks(amrex::Real a_dt);

  //! Spark \p n's ramp half-width: frozen, else from its inputs and \p a_dt.
  [[nodiscard]] amrex::Real sparkTau(int n, amrex::Real a_dt) const;

  //! Spark \p n's inputs that its run-time state is derived from.
  [[nodiscard]] amrex::Vector<amrex::Real> sparkInputs(int n) const;

  //! Spark state derived during the run (enthalpy rise, ramp half-width,
  //! start, deposited energy) in <checkpoint>/Sparks, so a restart during a
  //! spark keeps it; restored only if the spark's inputs are unchanged.
  void writeSparkCheckpoint(const std::string& a_dir) const;
  void readSparkCheckpoint(const std::string& a_dir);

  void addScalarVarianceSources(const PeleLM::TimeStamp a_time);

  //-----------------------------------------------------------------------------

#ifdef PELE_USE_SPRAY
  //-----------------------------------------------------------------------------
  // Sprays
  void setupVirtualParticles(const int level);
  void removeVirtualParticles(const int level);
  void setupGhostParticles(const int ngrow, const int level);
  void removeGhostParticles(const int level);
  amrex::Real SprayEstDt();
  void SprayMKD(const amrex::Real time, const amrex::Real dt);
  void
  SprayMKDLevel(const int level, const amrex::Real time, const amrex::Real dt);
  void SprayInjectRedist();
  void SprayPostRegrid();
  void SpraySetState(const amrex::Real& a_flow_dt);
  void SprayAddSource(const int level);
  static int num_spray_src;
  static bool do_spray_particles;
  static std::unique_ptr<SprayParticleContainer> SprayPC;
  static std::unique_ptr<SprayParticleContainer> VirtPC;
  static std::unique_ptr<SprayParticleContainer> GhostPC;
  // State used for spray interpolation
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_spraysource;
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_spraystate;
  //-----------------------------------------------------------------------------
#endif
#ifdef PELE_USE_SOOT
  //-----------------------------------------------------------------------------
  // Soot

  // SetSootIndx
  void setSootIndx();

  // CleanupSootModel
  void cleanupSootModel();

  // AddSootDerivePlotVars
  // void addSootDerivePlotVars(PeleLMDeriveList& derive_lst);

  // Compute the soot source terms
  void computeSootSource(
    const PeleLM::TimeStamp a_timestamp, const amrex::Real a_dt);

  // Clip soot moments
  void clipSootMoments();

  //-----------------------------------------------------------------------------
#endif

#ifdef PELE_USE_RADIATION
  // Initialize the radiation module
  void RadInit();

  // Compute the radiation source term
  void computeRadSource(const PeleLM::TimeStamp a_timestamp);
#endif

  //-----------------------------------------------------------------------------
  // External Sources
  bool m_user_defined_ext_sources;
  bool m_plot_extSource;
  bool m_ext_sources_SDC;
  bool m_ext_rho_implicit = false;
  bool m_add_variance_sources;
  void getExternalSources(
    const int is_initIter,
    const PeleLM::TimeStamp a_timestamp_old,
    const PeleLM::TimeStamp a_timestamp_new,
    const std::unique_ptr<AdvanceDiffData>& diffData);

  bool addFrozenExternalSources(
    const int is_initIter, const PeleLM::TimeStamp a_timestamp);

  // External sources at t^0 into m_extSource, for the initial divU
  void calcInitDivU(amrex::Real a_dt);
  void addUserExternalSources(
    const PeleLM::TimeStamp a_timestamp_eval,
    const PeleLM::TimeStamp a_timestamp_new,
    const amrex::Real a_dt);

  void assembleExternalSources(
    const int is_initIter,
    const PeleLM::TimeStamp a_timestamp_eval,
    const PeleLM::TimeStamp a_timestamp_new,
    const amrex::Vector<amrex::MultiFab>* a_frozen);

  void
  updateExternalSourcesSDC(const std::unique_ptr<AdvanceDiffData>& diffData);

  //-----------------------------------------------------------------------------
  // EOS

  /**
   * \brief Compute thermodynamic pressure (RhoRT) from state on all levels
   * \param a_time state time to work on, either Old or New
   */
  void setThermoPress(const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute thermodynamic pressure (RhoRT) from state on a single level
   * \param lev level of interest
   * \param a_time state time to work on, either Old or New
   */
  void setThermoPress(const int lev, const PeleLM::TimeStamp a_time);

  /**
   * \brief Enforce rho = \sum rhoYs on a given level
   * \param lev level of interest
   * \param a_time state time to work on, either Old or New
   */
  void setRhoToSumRhoY(const int lev, const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute temperature from rhoY and rhoH on all levels
   * \param a_time state time to work on, either Old or New
   */
  void setTemperature(const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute temperature from rhoY and rhoH on a given level
   * \param lev level of interest
   * \param a_time state time to work on, either Old or New
   */
  void setTemperature(const int lev, const PeleLM::TimeStamp a_time);

  /**
   * \brief Compute the divergence constraint from reaction/diffusion
   * terms
   * \param is_init flag for init-only checks
   * \param computeDiff flag to trigger computing the diffusion terms or
   * using the one already precompute and available in diffData
   * \param a_time state time to work with
   * \param diffData container for the diffusion terms
   * \param a_extSrc external sources at a_time (extRhoY, extRhoH used)
   */
  void calcDivU(
    const int is_init,
    const int computeDiff,
    const int do_avgDown,
    const PeleLM::TimeStamp a_time,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    const amrex::Vector<const amrex::MultiFab*>& a_extSrc);

  /**
   * \brief Compute the pressure drift term using RhoRT and
   * state data at a_time, acting on all levels
   * \param a_time state time to work on, either Old or New
   * \param a_dPdt outgoing container
   */
  void calc_dPdt(
    const PeleLM::TimeStamp a_time,
    const amrex::Vector<amrex::MultiFab*>& a_dPdt);

  /**
   * \brief Compute the pressure drift term using RhoRT and
   * state data at a_time on a given level
   * \param lev level of interest
   * \param a_time state time to work on, either Old or New
   * \param a_dPdt outgoing container
   */
  void calc_dPdt(
    const int lev, const PeleLM::TimeStamp a_time, amrex::MultiFab* a_dPdt);

  /**
   * \brief For the closed chamber algorithm, compute averaged
   * mac_divU and theta, advance the spatially averaged thermodynamic
   * pressure, and turn mac_divu into S - theta dp0/dt (ghost cells too),
   * which the MAC projection and the scalar prediction then both use.
   * \param advData container including mac_divu
   */
  void adjustPandDivU(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const PeleLM::TimeStamp a_time);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // I/O
  void WritePlotFile();
  bool writePlotNow() const;
  bool checkMessage(const std::string& a_action) const;
  void WriteCheckPointFile();
  void ReadCheckPointFile();
  bool writeCheckNow() const;
  void WriteJobInfo(const std::string& path) const;
  void WriteHeader(const std::string& name, const bool is_checkpoint) const;
  void WriteDebugPlotFile(
    const amrex::Vector<const amrex::MultiFab*>& a_MF,
    const std::string& pltname);
  void WriteMLMGResidual(
    amrex::MLMG& a_mlmg,
    const amrex::Vector<amrex::MultiFab*>& a_sol,
    const amrex::Vector<const amrex::MultiFab*>& a_rhs,
    const std::string& a_solver_name,
    int a_step);
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // Diagnostics
  void createDiagnostics();
  void updateDiagnostics();
  void doDiagnostics();

  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // Temporal
  void massBalance();
  void speciesBalance();
  void speciesBalancePatch();
  void initBPatches(
    const amrex::Geometry& a_geom,
    pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
      eosparms_h,
    const pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>*
      eosparms_d);

  void rhoHBalance();
  void initTemporals(const PeleLM::TimeStamp a_time = AmrOldTime);
  void writeTemporals();
  void addMassFluxes(
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::Geometry& a_geom);
  void addRhoHFluxes(
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::Geometry& a_geom,
    const amrex::Real& a_factor = 1.0,
    const int a_nComp = 1);
#ifdef AMREX_USE_EB
  void addRhoHFluxesEB(
    const amrex::Vector<amrex::MultiFab*>& a_EBfluxes,
    const amrex::Real& a_factor = 1.0);
#endif
  void addRhoYFluxes(
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::Geometry& a_geom,
    const amrex::Real& a_factor = 1.0);
  void addRhoYFluxesPatch(
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::Geometry& a_geom,
    const amrex::Real& a_factor = 1.0);
  void openTempFile();
  void closeTempFile();
  bool doTemporalsNow() const;
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // BOUNDARY CONDITIONS / FILLPATCH
  amrex::InterpBase*
  getInterpolator(const int a_method = 1, const int a_crse_level = -1) const;

  // Interpolation method for regrid (default to cell cons interp)
  int m_regrid_interp_method = 1;

  // Convert PhysBC into field BCs
  void setBoundaryConditions();

  // FillPatch the entire class state
  void fillPatchState(const PeleLM::TimeStamp a_time);
  void fillPatchState(const int lev, const PeleLM::TimeStamp a_time);

  // FillPatch the various state components
  void fillPatchDensity(const PeleLM::TimeStamp a_time);
  void fillPatchSpecies(const PeleLM::TimeStamp a_time);
  void fillPatchTemp(const PeleLM::TimeStamp a_time);
  void fillPatchAux(const PeleLM::TimeStamp a_time);

#ifdef PELE_USE_PLASMA
  void fillPatchPhiV(const PeleLM::TimeStamp a_time);
#endif

  // FillPatch and return a MF
  std::unique_ptr<amrex::MultiFab>
  fillPatchState(const int lev, const amrex::Real a_time, const int nGrow);
  std::unique_ptr<amrex::MultiFab>
  fillPatchReact(const int lev, const amrex::Real a_time, const int nGrow);

  // FillPatch state components
  void fillpatch_state(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_state,
    const int nGhost);
  void fillpatch_density(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_density,
    const int rho_comp,
    const int nGhost);
  void fillpatch_species(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_species,
    const int rhoY_comp,
    const int nGhost);
  void fillpatch_temp(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_temp,
    const int temp_comp,
    const int nGhost);
  void fillpatch_aux(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_aux,
    const int nGhost);
  void fillpatch_divu(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_divu,
    const int nGhost);
  void fillpatch_gradp(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_gp,
    const int nGhost);
  void fillpatch_reaction(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_I_R,
    const int nGhost);
  void fillpatch_forces(
    const amrex::Real a_time,
    amrex::Vector<amrex::MultiFab*> const& a_force,
    const int nGrowForce);
  //! Ghost cells only of a divergence-like vector of MultiFabs: periodic
  //! and coarse/fine fill from the vector itself, divu BCs at domain faces.
  void fillpatch_divu_ghosts(
    amrex::Vector<amrex::MultiFab*> const& a_divu, const int nGhost);
  void fillpatch_chemFunctCall(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_fctC,
    const int nGhost);
#ifdef PELE_USE_PLASMA
  void fillpatch_phiV(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_phiV,
    const int phiV_comp,
    const int nGhost);
  void fillPatchExtrap(
    const amrex::Real a_time,
    amrex::Vector<amrex::MultiFab*> const& a_MF,
    const int a_nGrow);
  void fillPatchNLnE(
    const amrex::Real a_time,
    amrex::Vector<amrex::MultiFab*> const& a_nE,
    const int a_nGrow);
  void fillPatchNLphiV(
    const amrex::Real a_time,
    amrex::Vector<amrex::MultiFab*> const& a_phiV,
    const int a_nGrow);
#endif

  // FillCoarsePatch state components
  void fillcoarsepatch_state(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_state,
    const int nGhost);
  void fillcoarsepatch_aux(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_aux,
    const int nGhost);
  void fillcoarsepatch_divu(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_divu,
    const int nGhost);
  void fillcoarsepatch_gradp(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_gp,
    const int nGhost);
  void fillcoarsepatch_reaction(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_I_R,
    const int nGhost);
  void fillcoarsepatch_chemFunctCall(
    const int lev,
    const amrex::Real a_time,
    amrex::MultiFab& a_fctC,
    const int nGhost);

  // Fill physical boundaries
  void setInflowBoundaryVel(
    amrex::MultiFab& a_vel, const int lev, const PeleLM::TimeStamp a_time);

  void fillTurbInflow(
    amrex::MultiFab& a_vel,
    const int vel_comp,
    const int lev,
    const amrex::Real a_time);

  // With active inflow control, march through the turb data with the
  // time-integrated controlled velocity (see fillTurbInflow)
  void updateTurbConvectedDistance(const amrex::Real a_time);

  // State inflow: map the scalar fields of the turbinflow files (temp,
  // Y(<species>)) to the faces they feed (applyStateInflow, BCfill.H)
  void initStateInflow();

  // What the ext_dir fill functors need for the state inflow at a_time (empty
  // without it). Sets the convected distance the samplers are taken at: call
  // it right before the fill, at the same time.
  StateInflowData prepareStateInflow(const amrex::Real a_time);

  // Inject synthetic turbulence into one inflow-adjacent ghost box. Wraps
  // the PelePhysics call so that the mesh-mapping case, which must supply
  // the injection face's physical cell-centre coordinates rather than let
  // TurbInflow derive them from the (Xi-space) Geometry, is handled in one
  // place.
  void addTurbInflowToBox(
    const amrex::Box& a_bx,
    amrex::FArrayBox& a_data,
    const int lev,
    const int dir,
    const amrex::Orientation::Side& a_side,
    const amrex::Real a_time);

  // Report the ratio of the level-0 grid's physical spacing on each inflow
  // face to the turbulence file's transverse spacing. Informational only;
  // called from checkSetupParams().
  void reportTurbInflowMaps();
  void reportTurbInflowResolution();

  void fillFromRecyclingPlane(amrex::MultiFab& a_vel, int vel_comp, int lev);

  // Full-mode mass-flux control: rescale the injection buffer's normal
  // velocity so the injected volumetric flow matches the bcnormal target.
  // Called from updateRecyclingPlaneSnapshot after the buffer is populated.
  void applyRecyclingFluxControl();
  // Volumetric flow of the bcnormal inflow profile through the inlet face
  // on the given side of m_inlet_plane_dir, integrated over the inlet-face
  // fluid footprint (recycling preload and synthetic turbulence disabled,
  // so this is the problem's target mean inflow).
  amrex::Real computeRecyclingTargetFlow(amrex::Orientation::Side a_side);
  // Area-weighted integral of component a_comp over a (possibly shifted)
  // copy of the level-0 recycling slab, restricted to a_mask (0/1; may be
  // null). a_mask_shift maps a_slab's cell indices onto the mask's:
  // mask_iv = slab_iv - a_mask_shift.
  amrex::Real slabVolumeFlux(
    const amrex::MultiFab& a_slab,
    int a_comp,
    const amrex::iMultiFab* a_mask,
    const amrex::IntVect& a_mask_shift);

  // (Re)build per-level thin-slab storage for the recycling plane.
  void buildRecyclingPlaneStorage();
  // Sample state at the recycling plane, update running mean and store the
  // current fluctuation. Should be called once per coarse step after the new
  // velocity is available.
  void updateRecyclingPlaneSnapshot();
  // Cell-centered index of the recycling plane on level `lev`.
  int computeRecyclingSrcIndex(int lev) const;
  // Piecewise-constant interpolation of a coarser-level recycling slab onto
  // this level's slab layout (used for both the velocity snapshot and for
  // seeding the running mean on newly created levels).
  void interpRecyclingSlabFromCoarse(
    amrex::MultiFab& a_fine, const amrex::MultiFab& a_crse, int lev);
  // If dt>=m_inlet_plane_avg_window, the injected fluctions will be
  // approximately zero, warn user every step this happens
  bool m_warned_clipped_recycle_avg_window_this_step;

  // Average down operations
  void averageDownState(const PeleLM::TimeStamp a_time);
  void averageDownScalars(const PeleLM::TimeStamp a_time);
  void averageDownVelocity(const PeleLM::TimeStamp a_time);
  //! detJ-weighted (volume-conservative) restriction of the conserved
  //! density block [DENSITY..RHOH] (rho, rhoY, rhoH) under mesh mapping.
  //! Derived TEMP/RHORT are not touched; recompute via setTemperature /
  //! setThermoPress afterward.
  void averageDownConservedDensities(const PeleLM::TimeStamp a_time);
  void averageDownAux(const PeleLM::TimeStamp a_time);
  void averageDown(
    const PeleLM::TimeStamp a_time, const int state_comp, const int ncomp);
  void averageDownReaction();
#ifdef PELE_USE_PLASMA
  void averageDownnE(const PeleLM::TimeStamp a_time);
  void averageDownPhiV(const PeleLM::TimeStamp a_time);
#endif
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // UTILS

  template <class K>
  void parseUserKey(
    amrex::ParmParse& a_pp,
    const std::string& a_search_key,
    const K& keyT,
    int& key,
    int keyIndex = -1)
  {
    std::string userkey = "default";
    if (keyIndex < 0) {
      a_pp.query(a_search_key, userkey);
    } else {
      int search_key_size = a_pp.countval(a_search_key);
      if (search_key_size > 0) {
        AMREX_ASSERT(keyIndex < search_key_size);
        amrex::Vector<std::string> userkeyVec(search_key_size);
        a_pp.getarr(a_search_key, userkeyVec, keyIndex, 1);
        userkey = userkeyVec[keyIndex];
      }
    }
    std::transform(userkey.begin(), userkey.end(), userkey.begin(), ::tolower);
    if (
      std::find(
        std::begin(keyT.searchKey), std::end(keyT.searchKey), a_search_key) ==
      std::end(keyT.searchKey)) {
      std::string errmsg = "Improper use of parseUserKey: search_key "
                           "incompatible with provided userKey. \n";
      errmsg += "The valid search keys are:\n";
      for (const auto& validKey : keyT.searchKey) {
        errmsg += " - " + validKey + " \n";
      }
      amrex::Abort(errmsg);
    }

    if (keyT.str2int.count(userkey) == 0) {
      std::string errmsg =
        "Invalid key for search_key " + a_search_key + ". \n";
      errmsg += "Valid keys are:\n";
      for (const auto& valid_pair : keyT.str2int) {
        if (valid_pair.first != "default") {
          errmsg += " - " + valid_pair.first + " \n";
        }
      }
      amrex::Abort(errmsg);
    }

    key = keyT.str2int.at(userkey);
  }

  // flux divergence
  void fluxDivergence(
    const amrex::Vector<amrex::MultiFab*>& a_divergence,
    const int div_comp,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    const int flux_comp,
    const int ncomp,
    const int intensiveFluxes,
    const amrex::Real scale);

  void fluxDivergence(
    const amrex::Vector<amrex::MultiFab*>& a_divergence,
    const int div_comp,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    const int flux_comp,
    const amrex::Vector<amrex::MultiFab*>& a_EBfluxes,
    const int ebflux_comp,
    const int ncomp,
    const int intensiveFluxes,
    const amrex::Real scale);

  void fluxDivergenceRD(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const int state_comp,
    const amrex::Vector<amrex::MultiFab*>& a_divergence,
    const int div_comp,
    const amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_fluxes,
    const int flux_comp,
    const amrex::Vector<amrex::MultiFab*>& a_EBfluxes,
    const int ebflux_comp,
    const int ncomp,
    const int intensiveFluxes,
    const amrex::BCRec* state_bc_d,
    const amrex::Real& scale,
    const amrex::Real& a_dt);

  void advFluxDivergence(
    const int a_lev,
    amrex::MultiFab& a_divergence,
    const int div_comp,
    amrex::MultiFab& a_divu,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const int flux_comp,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_faceState,
    const int face_comp,
    const int ncomp,
    int const* l_conserv_d,
    const amrex::Geometry& a_geom,
    const amrex::Real scale,
    const bool fluxes_are_area_weighted) const;

#ifdef AMREX_USE_EB
  void advFluxDivergence(
    const int a_lev,
    amrex::MultiFab& a_divergence,
    const int div_comp,
    amrex::MultiFab& a_divu,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const int flux_comp,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_faceState,
    const int face_comp,
    const amrex::MultiFab* a_EBvelocity,
    const amrex::MultiFab* a_EBvalue,
    const int ncomp,
    int const* l_conserv_d,
    const amrex::Geometry& a_geom,
    const amrex::Real scale,
    const bool fluxes_are_area_weighted) const;
#endif

  void extFluxDivergenceLevel(
    const int lev,
    amrex::MultiFab& a_divergence,
    const int div_comp,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const int flux_comp,
    const int ncomp,
    const amrex::Real scale);

  void intFluxDivergenceLevel(
    const int lev,
    amrex::MultiFab& a_divergence,
    const int div_comp,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const int flux_comp,
    const int ncomp,
    const amrex::Real scale);

  void intFluxDivergenceLevelEB(
    const int lev,
    amrex::MultiFab& a_divergence,
    const int div_comp,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const int flux_comp,
    const amrex::MultiFab* a_EBfluxes,
    const int ebflux_comp,
    const int ncomp,
    const amrex::Real scale);

  void floorSpecies(const PeleLM::TimeStamp a_time);

  amrex::Real MLNorm0(const amrex::Vector<const amrex::MultiFab*>& a_MF);
  amrex::Vector<amrex::Real> MLNorm0(
    const amrex::Vector<const amrex::MultiFab*>& a_MF,
    const int startcomp,
    const int ncomp);

  //! Physical-volume integral of component \p comp of a composite
  //! cell-centered field over uncovered cells (weight m_cellVol).
  amrex::Real
  MFSum(const amrex::Vector<const amrex::MultiFab*>& a_MF, const int comp);
  //! Closed-chamber projection compatibility: with all-Neumann/periodic
  //! BCs the projector needs F_bdry(U) + sign*sum(rhs dV) = 0, dV being
  //! the measure it integrates against (geometry volume x EB vfrac, or the
  //! Cartesian dx product when the RHS already carries r from
  //! scaleProj_RZ).  Prints at verbose >= 2; aborts above
  //! peleLM.debug_compatibility_tol with peleLM.debug_check_compatibility.
  void checkProjectionCompatibility(
    const std::string& a_who,
    const amrex::Vector<const amrex::MultiFab*>& a_rhs,
    const amrex::Real a_bdry_flux,
    const amrex::Real a_rhs_sign,
    const bool a_rhs_is_rz_scaled);
  //! Diagnostic (peleLM.debug_divu_mismatch): min and max of
  //! (a_divu - div(a_umac)) over regular, uncovered cells of level a_lev.
  //! Skipped under mesh mapping and RZ.  No effect on the solution.
  void checkMACDivuMismatch(
    const int a_lev,
    const std::string& a_who,
    const amrex::MultiFab& a_divu,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_umac);
  //! The nodal-projection form of the check (sealed domains only).
  void checkNodalCompatibility(
    const std::string& a_who,
    const amrex::Vector<const amrex::MultiFab*>& a_rhs);
  //! Diagnostic active: closed chamber and (verbose >= 2 or debug flag).
  [[nodiscard]] bool compatibilityCheckEnabled() const noexcept
  {
    return (m_closed_chamber != 0) &&
           ((m_verbose >= 2) || (m_debug_check_compatibility != 0));
  }
  //! True if any non-periodic domain face is an inflow or outflow.
  [[nodiscard]] bool domainHasOpenFace() const;
  //! Composite net outward boundary flux of a face velocity (geometry face
  //! areas x EB area fractions; coarse faces under a finer level skipped).
  amrex::Real domainFaceFlux(
    const amrex::Vector<amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_umac);
  //! Composite net outward volume flux through the embedded boundary from
  //! the EB inflow velocity at \p a_time (zero without peleLM.EBinflow).
  //! Same cut-cell formula as AMReX's EB divergence, so it balances the
  //! projector's own EB term exactly.
  amrex::Real ebInflowFlux(const PeleLM::TimeStamp a_time);
  //! (Re)build m_cellVol on level \p lev (after its metrics are defined).
  void defineCellVolume(
    const int lev,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm,
    const amrex::FabFactory<amrex::FArrayBox>& factory);
  static amrex::Real MFmax(
    const amrex::MultiFab* a_MF,
    const amrex::iMultiFab& a_mask,
    const int comp);
  static amrex::Real MFmin(
    const amrex::MultiFab* a_MF,
    const amrex::iMultiFab& a_mask,
    const int comp);

  amrex::Vector<amrex::Real> MLmax(
    const amrex::Vector<const amrex::MultiFab*>& a_MF,
    const int scomp,
    const int ncomp);

  amrex::Vector<amrex::Real> MLmin(
    const amrex::Vector<const amrex::MultiFab*>& a_MF,
    const int scomp,
    const int ncomp);

  void resetCoveredMask();

  // Active control
  void initActiveControl();
  void activeControl(const int is_restart);
  void loadActiveControlHistory();
  void getActiveControlLowT(amrex::Real& a_coft);

  // Derived variable evaluation. a_state optionally supplies an already
  // filled state (m_nGrowState ghosts) so several derives can share one
  // fillpatch.
  std::unique_ptr<amrex::MultiFab> derive(
    const std::string& a_name,
    const amrex::Real a_time,
    const int lev,
    const int nGrow,
    const amrex::MultiFab* a_state = nullptr);
  std::unique_ptr<amrex::MultiFab> deriveComp(
    const std::string& a_name,
    const amrex::Real a_time,
    const int lev,
    const int nGrow);

  // Evaluate function
  void MLevaluate(
    const amrex::Vector<amrex::MultiFab*>& a_MFVec,
    const int a_comp,
    int& nComp,
    const std::string& a_var);

  void
  evaluateChemExtForces(const amrex::Vector<amrex::MultiFab*>& a_chemForces);
  void
  evaluateAdvectionTerms(const amrex::Vector<amrex::MultiFab*>& a_advTerms);

  // Lightweight descriptors access
  bool isStateVariable(std::string_view a_name);
  bool isReactVariable(std::string_view a_name);
  int stateVariableIndex(std::string_view a_name);
  int reactVariableIndex(std::string_view a_name);
  std::string stateVariableName(int a_index);

  // Typical values
  void setTypicalValues(const PeleLM::TimeStamp a_time, const int is_init = 0);
  void updateTypicalValuesChem();

  void checkMemory(const std::string& a_message) const;

  // Mixture fraction & Progress variable
  void initMixtureFraction();
  static void parseComposition(
    const amrex::Vector<std::string>& compositionIn,
    const std::string& compositionType,
    amrex::Real* massFrac);
  static void parseVars(
    const amrex::Vector<std::string>& a_varsNames,
    const amrex::Vector<std::string>& a_stringIn,
    amrex::Vector<amrex::Real>& a_rVars);
  void initProgressVariable();
  //-----------------------------------------------------------------------------

#ifdef AMREX_USE_EB
  //-----------------------------------------------------------------------------
  // EB

  void makeEBGeometry();

  int getRestartEBMaxLevel() const;

  void initialRedistribution();

  void initCoveredState();
  void setCoveredState(const PeleLM::TimeStamp a_time);
  void setCoveredState(const int lev, const PeleLM::TimeStamp a_time);

  void redistributeAofS(
    const int a_lev,
    amrex::Real a_dt,
    amrex::MultiFab& a_tmpDiv,
    const int div_comp,
    amrex::MultiFab& a_AofS,
    const int aofs_comp,
    amrex::MultiFab& a_state,
    const int state_comp,
    const int ncomp,
    const amrex::BCRec* d_bc,
    const amrex::Geometry& a_geom) const;

  void redistributeDiff(
    const int a_lev,
    const amrex::Real a_dt,
    amrex::MultiFab& a_tmpDiv,
    const int div_comp,
    amrex::MultiFab& a_diff,
    const int diff_comp,
    const amrex::MultiFab& a_state,
    const int state_comp,
    const int ncomp,
    const amrex::BCRec* d_bc,
    const amrex::Geometry& a_geom) const;

  void getCoveredIMask(const int a_lev, amrex::iMultiFab& a_imask) const;

  void getEBDistance(const int a_lev, amrex::MultiFab& a_signDistLev);

  void extendSignedDistance(
    amrex::MultiFab* a_signDist, const amrex::Real a_extendFactor);

  void getEBState(
    const int a_lev,
    const PeleLM::TimeStamp a_time,
    amrex::MultiFab& a_EBstate,
    const int stateComp,
    const int nComp);

  amrex::Vector<std::unique_ptr<amrex::MultiFab>> getEBState(
    const int first_comp, const int ncomp, const PeleLM::TimeStamp a_time);

  std::unique_ptr<amrex::MultiFab> getEBState(
    const int a_lev,
    const int first_comp,
    const int ncomp,
    const PeleLM::TimeStamp a_time);

  amrex::FArrayBox getEBState(
    const amrex::MFIter& a_mfi,
    const int a_lev,
    const int first_comp,
    const int ncomp,
    const PeleLM::TimeStamp a_time);

  void getEBDiff(
    const int a_lev,
    const TimeStamp a_time,
    amrex::MultiFab& a_EBDiff,
    const int diffComp);

  // static_cast factory into ebfactory
  amrex::EBFArrayBoxFactory const& EBFactory(const int lev) const noexcept
  {
    return static_cast<amrex::EBFArrayBoxFactory const&>(*m_factory[lev]);
  }

  void correct_vel_small_cells(
    amrex::Vector<amrex::MultiFab*> const& a_vel,
    amrex::Vector<amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>> const&
      a_umac);

  void checkEBInflowFunctions();
#endif

  //-----------------------------------------------------------------------------
  // ADVANCE

  void advanceSetup();

  void oneSDC(
    const int sdcIter,
    const std::unique_ptr<AdvanceAdvData>& advData,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    const int is_initIter = 0);

  bool checkForNaNs();
  void copyTransportOldToNew();
  void copyStateNewToOld(const int nGhost = 0);
  void copyPressNewToOld();
  void copyStateOldToNew(const int nGhost = 0);
  void copyDiffusionOldToNew(const std::unique_ptr<AdvanceDiffData>& diffData);

  void computeVelocityAdvTerm(const std::unique_ptr<AdvanceAdvData>& advData);
  void updateVelocity(const std::unique_ptr<AdvanceAdvData>& advData);

  /**
   * \brief Face velocities for the Godunov extrapolation on level a_lev.
   * Without mesh mapping this is advData->umac[a_lev]. Under mesh mapping
   * umac holds J.u~ after the MAC projection (see macProject); the
   * extrapolation in Xi needs the Xi-velocity u~ = umac / J_fc, which is
   * built in a_scratch and returned instead.
   */
  amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> getExtrapUmac(
    int a_lev,
    const std::unique_ptr<AdvanceAdvData>& advData,
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& a_scratch);

  /**
   * \brief Under mesh mapping, multiply advective fluxes computed with the
   * Xi-velocity u~ by J_fc so that their Xi divergence is J.(physical
   * divergence), consistent with the J.divU used in advFluxDivergence.
   * No-op without mapping.
   */
  void scaleMappedAdvFluxes(
    int a_lev,
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& a_fluxes,
    int a_comp,
    int a_ncomp);

  void getScalarAdvForce(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const std::unique_ptr<AdvanceDiffData>& diffData);
  void computeScalarAdvTerms(const std::unique_ptr<AdvanceAdvData>& advData);
  void computePassiveAdvTerms(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const int state_comp,
    const int ncomp);
  void updateDensity(const std::unique_ptr<AdvanceAdvData>& advData);
  void updateScalarComp(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const int state_comp,
    const int ncomp);

  void getScalarDiffForce(
    const std::unique_ptr<AdvanceAdvData>& advData,
    const std::unique_ptr<AdvanceDiffData>& diffData);

  void getScalarReactForce(const std::unique_ptr<AdvanceAdvData>& advData);
  //-----------------------------------------------------------------------------

#ifdef PELE_USE_PLASMA
#include <PeleLMeX_EF.H>
  //-----------------------------------------------------------------------------
  // PLASMA

  void poissonSolveEF(const PeleLM::TimeStamp a_time);

  void calcEFTransport(const PeleLM::TimeStamp a_time);

  void initializeElectronNeutral();
  void initializeElectronFromMassFraction();

  void implicitNonLinearSolve(
    const int sdcIter,
    const amrex::Real a_dt,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    const std::unique_ptr<AdvanceAdvData>& advData);
  void computeBGcharge(
    const amrex::Real a_time,
    const std::unique_ptr<AdvanceDiffData>& diffData,
    const std::unique_ptr<AdvanceAdvData>& advData);

  // Unscaled, fill-patched nE of a non-linear state
  amrex::Vector<amrex::MultiFab>
  unscaledNLnE(const amrex::Vector<amrex::MultiFab*>& a_nlstate);

  void nonLinearResidual(
    const amrex::Real a_dt,
    const amrex::Vector<amrex::MultiFab*>& a_nlstate,
    const amrex::Vector<amrex::MultiFab*>& a_nlresid,
    const int updateScaling,
    const int updatePrecond);

  void getAdvectionTerm(
    const amrex::Vector<const amrex::MultiFab*>& a_nE,
    const amrex::Vector<amrex::MultiFab*>& a_advTerm,
    const amrex::Vector<amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>>&
      a_gPhiVCur);

  void getAdvectionFluxes(
    const int lev,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::MultiFab& a_nE,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_ueff,
    amrex::BCRec bcrec);

  void getAdvectionFluxesMOL(
    const int lev,
    const amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& a_fluxes,
    const amrex::MultiFab& a_nE,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& a_ueff,
    amrex::BCRec bcrec);

  void ionDriftVelocity(const std::unique_ptr<AdvanceAdvData>& advData);
  void ionDriftAddUmac(
    const int lev, const std::unique_ptr<AdvanceAdvData>& advData);

  void computeInstantaneousReactionRateEF(
    const int lev, const PeleLM::TimeStamp a_time, amrex::MultiFab* a_I_R);

  amrex::BCRec
  hackBCChargedParticle(const amrex::Real zk, const amrex::BCRec& bc_in);

  amrex::Real estEFIonsDt(const PeleLM::TimeStamp a_time);

  void addLorentzVelForces(
    const int lev,
    const amrex::Box& bx,
    const amrex::Real a_time,
    amrex::Array4<amrex::Real> const& force,
    amrex::Array4<const amrex::Real> const& rhoY,
    amrex::Array4<const amrex::Real> const& phiV,
    amrex::Array4<const amrex::Real> const& nE);

  // Masked dot product of the non-linear solve vectors (all components, cells
  // covered by a finer level excluded), and its square root
  amrex::Real nlSolveDot(
    const amrex::Vector<const amrex::MultiFab*>& a_MF1,
    const amrex::Vector<const amrex::MultiFab*>& a_MF2) const;
  amrex::Real
  nlSolveNorm(const amrex::Vector<const amrex::MultiFab*>& a_MF) const;

  int testExitNewton(
    const int newtonIter,
    const amrex::Real max_res,
    const amrex::Real norm_newtonDir,
    const bool lineSearchFailed);

  // nlState += a_alpha * a_update, then average down
  void updateNLState(
    const amrex::Vector<amrex::MultiFab*>& a_update, amrex::Real a_alpha = 1.0);

  void incrementElectronForcing(
    const int a_sstep, const std::unique_ptr<AdvanceAdvData>& advData);

  void getNLStateScaling(amrex::Real& nEScale, amrex::Real& phiVScale);
  void getNLResidScaling(amrex::Real& nEScale, amrex::Real& phiVScale);
  void scaleNLState(const amrex::Real nEScale, const amrex::Real phiVScale);
  void scaleNLResid(
    const amrex::Vector<amrex::MultiFab*>& a_resid,
    const amrex::Real nEScale,
    const amrex::Real phiVScale);

  // get upwinded edge-centered MF from cc MF and ec Vel
  amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> getUpwindedEdge(
    const int lev,
    const int edge_comp,
    const int ncomp,
    const amrex::Vector<amrex::BCRec>& a_bcrec,
    const amrex::MultiFab& ccMF,
    const amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM>& ecVel);

  void jTimesV(
    const amrex::Vector<const amrex::MultiFab*>& a_x,
    const amrex::Vector<amrex::MultiFab*>& a_Ax);

  void setUpPrecond(
    const amrex::Real a_dt, const amrex::Vector<const amrex::MultiFab*>& a_nE);
  void applyPrecond(
    const amrex::Vector<const amrex::MultiFab*>& a_v,
    const amrex::Vector<amrex::MultiFab*>& a_Pv);

  void ionsBalance();
  //-----------------------------------------------------------------------------
#endif

  //-----------------------------------------------------------------------------
  // Accessors
  std::string runMode() const { return m_run_mode; }

  static constexpr int nCompIR()
  {
#ifdef PELE_USE_PLASMA
    return NUM_SPECIES + 1;
#else
    return NUM_SPECIES;
#endif
  }

  static constexpr int nCompForcing()
  {
#ifdef PELE_USE_PLASMA
    return NUM_SPECIES + 2;
#else
    return NUM_SPECIES + 1;
#endif
  }

  amrex::FabFactory<amrex::FArrayBox> const& Factory(int lev) const noexcept
  {
    return *m_factory[lev];
  }

  LevelData* getLevelDataPtr(
    const int lev, const PeleLM::TimeStamp a_time, const int useUmac = 0);

  // New and old level data for a level, {new, old}: the old shares the new's
  // diffusivity storage
  std::pair<std::unique_ptr<LevelData>, std::unique_ptr<LevelData>>
  makeLevelData(
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm,
    const amrex::FabFactory<amrex::FArrayBox>& fact) const
  {
    auto newData = std::make_unique<LevelData>(
      ba, dm, fact, m_incompressible, m_has_divu, m_nAux, m_nGrowState,
      m_use_soret, static_cast<int>(m_do_les));
    auto oldData = std::make_unique<LevelData>(
      ba, dm, fact, m_incompressible, m_has_divu, m_nAux, m_nGrowState,
      m_use_soret, static_cast<int>(m_do_les), newData.get());
    return {std::move(newData), std::move(oldData)};
  }
  LevelDataReact* getLevelDataReactPtr(const int lev);

  amrex::Real getTime(const int lev, const PeleLM::TimeStamp a_time) const
  {
    AMREX_ASSERT(
      a_time == AmrOldTime || a_time == AmrNewTime || a_time == AmrHalfTime);
    if (a_time == AmrOldTime) {
      return m_t_old[lev];
    }
    if (a_time == AmrNewTime) {
      return m_t_new[lev];
    }
    return 0.5 * (m_t_old[lev] + m_t_new[lev]);
  }

  int getVerbose() const { return m_verbose; }

  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getStateVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getVelocityVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getDensityVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getSpeciesVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getRhoHVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getTempVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*> getDivUVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*>
  getDiffusivityVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*>
  getViscosityVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*> getIRVect();
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getAuxVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*>
  getAuxDiffusivityVect(const PeleLM::TimeStamp a_time);

#ifdef PELE_USE_PLASMA
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getPhiVVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<std::unique_ptr<amrex::MultiFab>>
  getnEVect(const PeleLM::TimeStamp a_time);
  amrex::Vector<amrex::MultiFab*>
  getnEDiffusivityVect(const PeleLM::TimeStamp a_time);
#endif

  amrex::Vector<amrex::BCRec> fetchBCRecArray(const int scomp, const int ncomp);
  amrex::Vector<amrex::BCRec>
  fetchBCRecAuxArray(const int scomp, const int ncomp);
  amrex::Vector<amrex::BCRec> fetchBCRecDummyArray(const int ncomp);
  amrex::Vector<int> fetchAdvTypeArray(const int scomp, const int ncomp);
  amrex::Vector<int> fetchDiffTypeArray(const int scomp, const int ncomp);
  amrex::Vector<int> fetchAdvTypeAuxArray(const int scomp, const int ncomp);
  amrex::Vector<int> fetchDiffTypeAuxArray(const int scomp, const int ncomp);
  DiffusionOp* getDiffusionOp();
  DiffusionOp* getMCDiffusionOp(const int ncomp = 1);
  DiffusionTensorOp* getDiffusionTensorOp();
  //-----------------------------------------------------------------------------

  // protected:
  //  Brief state descriptor
  std::list<std::tuple<int, std::string>> stateComponents;
  std::list<std::tuple<int, std::string>> reactComponents;

  // Class level data
  amrex::Vector<std::unique_ptr<LevelData>> m_leveldata_old;
  amrex::Vector<std::unique_ptr<LevelData>> m_leveldata_new;
  amrex::Vector<std::unique_ptr<LevelDataReact>> m_leveldatareact;

  // Temporary holders for halftime data
  std::unique_ptr<LevelData> m_leveldata_floating;
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_halfTimeDensity;

  // FAB factory
  amrex::Vector<std::unique_ptr<amrex::FabFactory<amrex::FArrayBox>>> m_factory;

  // External source terms
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_extSource;

  // Fine-covered cells mask
  amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_coveredMask;
  int m_resetCoveredMask{0};

  // Physical cell volume per level (geometry volume x detJ x vfrac)
  amrex::Vector<amrex::MultiFab> m_cellVol;

  // Chemistry BA & DM
  amrex::Vector<std::unique_ptr<amrex::BoxArray>> m_baChem;
  amrex::Vector<std::unique_ptr<amrex::DistributionMapping>> m_dmapChem;
  amrex::Vector<amrex::Vector<int>> m_baChemFlag;
  amrex::IntVect m_max_grid_size_chem{AMREX_D_DECL(-1, -1, -1)};

  // Times
  amrex::Vector<amrex::Real> m_t_old;
  amrex::Vector<amrex::Real> m_t_new;

  // Boundary Conditions
  amrex::BCRec m_phys_bc; // Store physical BC from input
#ifdef PELE_USE_PLASMA
  amrex::BCRec m_phiV_bc;    // Store separate phiV BC from input
  amrex::BCRec m_phiV_bcpol; // Store separate phiV BC polarity from input
#endif
  amrex::Vector<amrex::BCRec> m_bcrec_state;
  amrex::BCRec m_bcrec_divu;
  amrex::Vector<amrex::BCRec> m_bcrec_force;
  amrex::Vector<amrex::BCRec> m_bcrec_aux;
  amrex::BCRec m_bcrec_dummy;

  // Recycling-plane inflow controls (see fillFromRecyclingPlane).
  // In the default 'fluctuations' mode, recycling injects a zero-mean
  // fluctuation onto the inflow ghost cells:
  //   u_inlet(t) = u_inlet_target_mean + [u_src(t) - <u_src>]
  // The standard ext_dir BC continues to set u_inlet_target_mean; this
  // machinery only supplies the bracketed fluctuation.
  // In 'full' mode, the entire sampled velocity is injected instead:
  //   u_inlet(t) = gamma(t) * u_src(t)
  // No running mean is maintained. The boundary fill preserves the sampled
  // velocity on the recycling face (velocity writes from bcnormal are
  // ignored there; see PeleLMCCFillExtDirState), so problem setups run
  // unmodified in either mode.
  //
  // gamma is the full-mode mass-flux controller (applyRecyclingFluxControl):
  // every snapshot the injected sample is rescaled (all velocity
  // components, preserving the sample's solenoidal structure) so the
  // injected volumetric flow matches the bcnormal inflow target.
  // Without it the inlet flow rate is a pure feedback loop with no anchor:
  // in the low-Mach setting any net heat loss (or gain) between the inlet
  // and the recycle plane makes div(u) != 0 in between, so the plane
  // returns a strictly smaller (larger) volume flux than the inlet
  // received, and the recycled bulk flow drifts monotonically until the
  // inlet back-flows. An adiabatic constant-area duct is merely neutrally
  // stable; the controller turns both cases into a hard anchor.
  // Controlled by peleLM.inlet_plane_flux_control (default on in full
  // mode); target measured from bcnormal at first use or overridden with
  // peleLM.inlet_plane_target_flow_rate.
  enum class RecyclingMode { Fluctuations, Full };
  RecyclingMode m_recycling_mode = RecyclingMode::Fluctuations;
  int m_use_inlet_from_plane = 0;
  int m_inlet_plane_dir = -1;
  amrex::Real m_inlet_plane_position = 0.0;
  // Full-mode mass-flux control (see applyRecyclingFluxControl).
  int m_inlet_plane_flux_control = 1;
  // Target volumetric flow through the inlet cross-section (EB-masked,
  // signed along +inlet_plane_dir). NaN = measure from bcnormal on first
  // use; an input value overrides the measurement.
  amrex::Real m_inlet_plane_target_flow =
    std::numeric_limits<amrex::Real>::quiet_NaN();
  // Most recent flux-control factor (diagnostics).
  amrex::Real m_recycling_last_gamma = 1.0;
  // One-shot warning latches for flux control.
  bool m_warned_recycling_flux_both_sides = false;
  bool m_warned_recycling_flux_disabled = false;
  // Fluid footprint (1) vs EB-covered (0) of the first interior cell layer
  // at the inflow face, on the level-0 slab layout shifted to that layer.
  // This is the cross-section the recycled sample is actually injected
  // into, and both flux-control integrals are restricted to it (the plane
  // and the inlet need not share a cross-section, e.g. a sampling plane
  // past an expansion). Built lazily by applyRecyclingFluxControl and
  // invalidated whenever the slab storage is rebuilt.
  std::unique_ptr<amrex::iMultiFab> m_recycling_inlet_mask;
  // planeDir cell index of the layer the inlet mask lives on.
  int m_recycling_inlet_mask_index = 0;
  // Time-averaging window (in simulation time units) for the running source-
  // plane mean. <=0 falls back to a cumulative average. Fluctuations mode
  // only.
  amrex::Real m_inlet_plane_avg_window = -1.0;
  // Number of recycling-plane samples to accumulate before injecting any
  // fluctuation (lets the running mean settle). Fluctuations mode only: a
  // full-velocity sample is valid from the first snapshot.
  int m_inlet_plane_warmup_steps = 0;
  // Set to 1 whenever per-level thin-slab storage needs to be rebuilt
  // (initialization, regrid). Consumed by updateRecyclingPlaneSnapshot.
  bool m_recycling_needs_rebuild = true;

  // Per-level thin-slab storage for the recycling plane: one cell thick along
  // m_inlet_plane_dir, spanning the full transverse cross-section at the
  // source-plane index for that level's resolution.
  struct RecyclingPlaneData
  {
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> u_src;    // current
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> mean_src; // running mean
    // Injection buffer consumed by fillFromRecyclingPlane:
    // u_src - mean_src (fluctuations mode) or u_src (full mode).
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> fluct_src;
#ifdef AMREX_USE_EB
    // Per-cell mask on the slab: 1 = regular or cut (sampled into the mean
    // and fluctuation), 0 = EB-covered (excluded). Always rebuilt with the
    // slab storage; not persisted in checkpoints.
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> mask;
#endif
    int n_samples = 0;
    bool initialized = false;
  };
  RecyclingPlaneData m_inlet_recycling;

  // Advection/Diffusion types
  amrex::Vector<int>
    m_AdvTypeState; // Tag Conservative/NonConservative state components
  amrex::Vector<int>
    m_DiffTypeState; // Tag Diffusive/NonDiffusive state components

  // Derived quantities
  PeleLMDeriveList derive_lst;

  // Derived quantities
  PeleLMDeriveList evaluate_lst;

  // Tagging/Refinement
  amrex::Vector<amrex::AMRErrorTag> errTags;
  std::string m_initial_grid_file;
  std::string m_regrid_file;
  amrex::Vector<amrex::BoxArray> m_initial_ba;
  amrex::Vector<amrex::BoxArray> m_regrid_ba;

  // Problem parameters
  ProbParm* prob_parm = nullptr;
  ProbParm* prob_parm_d = nullptr;

  // Patch parameters
  BPatch* boundary_patches = nullptr;
  BPatch* boundary_patches_d = nullptr;

#ifdef PELE_USE_SOOT
  // Soot parameters
  SootModel* soot_model = nullptr;
  bool do_soot_solve = true;
#endif

#ifdef PELE_USE_RADIATION
  // Radiation parameters
  std::unique_ptr<PeleRad::Radiation> rad_model;
  bool do_rad_solve = false;
#endif

  // Active controller
  int m_ctrl_active{0};
  int m_ctrl_useTemp{0};
  amrex::Real m_ctrl_tauControl{-1.0};
  amrex::Real m_ctrl_cfix{0.0};
  amrex::Real m_ctrl_coftOld{-1.0};
  amrex::Real m_ctrl_sest{0.0};
  amrex::Real m_ctrl_corr{1.0};
  amrex::Real m_ctrl_V_in{0.0};
  amrex::Real m_ctrl_V_in_old{0.0};
  amrex::Real m_ctrl_changeMax{1.0};
  amrex::Real m_ctrl_tBase{0.0};
  amrex::Real m_ctrl_dV{0.0};
  amrex::Real m_ctrl_scale{0.0};
  amrex::Real m_ctrl_zBase{0.0};
  amrex::Real m_ctrl_h{0.0};
  amrex::Real m_ctrl_velMax{-1.0};
  amrex::Real m_ctrl_temperature{-1.0};
  int m_ctrl_verbose{0};
  int m_ctrl_NavgPts{3};
  int m_ctrl_nfilled{-1};
  int m_ctrl_flameDir{AMREX_SPACEDIM - 1};
  int m_ctrl_pseudoGravity{0};
  int m_ctrl_method{3};
  std::string m_ctrl_AChistory{"AC_History.dat"};
  amrex::Vector<amrex::Real> m_ctrl_time_pts;
  amrex::Vector<amrex::Real> m_ctrl_velo_pts;
  amrex::Vector<amrex::Real> m_ctrl_cntl_pts;
  // Time-integrated controlled inlet velocity (physical convected distance).
  // Used to march through the turbulent-inflow data consistently with the
  // controller. Reconstructed from AC history on restart.
  amrex::Real m_turb_conv_dist{0.0};

  // PMF parameters
  pele::physics::PeleParams<pele::physics::PMF::PmfData::DataContainer>
    pmf_data;

  // Transport pointer
  static pele::physics::PeleParams<pele::physics::transport::TransParm<
    pele::physics::PhysicsType::eos_type,
    pele::physics::PhysicsType::transport_type>>
    trans_parms;

  // EOS pointer
  static pele::physics::PeleParams<
    pele::physics::eos::EosParm<pele::physics::PhysicsType::eos_type>>
    eos_parms;

  // Reactor pointer
  std::string m_chem_integrator;
  std::unique_ptr<pele::physics::reactions::ReactorBase> m_reactor;

  // Turbulence injection
  std::unique_ptr<pele::physics::turbinflow::TurbInflow> turb_inflow;

  // State inflow (temperature/species from the turbinflow files)
  int m_turbinflow_state = 0; //!< peleLM.turbinflow_state: read the scalars
  std::unique_ptr<StateInflow> state_inflow;
  pele::physics::turbforcing::TurbForcing turb_forcing;

  // Diagnostics
  amrex::Vector<std::unique_ptr<DiagBase>> m_diagnostics;
  amrex::Vector<std::string> m_diagVars;

  int m_verbose = 0;
  int m_macproj_verbose = 0;
  int m_nproj_verbose = 0;
  bool m_mlmg_fail_plt_residuals = false;

  // IO options
  std::string m_restart_chkfile;
  std::string m_restart_pltfile;
  std::string pltfileSource{"LM"};
  // Temporary PltFileManagers used during initialization from plotfile (held
  // here so all AMR levels share a single instance rather than each level
  // creating its own, which would cause repeated large memory allocations).
  std::unique_ptr<pele::physics::pltfilemanager::PltFileManager>
    m_pltDataManager;
  std::unique_ptr<pele::physics::pltfilemanager::PltFileManager>
    m_velPltDataManager;
  std::string m_plot_file{"plt"};
  std::string m_check_file{"chk"};
  std::string m_base_output_pref;
  int m_derivePlotVarCount = 0;
  amrex::Vector<std::string> m_derivePlotVars;
  int m_plotChemDiag = 0;
  int m_plotHeatRelease = 0;
  int m_plotStateSpec = 0;
  int m_plot_int = 0;

#ifdef AMREX_USE_ASCENT
  pele::PeleLMeXAscent m_ascent;
#endif
  bool m_plot_overwrite = false;
  bool m_plot_init_state = false;
  int m_plot_zeroEBcovered = 1;
  amrex::Real m_plot_per_approx = -1.;
  amrex::Real m_plot_per_exact = -1.;
  int m_check_int = 0;
  bool m_check_overwrite = false;
  amrex::Real m_check_per = -1.;
  int m_message_int = 10;
  int m_evaluatePlotVarCount = 0;
  int m_plot_grad_p = 1;
  int m_ioDigits = 5;
  amrex::Vector<std::string> m_evaluatePlotVars;
  bool m_write_hdf5_pltfile = false;
  bool m_do_patch_flow_variables = false;
  amrex::Vector<std::string> m_initDataPlt_specname_map = {};
  bool m_initDataPlt_coarsen = false;
  int m_level_shift = 0;

  //-----------------------------------------------------------------------------
  // ALGORITHM

  // Time & step
  amrex::Real m_cur_time = 0.0;
  amrex::Real m_dt = -1.0;
  amrex::Real m_cfl = 0.7;
  amrex::Real m_fixed_dt = -1.0;
  amrex::Real m_init_dt = -1.0;
  amrex::Real m_min_dt = 1.0e-12;
  amrex::Real m_dtshrink = 1.0;
  amrex::Real m_prev_dt = -1.0;
  amrex::Real m_dtChangeMax = 1.1;
  amrex::Real m_stop_time = -1.0;
  amrex::Real m_max_dt = 1e12;
  amrex::Real m_wall_start = 0.0;
  amrex::Real m_max_wall_time = -1.0;
  int m_nstep = -1;
  int m_max_step = -1;
  int m_nfiles = 1;

  int m_regrid_int = -1;
  int m_regrid_on_restart = 0;
  int m_do_reset_time = 1;

  // Switch Evolve/Evaluate
  std::string m_run_mode = "normal";

  // Incompressible ?
  int m_incompressible = 0;
  amrex::Real m_rho = -1.0;
  amrex::Real m_mu = -1.0;

  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_gravity{
    AMREX_D_DECL(0.0, 0.0, 0.0)};
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_background_gp{
    AMREX_D_DECL(0.0, 0.0, 0.0)};

  int m_do_periodic_channel = 0;
  int m_periodic_channel_dir = -1;

  int m_n_sparks = 0;
  int m_spark_verbose = 0;
  amrex::Vector<std::string> m_spark;
  amrex::Vector<amrex::Real> m_spark_time;
  amrex::Vector<amrex::Real> m_spark_duration;
  amrex::Vector<amrex::Vector<amrex::Real>> m_spark_location;
  amrex::Vector<amrex::Real> m_spark_temp;
  amrex::Vector<amrex::Real> m_spark_radius;
  // Edge width w: in cells of the finest level holding the spark centre,
  // or (when width > 0) a fixed physical width [m]
  amrex::Vector<amrex::Real> m_spark_width_cells;
  amrex::Vector<amrex::Real> m_spark_width;
  // Ramp half-width tau of the power switch on and off: a fixed time
  // ramp_time [s], or ramp_steps x the step size, frozen before the ramp
  // (m_spark_tau, < 0 until then). m_spark_t0 is the switch-on time: the
  // input time, later if the ramp would otherwise start before it is frozen
  amrex::Vector<amrex::Real> m_spark_t0;
  amrex::Vector<amrex::Real> m_spark_ramp_time;
  amrex::Vector<amrex::Real> m_spark_ramp_steps;
  amrex::Vector<amrex::Real> m_spark_tau;
  // Energy deposited so far (trapezoidal, as the scalar update sees it)
  amrex::Vector<amrex::Real> m_spark_deposited;
  // Spark energy (energy input; < 0 for a temperature input)
  amrex::Vector<amrex::Real> m_spark_energy;
  // Temperature input: mass-averaged enthalpy rise to the spark temperature
  // [J/kg], frozen at ignition (< 0 until then), and the power and time of
  // the last step start, for the deposited energy
  amrex::Vector<amrex::Real> m_spark_dh;
  amrex::Vector<amrex::Real> m_spark_last_power;
  amrex::Vector<amrex::Real> m_spark_last_time;
  // Under-resolved edge already reported
  amrex::Vector<int> m_spark_edge_warned;

  // DivU ? default ON when not incompressible
  int m_has_divu = 1;

  // DivU dt
  int m_divu_checkFlag{1};
  amrex::Real m_divu_dtFactor = 0.5;
  amrex::Real m_divu_rhoMin = 0.1;

// ODE variable names
#if NUM_ODE > 0
  amrex::Vector<std::string> m_ode_names;
  void predictODEQty();
#endif

  // Aux data size
  int m_nAux = 0;
  amrex::Vector<std::string> m_aux_names;
  amrex::Vector<int> m_AdvTypeAux;
  amrex::Vector<int> m_DiffTypeAux;
  amrex::Vector<amrex::Real> m_aux_Schmidt;
  amrex::Vector<int> m_aux_advect;
  // R-z
  int m_rz_correction = 0;

  // cc->ec average
  int m_harm_avg_cen2edge = 0;

  // Diffusion
  int m_unity_Le = 0;
  int m_fixed_Pr = 0;
  int m_fixed_Le = 0;

  amrex::Real m_Lewis_inv = 1.0;
  amrex::Real m_Prandtl_inv = 1.0 / 0.7;
  amrex::Real m_Schmidt_inv = 1.0 / 0.7;

  int m_use_wbar = 1;
  int m_use_soret = 0;
  int m_soret_boundary_override = 0;
  // LES Model
  bool m_do_les = false;
  bool m_plot_les = false;
  int m_les_verbose = 0;
  std::string m_les_model = "None";
  amrex::Real m_les_cs_smag = 0.18;
  amrex::Real m_les_cm_wale = 0.60;
  amrex::Real m_les_cs_sigma = 1.35;
  amrex::Real m_les_c_chi = 20.0;

  // switch on/off different processes
  // TODO: actually implement that
  int m_do_react = 1;
  int m_do_diff = 1;
  int m_do_adv = 1;

  // Turbulent Forcing
  bool m_do_turbulent_forcing = false;
  std::string m_velocity_plotfile;
  amrex::Real m_velocity_plotfile_scale = 1.0;

  // Misc.
  int m_floor_species = 0;

  // Performances
  int m_checkMem{0};
  int m_doLoadBalance{0};
  int m_loadBalanceCost{LoadBalanceCost::Ncell};
  int m_loadBalanceMethod{LoadBalanceMethod::SFC};
  int m_loadBalanceCostChem{LoadBalanceCost::ChemFunctCallSum};
  int m_loadBalanceMethodChem{LoadBalanceMethod::Knapsack};
  amrex::Real m_loadBalanceKSfactor{1.2};
  amrex::Real m_loadBalanceEffRatioThreshold{1.1};

#ifdef AMREX_USE_EB
  // EB ncell cost per cell of a covered, cut and regular box
  amrex::Array<amrex::Real, 3> m_loadBalanceEBWeights{0.45, 1.3, 1.0};
  // Drop fully covered boxes from the grids of levels > 0
  int m_removeCoveredGrids = 1;

  // Covered-box flags cached by coveredBoxes(). Each entry keeps copies of
  // its BoxArray and DistributionMapping: their references stay alive, so a
  // match on their key can never be a recycled address.
  struct CoveredBoxesEntry
  {
    amrex::FabArrayBase::BDKey key;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    amrex::IntVect ng;
    bool has_eb{false};
    amrex::Gpu::DeviceVector<int> flags;
  };
  amrex::Vector<CoveredBoxesEntry> m_coveredBoxesCache;
#endif
  amrex::Vector<std::unique_ptr<amrex::LayoutData<amrex::Real>>> m_costs;
  amrex::Vector<amrex::Real> m_loadBalanceEff;

  // SDC
  int m_nSDCmax = 1;

  // Step rejection: redo a time step with a smaller dt when the chemistry
  // integration fails (peleLM.max_step_retries > 0)
  int m_max_step_retries = 0;
  amrex::Real m_step_retry_factor = 0.5;
  amrex::Real m_step_reject_negY = 1.0e-3;
  bool m_step_failed = false;
  amrex::Real m_dt_retry = -1.0;
  // Step retry: I_R at t^n, kept between steps (reallocated on a regrid)
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_IR_save;
  bool checkChemistryFailure(int lev, bool a_check_negY = true);
  void advanceWithRetries();
  // Reaction forcing of the first SDC iteration (see extrapolateIR):
  // 0: previous step's I_R; 1: linear extrapolation from the last two steps;
  // 2: minmod-limited slope from the last three steps (none at extrema);
  // 3: as 2, and none where the last two slopes differ by more than 2x
  int m_IR_extrapolation = 0;
  // Switch-off for fast transients, with the change measure
  // eta = max over species of |I_R^n - I_R^{n-1}|_inf / |I_R^n|_inf,domain:
  // no extrapolation in a box whose eta (over the box) exceeds boxrel, or in
  // the whole step when the domain eta exceeds globalrel (0: off)
  amrex::Real m_IR_extrap_boxrel = 0.0;
  amrex::Real m_IR_extrap_globalrel = 0.0;
  amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_IR_h1, m_IR_h2;
  amrex::Real m_IR_dt_h1 = 0.0, m_IR_dt_h2 = 0.0, m_IR_dt_last = -1.0;
  int m_IR_nhist = 0;
  // I_R is a usable history sample only if a completed physical step
  // produced it on the current grids (not initialization, a restart, a regrid
  // or regrid_on_restart, which zeroes or interpolates it)
  bool m_IR_sample_ok = false;
  amrex::Vector<amrex::BoxArray> m_IR_sample_ba;
  amrex::Vector<amrex::DistributionMapping> m_IR_sample_dm;
  void extrapolateIR(int is_initIter);
  void markIRSample(int is_initIter);
  int m_sdcIter = 0;
  bool m_print_chi_convergence = false;
  int m_chi_correction_type{ChiCorrectionType::DivuEveryIter};

  // DeltaT iterations
  int m_deltaT_verbose = 0;
  int m_deltaTIterMax = 10;
  int m_deltaTIter = 0;
  amrex::Real m_deltaT_norm_max = 1.0e-10;
  int m_crashOnDeltaTFail = 1;

  // Pressure
  amrex::Real m_dpdtFactor = 1.0;
  amrex::Real m_pOld = -1.0;
  amrex::Real m_pNew = -1.0;
  amrex::Real m_dp0dt = 0.0;
  amrex::Real m_uncoveredVol = -1.0;
  int m_closed_chamber = 0;
  // Projection compatibility diagnostic (closed chamber only)
  int m_debug_check_compatibility = 0;
  amrex::Real m_debug_compatibility_tol = 1.0e-8;
  // divu seen by the Godunov prediction vs div(umac), diagnostic only
  int m_debug_divu_mismatch = 0;

  // Godunov is default
  std::string m_predict_advection_key = "Godunov_PLM";
  std::string m_advection_key = "Godunov_PLM";
  std::string m_predict_advection_type;
  std::string m_advection_type;
  int m_Godunov_ppm = 1;
  int m_Godunov_ppm_limiter = PPM::VanLeer;
  int m_Godunov_ForceInTrans = 0;

  // Temporals
  int m_do_temporals = 0;
  int m_do_patch_mfr = 0;
  amrex::Vector<std::unique_ptr<BPatch>> m_bPatches;
  int m_temp_int = 5;
  std::string m_temporal_dir = "temporals";
  int m_do_extremas = 0;
  int m_do_massBalance = 0;
  int m_do_energyBalance = 0;
  int m_do_speciesBalance = 0;
  amrex::Real m_massOld = 0.0;
  amrex::Real m_massNew = 0.0;
  amrex::Real m_RhoHOld;
  amrex::Real m_RhoHNew;
  amrex::Array<amrex::Real, NUM_SPECIES> m_RhoYOld;
  amrex::Array<amrex::Real, NUM_SPECIES> m_RhoYNew;
  amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> m_domainMassFlux;
  amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> m_domainRhoHFlux;
  amrex::Real m_domainRhoHFluxEB = 0.0;
  amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM * NUM_SPECIES> m_domainRhoYFlux;

  std::ofstream tmpStateFile;
  std::ofstream tmpExtremasFile;
  std::ofstream tmpMassFile;
  std::ofstream tmpEnergyFile;
  std::ofstream tmpSpecFile;
  std::ofstream tmppatchmfrFile;

  // Number of ghost cells
#ifdef AMREX_USE_EB
  static constexpr int m_nGrowState = 4;
#else
  static constexpr int m_nGrowState = 3;
#endif
  static constexpr int m_nGrowAdv = 1;
  static constexpr int m_nGrowdivu = 1;
  static constexpr int m_nGrowMAC = 1;

  // Initialization
  int m_do_init_proj = 1;
  int m_numDivuIter = 1;
  int m_init_iter = 3;

  // Chemistry
  int m_skipInstantRR = 0;
  int m_plot_react = 1;

  // Typical values
  int m_resetTypValInt = 10;
  int m_useTypValChem = 1;
  amrex::Real m_typicalYvalMin = 1.0e-10;
  amrex::Vector<amrex::Real> typical_values;

#ifdef AMREX_USE_EB
  // EB
  std::string m_EB_refine_type = "Static";
  int m_EB_refine_LevMax = -1;
  int m_EB_refine_LevMin = -1;
  int m_EB_refine_LevAdapt = -1;
  int m_signDistNeeded = 0;
  int m_EB_generate_max_level = -1;
  amrex::Real m_derefineEBBuffer = 3.0;
  std::unique_ptr<amrex::MultiFab> m_signedDist0 = nullptr;

  // EB bc/covered
  amrex::Vector<amrex::Real> coveredState_h;
  amrex::Gpu::DeviceVector<amrex::Real> coveredState_d;
  int m_isothermalEB = 0;
  int m_useEBinflow = 0;

  // EB redistribution
  std::string m_adv_redist_type = "StateRedist";
  std::string m_diff_redist_type = "FluxRedist";
#endif
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // Combustion physics
  int fuelID = -1;

  // Mixture fraction
  amrex::Array<amrex::Real, 4> Beta_mix;
  amrex::Array<amrex::Real, NUM_SPECIES> spec_Bilger_fact;
  amrex::Real Zfu = -1.0;
  amrex::Real Zox = -1.0;

  // Progress variable
  // C is a linear combination of Ys and T
  amrex::GpuArray<amrex::Real, NUM_SPECIES + 1> m_Cweights;
  amrex::Real m_C0 = -1.0;
  amrex::Real m_C1 = -1.0;
  int m_Crevert = 0; // Flip the definition with 1 - ∑_k wgt*v_k
  //-----------------------------------------------------------------------------

  //-----------------------------------------------------------------------------
  // Linear Solvers
  std::unique_ptr<DiffusionOp> m_diffusion_op;
  // Multi-component diffusion operators, by number of components
  std::map<int, std::unique_ptr<DiffusionOp>> m_mcdiffusion_op;
  std::unique_ptr<DiffusionTensorOp> m_diffusionTensor_op;
  std::unique_ptr<Hydro::MacProjector> macproj;
  // Time and dt the MAC projector coefficients were last built for
  amrex::Real m_macBetaTime{-1.0};
  amrex::Real m_macBetaDt{-1.0};
  int m_macProjNeedReset{0};
  int m_macProjOldSize{0};
  // The nodal projector is kept across projections with
  // nodal_proj.use_mlhypre (its composite solver and setup are reused, the
  // matrix updated in place from the current sigma); otherwise it is built
  // per projection as before
  std::unique_ptr<Hydro::NodalProjector> m_nodalproj;
  int m_nodalProjNeedReset{0};
  int m_nodalProjOldSize{0};
  int m_nodal_use_mlhypre{0};

  //-----------------------------------------------------------------------------
  // Mesh mapping (optional single-block, axis-aligned stretched mesh).
  // Controlled via the "geometry.mesh_mapping" input; when absent,
  // m_mesh_map remains null and all metric-field machinery is bypassed.
  std::unique_ptr<MeshMap> m_mesh_map;
  bool m_mesh_mapping{false};

  // Cached device-callable evaluator for the active mesh mapping.  See
  // PeleLMeX_MeshMapEvaluator.H.  Defaults to Kind::Identity when no
  // mapping is active; refreshed from m_mesh_map->make_evaluator()
  // whenever the mapping is (re)created (Init and Regrid paths).  This
  // is the conduit used by user initdata_mapped / bcnormal code to
  // obtain physical-space coordinates without having to know which
  // concrete map is active.
  MeshMapEvaluator m_map_eval{};

  // When true (and mesh mapping is active), WritePlotFile emits a
  // nodal-displacement MultiFab alongside the cell-centered state so
  // visualization tools can render the solution on the curvilinear
  // physical grid rather than on the Xi-space AMReX grid when the
  // plotfile metadata is recognized by the reader/plugin.
  // Disable via `peleLM.plot_mesh_mapping = 0` to always write the
  // standard Xi-space plotfile format.
  int m_plot_mesh_mapping{1};

  // Mapping-aware state interpolators, one per coarse/fine pair
  // (m_mapped_interps[c] does level c -> c+1), rebuilt on level-lifecycle
  // events.  Whole-state fillpatch helpers select one by passing the
  // coarse level to getInterpolator(); other sites use the legacy interp.
  amrex::Vector<std::unique_ptr<MeshMappedCellConsInterp>> m_mapped_interps;

  //! Rebuild m_mapped_interps after a level lifecycle event (no-op if
  //! mesh mapping is disabled).
  void rebuildMappedInterps();

  //! Access the MeshMap instance (nullptr if mesh mapping is disabled).
  MeshMap* meshMap() noexcept { return m_mesh_map.get(); }
  [[nodiscard]] const MeshMap* meshMap() const noexcept
  {
    return m_mesh_map.get();
  }
  [[nodiscard]] bool hasMeshMapping() const noexcept { return m_mesh_mapping; }

  //! Cached device-callable physical-coordinate evaluator (Identity
  //! when no mesh mapping is active).
  [[nodiscard]] const MeshMapEvaluator& meshMapEvaluator() const noexcept
  {
    return m_map_eval;
  }

private:
  //-----------------------------------------------------------------------------

  // Nodal projection
  int m_nodal_mg_max_coarsening_level = 100;
  amrex::Real m_nodal_mg_rtol = 1.0e-11;
  amrex::Real m_nodal_mg_atol = 1.0e-14;
  std::string m_hypre_namespace_nodal = "nodal_hypre";

  // MAC projection
  int m_mac_mg_verbose = 0;
  int m_mac_mg_max_coarsening_level = 100;
  int m_mac_max_order = 4;
  amrex::Real m_mac_mg_rtol = 1.0e-11;
  amrex::Real m_mac_mg_atol = 1.0e-14;
  std::string m_hypre_namespace_mac = "mac_hypre";
  int m_mac_mg_fail_sdc_miniter = -1;
  int m_mac_mg_fail_maxiter_after_sdc_miniter = -1;
  //-----------------------------------------------------------------------------
};

void writeBuildInfo();

#endif
