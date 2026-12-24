#ifndef PELELM_BCFILL
#define PELELM_BCFILL
#include <PeleLMeX_Index.H>
#include <PeleLMeX_MeshMapEvaluator.H>
#include <mechanism.H>
#include <pelelmex_prob.H>
#include <PMFData.H>
#include <turbinflow.H>
#include <UnitConversions.H>
#include <AMReX_Array.H>
#include <AMReX_GpuAsyncArray.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <memory>

// Compute the boundary-face coordinate array x[] that gets passed to
// the user's bcnormal.  The boundary-direction component (d == idir)
// is taken at the actual physical face; the tangential components
// (d != idir) are taken at the ghost-cell centre (which has the same
// tangential index as the matching interior cell).
//
// When the supplied MeshMapEvaluator is Kind::Identity, x[idir] is
// `prob_lo[idir] + face_idx*dx[idir]` and x[d!=idir] is
// `prob_lo[d] + (iv[d]+0.5)*dx[d]`.  When a mapping is active the
// returned values are the physical-space coordinates under that
// mapping, so user bcnormal code that branches on x[] sees the
// physical face position rather than the xi-space position.
//
// Note: this corrects a latent half-cell offset in the legacy
// computation, which used the ghost-cell centre for all components
// (i.e. `x[idir] = prob_lo + (iv[idir]+0.5)*dx`, half a cell outside
// the actual wall).  User code that branched on `x[idir]` via a
// loose threshold (e.g. `x[idir] > 0.99*L`) is unaffected; code that
// compares to an exact half-cell offset will see the wall position.
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
pelelm_bc_face_x(
  amrex::IntVect const& iv,
  int idir,
  int sgn,
  amrex::GeometryData const& geom,
  MeshMapEvaluator const& mmap,
  amrex::Real x[AMREX_SPACEDIM]) noexcept
{
  // sgn = +1 means low side: ghost cell at iv[idir] = domlo-1, face at
  //                          integer index iv[idir] + 1 = domlo.
  // sgn = -1 means high side: ghost cell at iv[idir] = domhi+1, face at
  //                          integer index iv[idir] = domhi+1.
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    if (d == idir) {
      const int face_idx = (sgn > 0) ? iv[d] + 1 : iv[d];
      x[d] = mmap.x_phys_face(d, face_idx, geom);
    } else {
      x[d] = x_phys_cc_periodic(mmap, d, iv[d], geom);
    }
  }
}

// State inflow: the temperature and species mass fractions of an inflow face
// sampled from the scalar fields of its TurbInflow file (SCALARS_V1, see
// PelePhysics/Source/Utility/TurbInflow), imposed on top of bcnormal by the
// ext_dir fill functors (applyStateInflow).  The velocity of the same file
// goes through the usual TurbInflow path.  What it replaces and keeps is
// described in LMeXControls.rst.

//! The scalar fields of one face, set up once (PeleLM::initStateInflow)
struct StateInflowFace
{
  int active = 0;
  int tdir1 = 0; //!< Transverse directions, in TurbInflow's order
  int tdir2 = 0;
  int temp_s = -1; //!< Scalar index of temp, -1 if absent
  //! Scalar index of Y(k), -1 if absent
  amrex::GpuArray<int, NUM_SPECIES> spec_s{};
};

//! Every face, indexed by amrex::Orientation
struct StateInflowMap
{
  amrex::GpuArray<StateInflowFace, 2 * AMREX_SPACEDIM> face{};
};

//! What a fill functor needs to impose the sampled temperature and species
//! after bcnormal: null pointers, and nothing imposed, without state inflow
struct StateInflowData
{
  //! Device copy of the face map
  StateInflowMap const* map = nullptr;
  //! Device samplers of the box being filled, one per face (2 *
  //! AMREX_SPACEDIM), set by StateInflowBndryFunc for each box
  pele::physics::turbinflow::TurbFileSampler const* sampler = nullptr;
  amrex::Real p_amb = 0.0; //!< Ambient (thermodynamic) pressure, MKS
};

//! The face map set up by PeleLM::initStateInflow(), owned by PeleLM next to
//! its TurbInflow
struct StateInflow
{
  StateInflowMap map_h;
  amrex::Gpu::DeviceVector<StateInflowMap> map_d;
};

/**
 * \brief Physical transverse position along \p d at which state inflow
 *        samples the file for cell index \p i.
 *
 * Beyond a periodic boundary it is the position of the periodic image inside
 * the domain, so that both get the same state whatever the period of the
 * file.  applyStateInflow() and the samplers it reads
 * (inflowPositions()) must use the same positions: both take them from here.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
stateInflowPosition(
  MeshMapEvaluator const& mmap,
  const int d,
  int i,
  amrex::GeometryData const& geom) noexcept
{
  if (geom.isPeriodic(d) != 0) {
    const amrex::Box& domain = geom.Domain();
    const int n = domain.length(d);
    const int r = (i - domain.smallEnd(d)) % n;
    i = domain.smallEnd(d) + ((r < 0) ? r + n : r);
  }
  return x_phys_cc_periodic(mmap, d, i, geom);
}

/**
 * \brief The positions stateInflowPosition() gives along \p d over \p bx, to
 *        obtain samplers or inject turbulence with.
 *
 * Cells beyond a non-periodic boundary are not sampled: they take the
 * position of the last cell inside, so that only what the domain needs of
 * the file is loaded.
 */
inline amrex::Vector<amrex::Real>
inflowPositions(
  MeshMapEvaluator const& mmap,
  const int d,
  amrex::Box const& bx,
  amrex::GeometryData const& geom)
{
  const amrex::Box& domain = geom.Domain();
  const bool periodic = geom.isPeriodic(d) != 0;
  amrex::Vector<amrex::Real> x(bx.length(d));
  for (int i = 0; i < static_cast<int>(x.size()); ++i) {
    int c = bx.smallEnd(d) + i;
    if (!periodic) {
      c = amrex::Clamp(c, domain.smallEnd(d), domain.bigEnd(d));
    }
    x[i] = stateInflowPosition(mmap, d, c, geom);
  }
  return x;
}

/**
 * \brief Impose the sampled state of the (\p idir, \p sgn) face on s_ext.
 *
 * Called by the ext_dir fill functors right after bcnormal, for ghost cell
 * \p iv.  \p sgn = +1 is the low side.  No-op when there are no samplers (no
 * state inflow, or a box away from its faces), the face has no state inflow,
 * \p iv is beyond the domain in a non-periodic transverse direction (as for
 * the injected velocity), its position (stateInflowPosition()) lies outside
 * the file, or the composition is unset (no species from the file, none from
 * bcnormal): the bcnormal values are then kept.
 *
 * With \p TempOnly only s_ext[TEMP] is set, without the EOS or more species
 * than it takes to know that there is a composition.
 */
template <bool TempOnly = false>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
applyStateInflow(
  const StateInflowData& a_sid,
  amrex::IntVect const& iv,
  amrex::GeometryData const& geom,
  MeshMapEvaluator const& mmap,
  const int idir,
  const int sgn,
  amrex::Real s_ext[NVAR]) noexcept
{
#if AMREX_SPACEDIM == 3
  if (a_sid.sampler == nullptr) {
    return;
  }
  const int f = amrex::Orientation(
    idir, (sgn > 0) ? amrex::Orientation::low : amrex::Orientation::high);
  const StateInflowFace& face = a_sid.map->face[f];
  if (face.active == 0) {
    return;
  }
  const amrex::Box& domain = geom.Domain();
  for (const int d : {face.tdir1, face.tdir2}) {
    if (
      (geom.isPeriodic(d) == 0) &&
      (iv[d] < domain.smallEnd(d) || iv[d] > domain.bigEnd(d))) {
      return;
    }
  }
  const auto& sampler = a_sid.sampler[f];
  // One stencil for all the sampled fields
  pele::physics::turbinflow::TurbFileSampler::Stencil st;
  if (!sampler.locate(
        stateInflowPosition(mmap, face.tdir1, iv[face.tdir1], geom),
        stateInflowPosition(mmap, face.tdir2, iv[face.tdir2], geom), st)) {
    return; // outside the file: keep the bcnormal state
  }

  // What the file does not supply stays as bcnormal set it.  scalar() stays
  // within the values of its stencil, so the sampled fields keep the bounds
  // of the file's data
  amrex::Real T =
    (face.temp_s >= 0) ? sampler.scalar(st, face.temp_s) : s_ext[TEMP];
  const amrex::Real rhoinv =
    (s_ext[DENSITY] > 0.0) ? 1.0 / s_ext[DENSITY] : 0.0;
  amrex::Real Y[NUM_SPECIES] = {0.0};
  amrex::Real sumY = 0.0;
  for (int n = 0; n < NUM_SPECIES; ++n) {
    Y[n] = amrex::max(
      (face.spec_s[n] >= 0) ? sampler.scalar(st, face.spec_s[n])
                            : s_ext[FIRSTSPEC + n] * rhoinv,
      amrex::Real(0.0));
    sumY += Y[n];
    if constexpr (TempOnly) {
      if (sumY > 0.0) {
        break;
      }
    }
  }
  if (sumY <= 0.0) {
    return; // no composition to impose: keep the bcnormal state
  }
  s_ext[TEMP] = T;
  if constexpr (!TempOnly) {
    // Sampled and bcnormal species together, or interpolated ones, need not
    // sum to one exactly
    for (auto& y : Y) {
      y /= sumY;
    }

    // EOS in CGS, state in MKS
    namespace m2c = pele::physics::utilities::mks2cgs;
    namespace c2m = pele::physics::utilities::cgs2mks;
    auto eos = pele::physics::PhysicsType::eos();
    amrex::Real rho_cgs = 0.0;
    amrex::Real h_cgs = 0.0;
    amrex::Real P_cgs = m2c::P(a_sid.p_amb);
    eos.PYT2R(P_cgs, Y, T, rho_cgs);
    eos.TY2H(T, Y, h_cgs);
    const amrex::Real rho = c2m::Rho(rho_cgs);
    s_ext[DENSITY] = rho;
    for (int n = 0; n < NUM_SPECIES; ++n) {
      s_ext[FIRSTSPEC + n] = rho * Y[n];
    }
    s_ext[RHOH] = rho * c2m::H(h_cgs);
  }
#else
  amrex::ignore_unused(a_sid, iv, geom, mmap, idir, sgn, s_ext);
#endif
}

/**
 * \brief The boundary fill of ext_dir functor \p F (one with an
 *        m_state_inflow and an m_map_eval), with the state inflow samplers
 *        of each box it fills.
 *
 * TurbInflow::scalar_sampler() loads the part of the file that the positions
 * it is given need, on this rank only, so a sampler is obtained for each box,
 * from the physical transverse positions the functor will sample
 * (stateInflowPosition()).  The samplers go to the device in a stream-ordered
 * buffer.  Their keep handles can go once the kernels are launched: a chunk
 * is only replaced after the device is synchronized.
 *
 * Without state inflow (no map), this is GpuBndryFuncFab<F>.
 */
template <class F>
class StateInflowBndryFunc
{
public:
  StateInflowBndryFunc(
    const F& a_f,
    const StateInflowData& a_sid,
    pele::physics::turbinflow::TurbInflow* a_turb,
    const StateInflowMap* a_map_h)
    : m_f(a_f), m_turb(a_turb), m_map_h(a_map_h)
  {
    m_f.m_state_inflow = a_sid;
  }

  void operator()(
    amrex::Box const& bx,
    amrex::FArrayBox& dest,
    const int dcomp,
    const int numcomp,
    amrex::Geometry const& geom,
    const amrex::Real time,
    const amrex::Vector<amrex::BCRec>& bcr,
    const int bcomp,
    const int orig_comp)
  {
#if AMREX_SPACEDIM == 3
    if (m_f.m_state_inflow.map != nullptr) {
      using Sampler = pele::physics::turbinflow::TurbFileSampler;
      constexpr int nface = 2 * AMREX_SPACEDIM;
      std::array<Sampler, nface> samplers{};
      std::array<std::shared_ptr<const amrex::FArrayBox>, nface> keep;
      bool any = false;
      const amrex::Box& domain = geom.Domain();
      const auto gd = geom.data();
      for (amrex::OrientationIter oit; oit.isValid(); ++oit) {
        const amrex::Orientation ori = oit();
        const int dir = ori.coordDir();
        const StateInflowFace& face = m_map_h->face[ori];
        const bool beyond = ori.isHigh()
                              ? bx.bigEnd(dir) > domain.bigEnd(dir)
                              : bx.smallEnd(dir) < domain.smallEnd(dir);
        if (face.active == 0 || !beyond || !anyExtDir(bcr, ori)) {
          continue;
        }
        samplers[ori] = m_turb->scalar_sampler(
          dir, ori.faceDir(), time,
          inflowPositions(m_f.m_map_eval, face.tdir1, bx, gd),
          inflowPositions(m_f.m_map_eval, face.tdir2, bx, gd), keep[ori]);
        any = true;
      }
      if (any) {
        amrex::Gpu::AsyncArray<Sampler> d_samplers(samplers.data(), nface);
        F f = m_f;
        f.m_state_inflow.sampler = d_samplers.data();
        amrex::GpuBndryFuncFab<F> fill(f);
        fill(bx, dest, dcomp, numcomp, geom, time, bcr, bcomp, orig_comp);
        return;
      }
    }
#endif
    amrex::GpuBndryFuncFab<F> fill(m_f);
    fill(bx, dest, dcomp, numcomp, geom, time, bcr, bcomp, orig_comp);
  }

private:
  static bool anyExtDir(
    const amrex::Vector<amrex::BCRec>& bcr, const amrex::Orientation ori)
  {
    return std::ranges::any_of(bcr, [=](const amrex::BCRec& b) {
      return b.data()[ori] == amrex::BCType::ext_dir;
    });
  }

  F m_f;
  pele::physics::turbinflow::TurbInflow* m_turb = nullptr;
  const StateInflowMap* m_map_h = nullptr;
};

template <typename T>
struct PeleLMCCFillExtDirState
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  int m_do_turbInflow = 0;
  MeshMapEvaluator m_map_eval{}; // defaults to Identity (no mesh mapping)
  StateInflowData m_state_inflow{};
  int m_do_inlet_from_plane = 0;
  int m_inlet_from_plane_dir = -1;
  // When != 0 (peleLM.recycling_mode = full), the pre-loaded ghost value on
  // the recycling face is the complete inflow velocity and is preserved
  // against whatever bcnormal writes to the velocity components there.
  int m_recycling_full = 0;

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirState(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    int do_turbInflow,
    int do_inletFromPlane,
    int inlet_plane_dir,
    int recycling_full,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_do_turbInflow(do_turbInflow),
      m_map_eval(a_map_eval),
      m_do_inlet_from_plane(do_inletFromPlane),
      m_inlet_from_plane_dir(inlet_plane_dir),
      m_recycling_full(recycling_full)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& state,
    const int /*dcomp*/,
    const int numcomp,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    const int ncomp = amrex::min<int>(numcomp, NVAR);
    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if (iv[idir] < domlo[idir]) {
        fillFace(iv, iv_3d, state, ncomp, geom, time, bcr, idir, 1);
      }
      // High
      if (iv[idir] > domhi[idir]) {
        fillFace(iv, iv_3d, state, ncomp, geom, time, bcr, idir, -1);
      }
    }
  }

  // Fill the ext_dir components of ghost cell iv beyond the (idir, sgn)
  // face. sgn = +1 is the low side, -1 the high side. bcnormal returns
  // every state component at once, so it is called once per face and its
  // result is copied into each component that has an ext_dir BC there.
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void fillFace(
    const amrex::IntVect& iv,
    const amrex::IntVectND<3>& iv_3d,
    amrex::Array4<amrex::Real> const& state,
    const int ncomp,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int idir,
    const int sgn) const
  {
    const int bcidx = (sgn > 0) ? idir : idir + AMREX_SPACEDIM;

    bool any_ext_dir = false;
    for (int n = 0; n < ncomp; ++n) {
      any_ext_dir =
        any_ext_dir || (bcr[n].data()[bcidx] == amrex::BCType::ext_dir);
    }
    if (!any_ext_dir) {
      return;
    }

    amrex::Real s_ext[NVAR] = {0.0};

    // If using TurbInflow or inlet_from_plane, pass in the sampled data.
    // User can overwrite or increment, as needed. In full recycling
    // mode the pre-loaded value is the complete inflow velocity and is
    // kept regardless of what bcnormal does to it.
    bool keep_recycled[NVAR] = {false};
    // Only pre-load the sampled velocity on a face where every velocity
    // component is ext_dir (an inflow face). On a slip wall only the normal
    // component is ext_dir and fillTurbInflow never zeroes those ghost cells,
    // so the ghost value is whatever the allocation left there.
    bool all_vel_ext_dir = true;
    for (int n = VELX; n < amrex::min<int>(ncomp, DENSITY); ++n) {
      all_vel_ext_dir =
        all_vel_ext_dir && (bcr[n].data()[bcidx] == amrex::BCType::ext_dir);
    }
    if (
      (m_do_turbInflow != 0 && all_vel_ext_dir) ||
      ((m_do_inlet_from_plane != 0) && (idir == m_inlet_from_plane_dir))) {
      for (int n = VELX; n < amrex::min<int>(ncomp, DENSITY); ++n) {
        if (bcr[n].data()[bcidx] != amrex::BCType::ext_dir) {
          continue;
        }
        if (!isnan(state(iv, VELX + n))) { // During fillcoarsepatch, get here
                                           // with nan. TODO: find a better fix
          s_ext[VELX + n] = state(iv, VELX + n);
          keep_recycled[n] = (m_recycling_full != 0) &&
                             (m_do_inlet_from_plane != 0) &&
                             (idir == m_inlet_from_plane_dir);
        } else {
          s_ext[VELX + n] = 0;
        }
      }
    }

    amrex::Real x[AMREX_SPACEDIM];
    pelelm_bc_face_x(iv, idir, sgn, geom, m_map_eval, x);

    // Get the state in the first cell in the domain
    auto iv_in = iv_3d;
    iv_in[idir] = iv_in[idir] + sgn;
    const auto s_in = state.cellData(iv_in[0], iv_in[1], iv_in[2]);

    // bcnormal() is defined in pelelmex_prob.H in problem directory in /Exec
    T::bcnormal(x, s_in, s_ext, idir, sgn, time, geom, *lprobparm, lpmfdata);
    applyStateInflow(m_state_inflow, iv, geom, m_map_eval, idir, sgn, s_ext);

    for (int n = 0; n < ncomp; ++n) {
      if (
        (bcr[n].data()[bcidx] == amrex::BCType::ext_dir) && !keep_recycled[n]) {
        state(iv, n) = s_ext[n];
      }
    }
  }
};

template <typename T>
struct PeleLMCCFillExtDirAux
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirAux(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& aux,
    const int /*dcomp*/,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {
    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

#if AMREX_SPACEDIM == 2
    auto aux_ext = aux.cellData(iv[0], iv[1], 0);
#else
    auto aux_ext = aux.cellData(iv[0], iv[1], iv[2]);
#endif

    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {

      // Low
      for (int n = 0; n < m_nAux; ++n) {

        // Get current state component BC
        const int* bc = bcr[n].data();

        if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {
          amrex::Real x[AMREX_SPACEDIM];
          pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);
          // bcnormal_aux() is defined in pelelmex_prob.H in problem directory
          // in /Exec
          T::bcnormal_aux(
            x, aux_ext, idir, 1, time, geom, *lprobparm, lpmfdata);
        }
      }
      // High
      for (int n = 0; n < m_nAux; ++n) {

        // Get current state component BC
        const int* bc = bcr[n].data();

        if (
          (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
          (iv[idir] > domhi[idir])) {
          amrex::Real x[AMREX_SPACEDIM];
          pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);
          T::bcnormal_aux(
            x, aux_ext, idir, -1, time, geom, *lprobparm, lpmfdata);
        }
      }
    }
  }
};

template <typename T>
struct PeleLMCCFillExtDirSpec
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};
  StateInflowData m_state_inflow{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirSpec(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& rhoY,
    const int dcomp,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Faces this ghost cell lies beyond on which each species has an ext_dir
    // BC, as a bit mask (bit 2*idir for the low side, 2*idir+1 for the high
    // side). Species usually share one mask, but they can differ, e.g. for
    // charged species under electrode BCs.
    int mask[NUM_SPECIES];
    for (int n = 0; n < NUM_SPECIES; ++n) {
      mask[n] = 0;
      for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
        if (
          (iv[idir] < domlo[idir]) &&
          (bcr[n].data()[idir] == amrex::BCType::ext_dir)) {
          mask[n] |= 1 << (2 * idir);
        } else if (
          (iv[idir] > domhi[idir]) &&
          (bcr[n].data()[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir)) {
          mask[n] |= 1 << (2 * idir + 1);
        }
      }
    }

    // bcnormal handles all the state components at once, so it is called
    // once per face for each distinct mask, and its result is copied into
    // every species with that mask. Each mask keeps its own s_ext history
    // across the faces of a corner ghost cell, exactly as a per-species
    // loop would, since bcnormal may use its input (e.g. as an initial
    // guess) or leave some entries untouched on a given face.
    for (int n = 0; n < NUM_SPECIES; ++n) {
      bool seen = (mask[n] == 0);
      for (int k = 0; k < n && !seen; ++k) {
        seen = (mask[k] == mask[n]);
      }
      if (seen) {
        continue;
      }

      amrex::Real s_ext[NVAR] = {0.0};

      for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
        int sgn = 0;
        if (((mask[n] >> (2 * idir)) & 1) != 0) {
          sgn = 1;
        } else if (((mask[n] >> (2 * idir + 1)) & 1) != 0) {
          sgn = -1;
        } else {
          continue;
        }

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, sgn, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + sgn;
        const auto s_in = rhoY.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(
          x, s_in, s_ext, idir, sgn, time, geom, *lprobparm, lpmfdata);
        applyStateInflow(
          m_state_inflow, iv, geom, m_map_eval, idir, sgn, s_ext);

        for (int k = n; k < NUM_SPECIES; ++k) {
          if (mask[k] == mask[n]) {
            rhoY(iv, dcomp + k) = s_ext[FIRSTSPEC + k];
          }
        }
      }
    }
  }
};

template <typename T>
struct PeleLMCCFillExtDirDens
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};
  StateInflowData m_state_inflow{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirDens(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& state,
    const int dcomp,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Get the first species component BC
    const int* bc = bcr->data();

    // bcnormal handles all the state components at once
    amrex::Real s_ext[NVAR] = {0.0};

    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + 1;
        const auto s_in = state.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, 1, time, geom, *lprobparm, lpmfdata);
        applyStateInflow(m_state_inflow, iv, geom, m_map_eval, idir, 1, s_ext);

        state(iv, dcomp) = s_ext[DENSITY];

        // High
      } else if (
        (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
        (iv[idir] > domhi[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] - 1;
        const auto s_in = state.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, -1, time, geom, *lprobparm, lpmfdata);
        applyStateInflow(m_state_inflow, iv, geom, m_map_eval, idir, -1, s_ext);

        state(iv, dcomp) = s_ext[DENSITY];
      }
    }
  }
};

template <typename T>
struct PeleLMCCFillExtDirRhoH
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirRhoH(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& rhoH,
    const int /*dcomp*/,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Get the first species component BC
    const int* bc = bcr->data();

    // bcnormal handles all the state components at once
    amrex::Real s_ext[NVAR] = {0.0};

    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + 1;
        const auto s_in = rhoH.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, 1, time, geom, *lprobparm, lpmfdata);

        rhoH(iv) = s_ext[RHOH];

        // High
      } else if (
        (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
        (iv[idir] > domhi[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] - 1;
        const auto s_in = rhoH.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, -1, time, geom, *lprobparm, lpmfdata);

        rhoH(iv) = s_ext[RHOH];
      }
    }
  }
};

template <typename T>
struct PeleLMCCFillExtDirTemp
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};
  StateInflowData m_state_inflow{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirTemp(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& state,
    const int dcomp,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Get the first species component BC
    const int* bc = bcr->data();

    // bcnormal handles all the state components at once
    amrex::Real s_ext[NVAR] = {0.0};
    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + 1;
        const auto s_in = state.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, 1, time, geom, *lprobparm, lpmfdata);
        applyStateInflow<true>(
          m_state_inflow, iv, geom, m_map_eval, idir, 1, s_ext);

        state(iv, dcomp) = s_ext[TEMP];

        // High
      } else if (
        (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
        (iv[idir] > domhi[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] - 1;
        const auto s_in = state.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, -1, time, geom, *lprobparm, lpmfdata);
        applyStateInflow<true>(
          m_state_inflow, iv, geom, m_map_eval, idir, -1, s_ext);

        state(iv, dcomp) = s_ext[TEMP];
      }
    }
  }
};

#ifdef PELE_USE_PLASMA
template <typename T>
struct PeleLMCCFillExtDirnE
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirnE(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& nE,
    const int /*dcomp*/,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Get the first species component BC
    const int* bc = bcr->data();

    // bcnormal handles all the state components at once
    amrex::Real s_ext[NVAR] = {0.0};

    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + 1;
        const auto s_in = nE.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, 1, time, geom, *lprobparm, lpmfdata);

        nE(iv) = s_ext[NE];

        // High
      } else if (
        (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
        (iv[idir] > domhi[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] - 1;
        const auto s_in = nE.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, -1, time, geom, *lprobparm, lpmfdata);

        nE(iv) = s_ext[NE];
      }
    }
  }
};
#endif

#ifdef PELE_USE_PLASMA
template <typename T>
struct PeleLMCCFillExtDirPhiV
{

  ProbParm const* lprobparm;
  pele::physics::PMF::PmfData::DataContainer const* lpmfdata;
  const int m_nAux;
  MeshMapEvaluator m_map_eval{};

  AMREX_GPU_HOST
  constexpr PeleLMCCFillExtDirPhiV(
    ProbParm const* a_prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* a_pmf_data,
    int a_nAux,
    const MeshMapEvaluator& a_map_eval = MeshMapEvaluator{})
    : lprobparm(a_prob_parm),
      lpmfdata(a_pmf_data),
      m_nAux(a_nAux),
      m_map_eval(a_map_eval)
  {
  }

  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& iv,
    amrex::Array4<amrex::Real> const& phiV,
    const int dcomp,
    const int /*numcomp*/,
    amrex::GeometryData const& geom,
    const amrex::Real time,
    const amrex::BCRec* bcr,
    const int /*bcomp*/,
    const int /*orig_comp*/) const
  {

    // Get geometry data
    const int* domlo = geom.Domain().loVect();
    const int* domhi = geom.Domain().hiVect();

    // Get a 3D version of iv to access first cell in domain
    auto iv_3d = amrex::IntVectND<3>(0);
    AMREX_D_TERM(iv_3d[0] = iv[0];, iv_3d[1] = iv[1];, iv_3d[2] = iv[2];);

    // Get the first species component BC
    const int* bc = bcr->data();

    // bcnormal handles all the state components at once
    amrex::Real s_ext[NVAR] = {0.0};

    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
      // Low
      if ((bc[idir] == amrex::BCType::ext_dir) and (iv[idir] < domlo[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, 1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] + 1;
        const auto s_in = phiV.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, 1, time, geom, *lprobparm, lpmfdata);

        phiV(iv, dcomp) = s_ext[PHIV];

        // High
      } else if (
        (bc[idir + AMREX_SPACEDIM] == amrex::BCType::ext_dir) and
        (iv[idir] > domhi[idir])) {

        amrex::Real x[AMREX_SPACEDIM];
        pelelm_bc_face_x(iv, idir, -1, geom, m_map_eval, x);

        // Get the state on the first cell in the domain
        auto iv_in = iv_3d;
        iv_in[idir] = iv_in[idir] - 1;
        const auto s_in = phiV.cellData(iv_in[0], iv_in[1], iv_in[2]);

        // bcnormal() is defined in pelelmex_prob.H in problem directory in
        // /Exec
        T::bcnormal(x, s_in, s_ext, idir, -1, time, geom, *lprobparm, lpmfdata);

        phiV(iv, dcomp) = s_ext[PHIV];
      }
    }
  }
};
#endif

//
// A dummy function because FillPatch requires something to exist for filling
// dirichlet boundary conditions, even if we know we cannot have an ext_dir BC.
// u_mac BCs are only either periodic (amrex::BCType::int_dir) or first order
// extrapolation (amrex::BCType::foextrap).
//
struct umacFill
{
  AMREX_GPU_DEVICE
  void operator()(
    const amrex::IntVect& /*iv*/,
    amrex::Array4<amrex::Real> const& /*dummy*/,
    const int /*dcomp*/,
    const int numcomp,
    amrex::GeometryData const& /*geom*/,
    const amrex::Real /*time*/,
    const amrex::BCRec* bcr,
    const int bcomp,
    const int /*orig_comp*/) const
  {
    // Abort if this function is expected to fill an ext_dir BC.
    for (int n = bcomp; n < bcomp + numcomp; ++n) {
      const amrex::BCRec& bc = bcr[n];
      if (
        AMREX_D_TERM(
          bc.lo(0) == amrex::BCType::ext_dir ||
            bc.hi(0) == amrex::BCType::ext_dir,
          || bc.lo(1) == amrex::BCType::ext_dir ||
            bc.hi(1) == amrex::BCType::ext_dir,
          || bc.lo(2) == amrex::BCType::ext_dir ||
            bc.hi(2) == amrex::BCType::ext_dir)) {
        amrex::Abort("PeleLM::umacFill: umac should not have BCType::ext_dir");
      }
    }
  }
};
#endif
