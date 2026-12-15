#ifndef PELELMEX_STATEINFLOW_H
#define PELELMEX_STATEINFLOW_H

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <mechanism.H>

// State inflow: the temperature and species mass fractions of an inflow face
// sampled from the scalar fields of its TurbInflow file (SCALARS_V1, see
// PelePhysics/Source/Utility/TurbInflow), imposed on top of bcnormal by the
// ext_dir fill functors (applyStateInflow, PeleLMeX_BCfill.H).  The velocity
// of the same file goes through the usual TurbInflow path.
//
// Recognized scalar names (PeleLMeX plotfile names): temp, Y(<species>).
// Whatever the file supplies replaces the bcnormal value; the rest is kept,
// the mass fractions are normalized, and density, rhoY and rhoH follow from
// the EOS at the ambient pressure.

namespace pele::physics::turbinflow {
struct TurbFileSampler;
} // namespace pele::physics::turbinflow

//! The scalar fields of one face, set up once (PeleLM::initStateInflow)
struct StateInflowFace
{
  int active = 0;
  int tdir1 = 0; //!< Transverse directions, in TurbInflow's order
  int tdir2 = 0;
  int temp_s = -1; //!< Scalar index of temp, -1 if absent
  int nspec_s = 0; //!< Number of species in the file
  //! Scalar index of Y(k), -1 if absent
  amrex::GpuArray<int, NUM_SPECIES> spec_s{};
};

//! Every face, indexed by stateInflowFace()
struct StateInflowMap
{
  amrex::GpuArray<StateInflowFace, 2 * AMREX_SPACEDIM> face{};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
stateInflowFace(const int dir, const bool high) noexcept
{
  return 2 * dir + (high ? 1 : 0);
}

//! What a fill functor needs: null pointers without state inflow
struct StateInflowData
{
  //! Device copy of the face map
  StateInflowMap const* map = nullptr;
  //! Device samplers of the box being filled, one per face (2 *
  //! AMREX_SPACEDIM), set by StateInflowBndryFunc for each box
  pele::physics::turbinflow::TurbFileSampler const* sampler = nullptr;
  amrex::Real p_amb = 0.0; //!< Ambient (thermodynamic) pressure, MKS
};

#endif
