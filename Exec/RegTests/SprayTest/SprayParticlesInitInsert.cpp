
#include "SprayInjection.H"
#include "pelelmex_prob.H"

bool
SprayParticleContainer::injectParticles(
  amrex::Real /*time*/,
  amrex::Real /*dt*/,
  int /*nstep*/,
  int /*lev*/,
  int /*finest_level*/)
{
  return false;
}

void
SprayParticleContainer::InitSprayParticles(const bool init_parts)
{
  const int level = 0;
  // Read on a restart too, where the particles come from the checkpoint:
  // the same inputs restart the run, and amrex.abort_on_unused_inputs
  // would reject them unread
  amrex::ParmParse pp("prob");
  int numRedist = -1;
  amrex::IntVect partNum(AMREX_D_DECL(100, 100, 100));
  // Find the number of redistributions during particle initialization
  pp.query("init_redist", numRedist);
  pp.query("num_particles", partNum);
  amrex::RealVect partVel;
  std::array<amrex::Real, AMREX_SPACEDIM> pvel = {0.0};
  pp.query<amrex::Real>("part_vel", pvel);
  for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
    partVel[dir] = pvel[dir];
  }
  amrex::Real partDia, partTemp;
  pp.get("part_dia", partDia);
  pp.get("part_temp", partTemp);
  if (!init_parts) {
    return;
  }
  std::array<amrex::Real, SPRAY_FUEL_NUM> partY = {0.0};
  partY[0] = 1.;
  uniformSprayInit(
    partNum, partVel, partDia, partTemp, partY.begin(), level, numRedist);
}
