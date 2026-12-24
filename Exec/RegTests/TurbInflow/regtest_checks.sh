#!/usr/bin/env bash
# The turbulent-inflow tests that are more than one run of an input
# (Tests/CMakeLists.txt registers them; each runs in its own directory):
#
#   file        the HIT turbulence file the cases inject (TurbFileHIT/TurbTEST),
#               made with PelePhysics' generator (gen_hit_ic.py, PeleTurb)
#   overlap     two overlapping injections of the same file give the field
#               of one (input.3d_twoInjsOverlap against input.3d)
#   constantmap the injected field follows physical, not computational,
#               transverse positions: a ConstantMap run against its unmapped
#               reference (same physical mesh), plane by plane and field by
#               field
#   roundtrip   a turbulence file extracted from a mesh-mapped run (its
#               inflow ghost layer) reproduces the source planes on the same
#               mesh, and on a uniform mesh and a refined level the source
#               interpolated at the physical positions
#   covo        inflow from a periodic run's plot file and from its planes
#               (PeriodicCases: a convected vortex)
#   state       temperature and species from a file's scalar fields: uniform and
#               tanh meshes, two levels, a file with temp only, walls or
#               periodic in x with a file non-periodic in x, and the flag off
#
# Usage: regtest_checks.sh <test> <PeleLMeX-TurbInflow> <PeleLMeX-PeriodicCases>
# <PeleTurb> <fcompare>, the executables as arguments so that CI's ctest_targets.py
# finds them in the test command. Environment (set by the test): MPI (the
# MPI launcher with its options) and POSTFLAGS (MPIEXEC_POSTFLAGS), both
# empty without MPI; OPTS (run-time options for every run: FPE traps,
# unused-input abort), PYTHON, SRC (this directory), COVO_SRC
# (PeriodicCases), TURBGEN (the generator's directory).
set -euo pipefail

RUN="${MPI} $2 ${POSTFLAGS}"
COVO_RUN="${MPI} $3 ${POSTFLAGS}"
PELETURB="$4"
FCOMPARE="$5"

# Every run: one initial iteration. OPTS has plot and checkpoint files off
# (PELE_TESTING_RUNTIME_OPTIONS): a run that needs a plot file asks for it.
init="peleLM.num_init_iter=1"

# The inputs, by name in the test directory: some include others by a path
# relative to where the run starts (FILE = input.3d)
ln -sf "${SRC}"/input.3d* "${COVO_SRC}"/input.3d_CoVo* .

case "$1" in
file)
  rm -rf TurbFileHIT TurbTEST hit_ic_*
  "${PYTHON}" "${TURBGEN}/gen_hit_ic.py" -k0 4 -N 32 -Nk 256
  "${PELETURB}" "${TURBGEN}/input" hit_file=hit_ic_4_32.dat input_ncell=32 \
    amrex.abort_on_unused_inputs=1
  mkdir TurbFileHIT
  mv TurbTEST TurbFileHIT/
  ;;
overlap)
  rm -rf plt* pltoverlap*
  run="${OPTS} ${init} amr.n_cell=32 32 32 amr.max_step=2 amr.plot_int=2"
  ${RUN} "input.3d" ${run}
  # The overlapping injections leave inputs of the single one unread
  ${RUN} "input.3d_twoInjsOverlap" ${run} amrex.abort_on_unused_inputs=0
  "${FCOMPARE}" plt00002 pltoverlap00002
  ;;
constantmap)
  rm -rf pltCM_* pltCMref_* planeCM*
  ${RUN} "input.3d_ConstantMap" ${OPTS} ${init} \
    amr.plot_int=2 amr.plot_file=pltCM_
  ${RUN} "input.3d_ConstantMap_ref" ${OPTS} ${init} \
    amr.plot_int=2 amr.plot_file=pltCMref_
  "${PYTHON}" "${SRC}/compare_inflow_plane.py" planeCMref_000001 planeCM_000001 \
    --map constant --beta 2 --require 0.99
  # Every mapped operator to round-off, the derives included (gradp up to
  # its known fac scaling)
  "${PYTHON}" "${SRC}/../MeshMappingConvergence/compare_plotfiles.py" \
    pltCMref_00002 pltCM_00002 --fac 2,1,1 --tol 1e-10
  ;;
roundtrip)
  rm -rf ghostTanh_* ghostRT_* ghostXM_* ghostRTamr_* TurbTanhRT
  ${RUN} "input.3d_TanhStretch_gen" ${OPTS} ${init}
  "${PELETURB}" type=diag_frame_planes ofile=TurbTanhRT \
    ifiles=$(ls -d ghostTanh_*) normal=2 level=0 periodicity="0 1 0" \
    geometry.mesh_mapping=TanhStretchMap TanhStretchMap.beta="2.0 0.0 0.0"
  # Same mesh: the source planes to round-off
  ${RUN} "input.3d_TanhStretch_rt" ${OPTS} ${init}
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRT_000002 \
    --tol 1e-12
  # Uniform mesh: the source interpolated in the file's Xi at the physical
  # cell centres
  ${RUN} "input.3d_Uniform_xmap" ${OPTS} ${init}
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostXM_000002 \
    --source-map tanh --beta 2.0 --tol 1e-10
  # Two levels, the inflow face refined: level 0 exact, level 1 interpolated
  ${RUN} "input.3d_TanhStretch_rt_amr" ${OPTS} ${init}
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRTamr_000002 \
    --tol 1e-12
  "${PYTHON}" "${SRC}/check_inflow_roundtrip.py" ghostTanh_000002 ghostRTamr_000002 \
    --level 1 --source-map tanh --target-map tanh --beta 2.0 --tol 1e-10
  ;;
covo)
  rm -rf plt* oplane PltInflow PlaneInflow
  # The initial plot file (plt00000) and planes every 5 steps (the input's
  # turbinflowplane diagnostic), enough for the plane-fed run's 20 steps
  ${COVO_RUN} "input.3d_CoVo_InflowGen" ${OPTS} amr.max_step=30 amr.plot_int=100000
  "${PELETURB}" type=periodic_plt ofile=PltInflow ifile=plt00000 normal=0 \
    level=1 periodicity="1 1 1"
  "${PELETURB}" type=diag_frame_planes ofile=PlaneInflow \
    ifiles=$(ls -d oplane/plt*) normal=0 level=0 periodicity="1 1 1"
  ${COVO_RUN} "input.3d_CoVo_PlaneInput" ${OPTS} amr.max_step=20 \
    amrex.abort_on_unused_inputs=0
  ${COVO_RUN} "input.3d_CoVo_PltInput" ${OPTS} amr.max_step=20 \
    amrex.abort_on_unused_inputs=0
  ;;
state)
  rm -rf TurbState TurbStateNPx TurbStateT ghostStateAmr_* ghostStateT_* ghostState_* ghostStateMap_* ghostStateWall_* \
    ghostStatePer_* ghostStateOff_*
  "${PYTHON}" "${SRC}/state_inflow_test.py" make TurbFileHIT/TurbTEST TurbState
  "${PYTHON}" "${SRC}/state_inflow_test.py" make TurbFileHIT/TurbTEST \
    TurbStateNPx --nonperiodic-x
  ${RUN} "input.3d_StateInflow" ${OPTS}
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostState_
  ${RUN} "input.3d_StateInflow" ${OPTS} \
    geometry.mesh_mapping=TanhStretchMap TanhStretchMap.beta="2.0 0.0 0.0" \
    peleLM.ghostPlane.file=ghostStateMap_
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStateMap_ \
    --beta 2.0
  # Two levels, the inflow face refined
  ${RUN} "input.3d_StateInflow" ${OPTS} amr.max_level=1 amr.ref_ratio=2 \
    amr.regrid_int=2 amr.n_error_buf=0 amr.grid_eff=1.0 \
    amr.refinement_indicators=inflowFace amr.inflowFace.max_level=1 \
    "amr.inflowFace.in_box_lo=0.0 0.0 0.0" \
    "amr.inflowFace.in_box_hi=0.01 0.01 0.0025" \
    peleLM.ghostPlane.file=ghostStateAmr_
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStateAmr_
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStateAmr_ --level 1
  # A file with temp only: the mass fractions are bcnormal's (two streams)
  "${PYTHON}" "${SRC}/state_inflow_test.py" make TurbFileHIT/TurbTEST \
    TurbStateT --fields temp
  ${RUN} "input.3d_StateInflow" ${OPTS} turbinflow.lowZ.turb_file=TurbStateT \
    peleLM.ghostPlane.file=ghostStateT_
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStateT_ --fields temp
  # Walls in x, the domain inside the file: the low corner ghost cells lie a
  # quarter of a cell from the file's end (prob_lo x = 0.75 dx).  A file
  # non-periodic in x needs linear interpolation
  npx=(turbinflow.lowZ.turb_file=TurbStateNPx turbinflow.lowZ.interp_type=linear
    "geometry.prob_lo=0.000234375 0.0 0.0"
    "geometry.prob_hi=0.007734375 0.01 0.01" "amr.n_cell=24 32 32")
  ${RUN} "input.3d_StateInflow" ${OPTS} "${npx[@]}" "geometry.is_periodic=0 1 0" \
    "peleLM.lo_bc=SlipWallAdiab Interior Inflow" \
    "peleLM.hi_bc=SlipWallAdiab Interior Outflow" \
    peleLM.ghostPlane.file=ghostStateWall_
  # Linear interpolation: (dx^2/8) f'' of the fields, ~2e-3 here
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStateWall_ --tol 3e-3
  # The same with x periodic: a corner ghost cell sampled at its own position,
  # not at its periodic image's, would abort (too close to the file's end)
  ${RUN} "input.3d_StateInflow" ${OPTS} "${npx[@]}" \
    peleLM.ghostPlane.file=ghostStatePer_
  "${PYTHON}" "${SRC}/state_inflow_test.py" check ghostStatePer_ --tol 3e-3
  # State inflow off: the file's scalars are not read, bcnormal's state stays
  ${RUN} "input.3d_StateInflow" ${OPTS} peleLM.turbinflow_state=0 \
    peleLM.ghostPlane.file=ghostStateOff_
  "${PYTHON}" "${SRC}/state_inflow_test.py" unset ghostStateOff_
  ;;
*)
  echo "regtest_checks.sh: unknown test '$1'" >&2
  exit 2
  ;;
esac
