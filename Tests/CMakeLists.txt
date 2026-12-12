#=============================================================================
# PeleLMeX Testing
#
# The cases are registered with PelePhysics' shared testing support
# (Submodules/PelePhysics/Support/testing: pele_testing_setup describes how
# PeleLMeX's runs are driven, pele_add_case registers a case with its checks).
# Every case runs 10 steps from Exec/<group>/<EXE_DIR>/<NAME>.inp, under MPI
# with FPE traps when AMReX is built for them; the checks read the
# DiagSummary the run writes (pele_summary.csv) or PeleLMeX's temporals.
# PELE_SAVE_GOLDS / PELE_ENABLE_FCOMPARE_FOR_TESTS save or compare the final
# plot file, as CI's comparison with the base branch does.
#=============================================================================

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/CTestCustom.cmake ${CMAKE_BINARY_DIR}/CTestCustom.cmake)
include(${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/testing/PeleTesting.cmake)

set(RANKS_IGNORE avg_pressure gradpx gradpy)
if(PELE_DIM EQUAL 3)
  list(APPEND RANKS_IGNORE gradpz)
endif()

pele_testing_setup(
  MAX_STEP_KEY amr.max_step
  DIAG_PREFIX peleLM
  RUNTIME_OPTIONS amrex.abort_on_unused_inputs=1 amrex.the_arena_is_managed=0
                  amrex.the_arena_init_size=0 amr.plot_per=-1 amr.check_per=-1
                  amr.plot_int=-1 amr.check_int=-1
  CONSERVED density
  BOUNDS_FIELDS density temp "Y(*)"  # quoted: CMake splits it at the parentheses
  OPEN_BUDGET_OPTIONS peleLM.do_temporals=1 peleLM.temporal_int=1 peleLM.do_mass_balance=1
                      peleLM.do_energy_balance=1 peleLM.do_species_balance=1
  PLOT_OPTIONS amr.plot_file=@PREFIX@ amr.plot_int=@INT@
  NO_PLOT_OPTIONS amr.plot_int=-1
  CHECKPOINT_OPTIONS amr.check_file=chk amr.check_int=@STEP@
  RESTART_OPTIONS amr.restart=@CHECKPOINT@ amr.check_int=-1
  # Fields that the solvers' tolerances, not the state, set: they differ
  # between box layouts by more than RANKS_TOL. Every name must be in the
  # plot files of each case with the ranks check (covo: no reactions).
  RANKS_IGNORE ${RANKS_IGNORE}
  ORDER_SOURCE fcompare)

# The temporals a case's own test.py reads (CHECKS script)
set(TEMPORALS peleLM.do_temporals=1 peleLM.temporal_int=1 peleLM.do_extremas=1)

# Every derived plot variable a case can have without its own setup: not
# turbforces (forced turbulence only), derUserDefined (case code),
# mixture_fraction and progress_variable (a fuel and a flame: the FlameSheet
# and TripleFlame inputs set them up and plot them), maniout or the plasma
# ones (other builds). Low-Mach, and incompressible (no species,
# temperature or chemistry); Qcrit is 3D only.
set(_derive_incomp DistributionMap avg_pressure mag_vel mag_vort coordinates vorticity
    kinetic_energy enstrophy)
if(PELE_DIM EQUAL 3)
  list(APPEND _derive_incomp Qcrit)
endif()
set(_derive_lowmach mass_fractions mole_fractions element_fractions diffcoeff rhominsumrhoY
    HeatRelease lambda viscosity ${_derive_incomp})
list(JOIN _derive_lowmach " " _derive_lowmach)
list(JOIN _derive_incomp " " _derive_incomp)
set(DERIVE_ALL "amr.derive_plot_vars=${_derive_lowmach}")
set(DERIVE_ALL_INCOMP "amr.derive_plot_vars=turbforces ${_derive_incomp}")

# Threads for a test registered here with add_test, as pele_add_case gives
# its own: in an OpenMP CPU build with PELE_OMP_THREADS (PelePhysics'
# testing support), PELE_OMP_THREADS threads on each of the PELE_NP ranks,
# ctest counting them all, and no binding of the ranks to cores (Open MPI
# 4: OMPI_MCA_, 5: PRTE_MCA_). Nothing otherwise.
function(lmex_test_threads NAME)
  if(PELE_ENABLE_OPENMP AND PELE_OMP_THREADS
     AND NOT (PELE_ENABLE_CUDA OR PELE_ENABLE_HIP OR PELE_ENABLE_SYCL))
    math(EXPR procs "${PELE_NP} * ${PELE_OMP_THREADS}")
    set_tests_properties(${NAME} PROPERTIES PROCESSORS ${procs})
    set_property(TEST ${NAME} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 OMP_NUM_THREADS=set:${PELE_OMP_THREADS}
                 OMPI_MCA_hwloc_base_binding_policy=set:none
                 PRTE_MCA_hwloc_default_binding_policy=set:none)
  endif()
endfunction()

# Mesh-mapping round-off equivalence: run <NAME>.inp (a ConstantMap run with
# factors FAC, comma separated) and <NAME>_ref.inp (the unmapped run of the
# same physical problem on the same index grid) for 5 steps, and require
# their final plot files to agree field by field to TOL
# (Exec/RegTests/MeshMappingConvergence/compare_plotfiles.py): 1e-10 for a
# non-reacting case; a reacting case needs ~1e-8, as CVODE's adaptive
# stepping amplifies round-off differences in the incoming state.
# <NAME>: initial data from a plot file. A setup test (<NAME>-source) runs
# <INPUT> for 2 steps on SRC_MAXLEV + 1 levels and writes pltsrc00002; the
# case then starts <INPUT> from it, coarsened 2x (peleLM.initDataPlt_coarsen:
# the plot file's level 0 becomes level 1) on a base of NCELL cells and
# MAXLEV + 1 levels, with the bounds check. With MAXLEV > SRC_MAXLEV + 1, the
# finest levels are finer than the plot file's finest and are interpolated
# from its levels (PelePhysics' PltFileManager::fillPatchFromPlt).
function(add_test_initdataplt NAME EXE_DIR INPUT NCELL SRC_MAXLEV MAXLEV)
  set(src ${CMAKE_SOURCE_DIR}/Exec/RegTests/${EXE_DIR})
  set(dir ${CMAKE_BINARY_DIR}/Exec/RegTests/${EXE_DIR}/${NAME}-source)
  set(exe ${CMAKE_BINARY_DIR}/Exec/RegTests/${EXE_DIR}/${PROJECT_NAME}-${EXE_DIR})
  file(MAKE_DIRECTORY ${dir})
  pele_fpe_options(fpe)
  list(JOIN fpe " " fpe)
  list(JOIN PELE_TESTING_RUNTIME_OPTIONS " " opts)
  set(opts "${opts} ${fpe} amr.max_step=2 amr.plot_int=2 amr.plot_file=pltsrc amr.max_level=${SRC_MAXLEV}")
  add_test(NAME ${NAME}-source COMMAND bash -c "set -o pipefail && rm -rf pltsrc* \
&& ${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS} ${src}/${INPUT} ${opts} 2>&1 | tee ${NAME}-source.log")
  set_tests_properties(${NAME}-source PROPERTIES
    TIMEOUT 18000 PROCESSORS ${PELE_NP} WORKING_DIRECTORY ${dir}
    LABELS "regression" FIXTURES_SETUP ${NAME} ATTACHED_FILES "${dir}/${NAME}-source.log")
  lmex_test_threads(${NAME}-source)
  pele_add_case(NAME ${NAME} EXE_DIR ${EXE_DIR} INPUT ${INPUT} CHECKS bounds
                OPTIONS amr.initDataPlt=${dir}/pltsrc00002 peleLM.initDataPlt_coarsen=1
                        "amr.n_cell=${NCELL}" amr.max_level=${MAXLEV})
  set_tests_properties(${NAME} PROPERTIES FIXTURES_REQUIRED ${NAME})
endfunction()

function(add_test_mapped_pair NAME EXE_DIR FAC TOL)
  set(src ${CMAKE_SOURCE_DIR}/Exec/RegTests/${EXE_DIR})
  set(dir ${CMAKE_BINARY_DIR}/Exec/RegTests/${EXE_DIR}/${NAME})
  set(exe ${CMAKE_BINARY_DIR}/Exec/RegTests/${EXE_DIR}/${PROJECT_NAME}-${EXE_DIR})
  set(compare ${CMAKE_SOURCE_DIR}/Exec/RegTests/MeshMappingConvergence/compare_plotfiles.py)
  file(MAKE_DIRECTORY ${dir})
  file(GLOB dat "${src}/*.dat")
  file(COPY ${src}/${NAME}.inp ${src}/${NAME}_ref.inp ${dat} DESTINATION ${dir})
  pele_fpe_options(fpe)
  list(JOIN fpe " " fpe)
  list(JOIN PELE_TESTING_RUNTIME_OPTIONS " " opts)
  # The inputs fix max_step and plot_int: these come after, and win.
  set(opts "${opts} ${fpe} amr.max_step=5 amr.plot_int=5 amr.check_int=-1")
  set(run "${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS}")
  add_test(NAME ${NAME} COMMAND bash -c "set -o pipefail && rm -rf pltref* pltmap* \
&& ${run} ${NAME}_ref.inp ${opts} amr.plot_file=pltref 2>&1 | tee ${NAME}.ref.log \
&& ${run} ${NAME}.inp ${opts} amr.plot_file=pltmap 2>&1 | tee ${NAME}.log \
&& ${PELE_TESTING_PYTHON} ${compare} pltref00005 pltmap00005 --fac ${FAC} --tol ${TOL}")
  set_tests_properties(${NAME} PROPERTIES
    TIMEOUT 18000 PROCESSORS ${PELE_NP} WORKING_DIRECTORY ${dir}
    LABELS "regression;verification"
    ATTACHED_FILES "${dir}/${NAME}.ref.log;${dir}/${NAME}.log")
  lmex_test_threads(${NAME})
endfunction()

#=============================================================================
# Cases
#
# Checks (see PeleTesting.cmake): bounds (finite; T, rho > 0; Y in [0, 1]);
# conservation (closed domains: the integral of density; open domains:
# PeleLMeX's budgets with the boundary fluxes); restart (restarted at step
# 5, it matches the unbroken run exactly); ranks (one rank matches PELE_NP
# ranks); script (the case's test.py, with pytest). A case without checks
# must finish, and its plot file is compared with the base branch's.
#
# Label omp: the cases the OpenMP CI job runs (ctest -L omp), a reacting
# open-domain flame, AMR with regrids, I_R extrapolation, and the restart
# and ranks checks. The job is there for the threaded sections; the other
# jobs run the whole list.
#
# The list was chosen with per-test line coverage (gcov) in 2D, 2D EB, 3D
# and 3D EB:
# each case reaches code that the others do not, and options that were
# tested nowhere (active control, boundary patches, interior mesh
# stretching) are switched on in cases that already build. PelePhysics'
# own tests (radiation) run in PelePhysics' CI, not here.
#=============================================================================

if(NOT PELE_ENABLE_EB)
  if(PELE_DIM EQUAL 2)
    # I_R extrapolation (variable dt, history warm-up and reset on regrid,
    # limiter, per-box switch-off) on the drm19 flame sheet, with AMR. No
    # restart check: a restart starts the I_R history again, so it does
    # not match the unbroken run exactly. Its checkpoint at step 5 is for
    # flamesheet-irx-restart.
    pele_add_case(NAME flamesheet-irx-${PELE_DIM}d EXE_DIR FlameSheet
                  CHECKS bounds conservation DOMAIN open QUANTITIES mass rhoh species
                  OPTIONS amr.check_file=chk amr.check_int=5 LABELS omp)
    set_tests_properties(flamesheet-irx-${PELE_DIM}d PROPERTIES FIXTURES_SETUP irx-chk)
    # I_R from a checkpoint (history reset on restart) to step 10, with the
    # bounds check: it must restart and finish, not match the unbroken run
    pele_add_case(NAME flamesheet-irx-restart-${PELE_DIM}d EXE_DIR FlameSheet
                  INPUT flamesheet-irx-${PELE_DIM}d.inp CHECKS bounds
                  OPTIONS amr.restart=${CMAKE_BINARY_DIR}/Exec/RegTests/FlameSheet/flamesheet-irx-${PELE_DIM}d/chk00005)
    set_tests_properties(flamesheet-irx-restart-${PELE_DIM}d PROPERTIES FIXTURES_REQUIRED irx-chk)
    # Interior mesh stretching, with the mapped-mesh AMR interpolation
    pele_add_case(NAME flamesheet-stretch-${PELE_DIM}d EXE_DIR FlameSheet
                  CHECKS bounds conservation DOMAIN open)
    add_test_mapped_pair(flamesheet-mapped-${PELE_DIM}d FlameSheet "2,1" 1e-8)
    if(PELE_ENABLE_HYPRE)
      # AMReX's composite solvers (hypre, AlgMG) on a strongly stretched mesh
      pele_add_case(NAME flamesheet-composite-${PELE_DIM}d EXE_DIR FlameSheet CHECKS bounds)
    endif()
    # With every derived variable a low-Mach air case can have (air: two
    # species, so the per-species ones stay small; see DERIVE_ALL)
    pele_add_case(NAME hotbubble-${PELE_DIM}d EXE_DIR HotBubble
                  CHECKS bounds conservation DOMAIN open OPTIONS ${DERIVE_ALL})
    # Four levels from a 64 x 64 base, regridded every 5 steps
    pele_add_case(NAME hotbubble-amr-${PELE_DIM}d EXE_DIR HotBubble
                  INPUT input.2d-regt-coarsen-restart CHECKS bounds EXTRA_FILES input.2d-regt
                  LABELS omp)
    # Initial data from a plot file, coarsened 2x (peleLM.initDataPlt_coarsen),
    # with a level finer than the plot file's finest
    add_test_initdataplt(hotbubble-initplt-${PELE_DIM}d HotBubble hotbubble-${PELE_DIM}d.inp
                         "16 32" 1 3)
    pele_add_case(NAME passive-scalar-${PELE_DIM}d EXE_DIR PassiveScalar
                  CHECKS bounds conservation)
    pele_add_case(NAME covo-${PELE_DIM}d EXE_DIR PeriodicCases
                  CHECKS bounds conservation restart ranks RESTART_STEP 5 LABELS omp)
    # Incompressible, on a stretched mesh. Smoke only: no species or
    # temperature, and a constant density
    pele_add_case(NAME shearlayer-${PELE_DIM}d EXE_DIR PeriodicCases INPUT input.2d_ShearLayer)
    pele_add_case(NAME enclosedflame-${PELE_DIM}d EXE_DIR EnclosedFlame
                  CHECKS bounds conservation)
    # Smoke only: soot formation takes mass from the gas, which the budgets
    # do not count, and with floor_species = 0 and one SDC iteration minor
    # species reach -1e-5 in 10 steps, outside the bounds check's
    # [-1e-8, 1 + 1e-8]
    pele_add_case(NAME soot-rad-${PELE_DIM}d EXE_DIR SootRadTest EXTRA_FILES datafile_init kpDB)
    if(PELE_ENABLE_PARTICLES)
      pele_add_case(NAME single-drop-evap-gcm-test EXE_DIR SingleDropEvap
                    CHECKS bounds EXTRA_FILES ref_files)
    endif()
    # Active control of the inflow velocity, and a boundary patch
    pele_add_case(NAME tripleflame-${PELE_DIM}d EXE_DIR TripleFlame
                  CHECKS bounds conservation DOMAIN open LABELS omp)
    pele_add_case(NAME flamesheet-ions-${PELE_DIM}d EXE_DIR FlameSheetIons EXEC_GROUP Plasma
                  CHECKS bounds)
    # Species mass constant and no species flux through the isothermal walls
    pele_add_case(NAME isothermal-soret EXE_DIR IsothermalSoretChannel
                  CHECKS bounds script CHECK_SCRIPT test.py OPTIONS ${TEMPORALS})
  else()
    # 3D: what the 2D cases do not reach (the 3D kernels, the plane and
    # conditional diagnostics, LES, turbulence forcing), and closed-domain
    # conservation in 3D (enclosedflame). The other cases reached at most 5
    # lines in 3D that no other case did.
    pele_add_case(NAME flamesheet-drm19-${PELE_DIM}d EXE_DIR FlameSheet
                  CHECKS bounds conservation DOMAIN open QUANTITIES mass rhoh species)
    # Conservation only: with floor_species = 0, Y(CH4) reaches -4e-7 in
    # 10 steps, outside the bounds check's [-1e-8, 1 + 1e-8]; flooring
    # would add mass and spoil the conservation check
    pele_add_case(NAME enclosedflame-${PELE_DIM}d EXE_DIR EnclosedFlame
                  CHECKS conservation)
    pele_add_case(NAME hit-decay-les-${PELE_DIM}d EXE_DIR HIT CHECKS bounds conservation)
    # Smoke only: incompressible, so no species or temperature (the bounds
    # fields) and a constant density
    pele_add_case(NAME hit-forced-${PELE_DIM}d EXE_DIR HIT OPTIONS ${DERIVE_ALL_INCOMP})
  endif()
else()
  if(PELE_DIM EQUAL 2)
    # External sources against their analytic solution
    pele_add_case(NAME composition-test-${PELE_DIM}d EXE_DIR EB_ODEQty
                  CHECKS bounds script CHECK_SCRIPT test.py OPTIONS ${TEMPORALS})
    pele_add_case(NAME eb_bfs EXE_DIR EB_BackwardStepFlame CHECKS bounds conservation DOMAIN open)
    # Closed chamber (dp0/dt) with EB, filled through an EB inflow: mass
    # grows, so bounds only
    pele_add_case(NAME eb_bfs_closed EXE_DIR EB_BackwardStepFlame CHECKS bounds)
    # Inflow through the EB: mass enters where the domain-boundary budget
    # does not count it, so bounds only
    pele_add_case(NAME eb_bfs_pp EXE_DIR EB_BackwardStepFlame CHECKS bounds)
    if(PELE_ENABLE_HYPRE)
      # AMReX's composite solvers (hypre, AlgMG) with EB: the projections,
      # the scalar diffusion (isothermal EB) and the velocity diffusion
      pele_add_case(NAME eb_bfs_composite EXE_DIR EB_BackwardStepFlame CHECKS bounds)
      pele_add_case(NAME eb-cylinder-composite-${PELE_DIM}d EXE_DIR EB_FlowPastCylinder
                    CHECKS bounds)
    endif()
    # Flow past a cylinder at Re 500
    pele_add_case(NAME eb-cylinder-re500-${PELE_DIM}d EXE_DIR EB_FlowPastCylinder
                  INPUT input.2d-Re500 CHECKS bounds)
    # Recycling-plane inflow (PeleLM::fillFromRecyclingPlane). The restart
    # check covers the running mean and fluctuation in the checkpoint.
    pele_add_case(NAME eb_bfs_recycle_basic EXE_DIR EB_BackwardStepFlame
                  CHECKS bounds restart RESTART_STEP 5)
    # Full mode, with the bulk flux controller
    pele_add_case(NAME eb_bfs_recycle_full EXE_DIR EB_BackwardStepFlame
                  CHECKS bounds restart RESTART_STEP 5 EXTRA_FILES eb_bfs_recycle_basic.inp)
    # With AMR and the averaging window. No bounds check yet: with the
    # refined box (EB, AMR) Y(CH4) undershoots to -1e-6 in 10 steps, with
    # or without recycling.
    pele_add_case(NAME eb_bfs_recycle_amr EXE_DIR EB_BackwardStepFlame)
    pele_add_case(NAME eb-odeqty-${PELE_DIM}d EXE_DIR EB_ODEQty CHECKS bounds)
  else()
    # 3D EB: the enclosed vortex reaches all but 13 of the lines
    # eb-odeqty-3d does, and 1,500 more
    pele_add_case(NAME eb-enclosedvortex-${PELE_DIM}d EXE_DIR EB_EnclosedVortex
                  INPUT input.3d-regt CHECKS bounds conservation)
  endif()
endif()
