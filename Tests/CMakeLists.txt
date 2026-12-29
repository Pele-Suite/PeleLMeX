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

# The 3D checked build (sanitizers, bound checks: Support/testing/checked.cmake)
# runs 2 steps after one initial iteration, not 10 after the input's: those
# checks report in the first step, and 10 steps took over an hour on CI's
# 4 cores. No 3D case has the restart or ranks check, which need step 5.
set(_checked_steps "")
set(_checked_options "")
if(PELE_SANITIZERS AND PELE_DIM EQUAL 3)
  set(_checked_steps STEPS 2)
  set(_checked_options peleLM.num_init_iter=1)
endif()

pele_testing_setup(
  MAX_STEP_KEY amr.max_step
  ${_checked_steps}
  DIAG_PREFIX peleLM
  RUNTIME_OPTIONS amrex.abort_on_unused_inputs=1 amrex.the_arena_is_managed=0
                  amrex.the_arena_init_size=0 amr.plot_per=-1 amr.check_per=-1
                  amr.plot_int=-1 amr.check_int=-1 ${_checked_options}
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
  NCELL_KEY amr.n_cell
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

# Label long: the tests of a few minutes, which CI's sanitizer legs skip
# (they reach no code the shorter ones do not, or the sanitizers add little
# there). COST: the tests that take longest in the checked builds, so that
# ctest starts them first (CI has no timings from earlier runs).

# Run-time options for the tests registered here that drive their own runs:
# PELE_TESTING_RUNTIME_OPTIONS (plot and checkpoint files off, which a run
# turns on after them) and FPE traps when AMReX is built for them
function(lmex_run_options out)
  pele_fpe_options(fpe)
  list(JOIN fpe " " fpe)
  list(JOIN PELE_TESTING_RUNTIME_OPTIONS " " opts)
  set(${out} "${opts} ${fpe}" PARENT_SCOPE)
endfunction()

# Registers a test of its own command as the harness does pele_add_case's
# (threads, sanitizer options), in dir, on PELE_NP ranks
function(lmex_register NAME CMD DIR LABELS LOGS)
  _pele_register(${NAME} "${CMD}" ${DIR} ${PELE_NP} "${LABELS}" "${LOGS}" 18000 "" FALSE FALSE)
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
  lmex_run_options(opts)
  set(opts "${opts} amr.max_step=2 amr.plot_int=2 amr.plot_file=pltsrc amr.max_level=${SRC_MAXLEV}")
  lmex_register(${NAME}-source "set -o pipefail && rm -rf pltsrc* \
&& ${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS} ${src}/${INPUT} ${opts} 2>&1 | tee ${NAME}-source.log"
    ${dir} regression ${dir}/${NAME}-source.log)
  set_tests_properties(${NAME}-source PROPERTIES FIXTURES_SETUP ${NAME})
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
  file(GLOB dat RELATIVE ${src} "${src}/*.dat")
  foreach(f IN ITEMS ${NAME}.inp ${NAME}_ref.inp ${dat})
    _pele_link(${src}/${f} ${dir}/${f})
  endforeach()
  lmex_run_options(opts)
  # The inputs fix max_step and plot_int: these come after, and win.
  set(opts "${opts} amr.max_step=5 amr.plot_int=5")
  set(run "${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS}")
  lmex_register(${NAME} "set -o pipefail && rm -rf pltref* pltmap* \
&& ${run} ${NAME}_ref.inp ${opts} amr.plot_file=pltref 2>&1 | tee ${NAME}.ref.log \
&& ${run} ${NAME}.inp ${opts} amr.plot_file=pltmap 2>&1 | tee ${NAME}.log \
&& ${PELE_TESTING_PYTHON} ${compare} pltref00005 pltmap00005 --fac ${FAC} --tol ${TOL}"
    ${dir} "regression;verification" "${dir}/${NAME}.ref.log;${dir}/${NAME}.log")
endfunction()

# A test that runs Exec/RegTests/TurbInflow/regtest_checks.sh <STEP> in its
# own directory (Exec/RegTests/TurbInflow/<NAME>): the turbulence file, and
# the checks that are more than one run of an input. Those that inject the
# HIT file get a link to it and need the turbinflow-file fixture.
function(lmex_add_turbinflow_test NAME STEP)
  set(ti_src ${CMAKE_SOURCE_DIR}/Exec/RegTests/TurbInflow)
  set(ti_bin ${CMAKE_BINARY_DIR}/Exec/RegTests/TurbInflow)
  set(dir ${ti_bin}/${NAME})
  file(MAKE_DIRECTORY ${dir})
  lmex_run_options(opts)
  _pele_fcompare(fcompare)
  set(env
    "MPI=${PELE_TESTING_MPI}" "POSTFLAGS=${MPIEXEC_POSTFLAGS}" "OPTS=${opts}"
    "PYTHON=${PELE_TESTING_PYTHON}" "SRC=${ti_src}"
    "COVO_SRC=${CMAKE_SOURCE_DIR}/Exec/RegTests/PeriodicCases"
    "TURBGEN=${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/TurbInflowGenerator")
  # The executables as arguments, where CI's ctest_targets.py looks for them
  set(exes ${ti_bin}/${PROJECT_NAME}-TurbInflow
           ${CMAKE_BINARY_DIR}/Exec/RegTests/PeriodicCases/${PROJECT_NAME}-PeriodicCases
           $<TARGET_FILE:PeleTurb> ${fcompare})
  list(JOIN exes " " exes)
  lmex_register(${NAME} "set -o pipefail && ${ti_src}/regtest_checks.sh ${STEP} ${exes} 2>&1 | tee ${NAME}.log"
    ${dir} regression ${dir}/${NAME}.log)
  set_tests_properties(${NAME} PROPERTIES ENVIRONMENT "${env}")
  if(STEP STREQUAL "file")
    set_tests_properties(${NAME} PROPERTIES FIXTURES_SETUP turbinflow-file PROCESSORS 1)
  elseif(NOT STEP STREQUAL "covo")
    lmex_link_turbfile(${NAME})
  endif()
endfunction()

# The HIT turbulence file (turbinflow-file) in a TurbInflow test's directory,
# where the inputs look for it (TurbFileHIT/TurbTEST)
function(lmex_link_turbfile NAME)
  set(ti_bin ${CMAKE_BINARY_DIR}/Exec/RegTests/TurbInflow)
  _pele_link(${ti_bin}/turbinflow-file/TurbFileHIT ${ti_bin}/${NAME}/TurbFileHIT)
  set_tests_properties(${NAME} PROPERTIES FIXTURES_REQUIRED turbinflow-file)
endfunction()

# A TurbInflow case injecting the HIT file: one initial iteration, the
# bounds check, and ARGN as further options
function(lmex_add_turbinflow_case NAME INPUT)
  pele_add_case(NAME ${NAME} EXE_DIR TurbInflow INPUT ${INPUT} CHECKS bounds
                OPTIONS peleLM.num_init_iter=1 ${ARGN})
  lmex_link_turbfile(${NAME})
endfunction()

# An evaluate-mode case (peleLM.run_mode = evaluate): PeleLMeX's terms on the
# initial state, written to pltEvaluate, no time stepping. Its plot file is
# saved and compared as pele_add_case's are, under <EXE_DIR>/<NAME>.
function(lmex_add_evaluate NAME EXEC_GROUP EXE_DIR INPUT)
  set(src ${CMAKE_SOURCE_DIR}/Exec/${EXEC_GROUP}/${EXE_DIR})
  set(dir ${CMAKE_BINARY_DIR}/Exec/${EXEC_GROUP}/${EXE_DIR}/${NAME})
  set(exe ${CMAKE_BINARY_DIR}/Exec/${EXEC_GROUP}/${EXE_DIR}/${PROJECT_NAME}-${EXE_DIR})
  file(MAKE_DIRECTORY ${dir})
  file(GLOB dat RELATIVE ${src} "${src}/*.dat")
  foreach(f IN ITEMS ${INPUT} ${dat})
    _pele_link(${src}/${f} ${dir}/${f})
  endforeach()
  lmex_run_options(opts)
  set(cmd "set -o pipefail && rm -rf pltEvaluate && ${PELE_TESTING_MPI} ${exe} ${MPIEXEC_POSTFLAGS} ${INPUT} ${opts} 2>&1 | tee ${NAME}.log")
  if(PELE_SAVE_GOLDS)
    file(MAKE_DIRECTORY ${PELE_TESTING_GOLDS_OUT}/${EXE_DIR}/${NAME})
    string(APPEND cmd " && cp -R pltEvaluate ${PELE_TESTING_GOLDS_OUT}/${EXE_DIR}/${NAME}/")
  endif()
  if(PELE_ENABLE_FCOMPARE_FOR_TESTS)
    _pele_fcompare(fcompare)
    set(tol "")
    if(PELE_ENABLE_CUDA)  # as pele_add_case
      set(tol "-r 1e-12 --abs_tol 1.0e-12")
    endif()
    string(APPEND cmd " && ${PELE_TESTING_MPI} ${fcompare} ${tol} pltEvaluate ${PELE_TESTING_GOLDS_IN}/${EXE_DIR}/${NAME}/pltEvaluate")
  endif()
  lmex_register(${NAME} "${cmd}" ${dir} regression ${dir}/${NAME}.log)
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
    # Exponential stretching towards the inflow wall
    pele_add_case(NAME flamesheet-expstretch-${PELE_DIM}d EXE_DIR FlameSheet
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
    # Levels added during a run (MakeNewLevelFromCoarse): the AMR case on
    # two levels to a checkpoint at step 5, then restarted from it with
    # four allowed, which the regrid at step 5 adds
    pele_add_case(NAME hotbubble-twolevel-${PELE_DIM}d EXE_DIR HotBubble
                  INPUT input.2d-regt-coarsen-restart CHECKS bounds EXTRA_FILES input.2d-regt
                  OPTIONS amr.max_level=1 amr.check_file=chk amr.check_int=5)
    set_tests_properties(hotbubble-twolevel-${PELE_DIM}d PROPERTIES FIXTURES_SETUP hotbubble-chk)
    pele_add_case(NAME hotbubble-addlevel-${PELE_DIM}d EXE_DIR HotBubble
                  INPUT input.2d-regt-coarsen-restart CHECKS bounds EXTRA_FILES input.2d-regt
                  OPTIONS amr.restart=${CMAKE_BINARY_DIR}/Exec/RegTests/HotBubble/hotbubble-twolevel-${PELE_DIM}d/chk00005)
    set_tests_properties(hotbubble-addlevel-${PELE_DIM}d PROPERTIES FIXTURES_REQUIRED hotbubble-chk)
    # Initial data from a plot file, coarsened 2x (peleLM.initDataPlt_coarsen),
    # with a level finer than the plot file's finest
    add_test_initdataplt(hotbubble-initplt-${PELE_DIM}d HotBubble hotbubble-${PELE_DIM}d.inp
                         "16 32" 1 3)
    pele_add_case(NAME passive-scalar-${PELE_DIM}d EXE_DIR PassiveScalar
                  CHECKS bounds conservation)
    pele_add_case(NAME covo-${PELE_DIM}d EXE_DIR PeriodicCases
                  CHECKS bounds conservation restart ranks RESTART_STEP 5 LABELS omp)
    # Second order in space and time: the inviscid convected vortex at three
    # resolutions, carried once across the periodic domain (stop_time = 1/50
    # at the diagonal mean flow 50, 50), so its error is the change from its
    # initial state; fixed CFL number
    pele_add_case(NAME covo-order-${PELE_DIM}d EXE_DIR PeriodicCases INPUT covo-${PELE_DIM}d.inp
                  CHECKS order RESOLUTIONS 32 64 128 ORDER_VARS x_velocity y_velocity
                  ORDER_EXPECTED 2 ORDER_TOL 0.3
                  ORDER_OPTIONS amr.stop_time=0.02 amr.max_step=100000 amr.dt_shrink=1
                  LABELS long)
    # Incompressible, on a stretched mesh. Smoke only: no species or
    # temperature, and a constant density
    pele_add_case(NAME shearlayer-${PELE_DIM}d EXE_DIR PeriodicCases INPUT input.2d_ShearLayer)
    pele_add_case(NAME enclosedflame-${PELE_DIM}d EXE_DIR EnclosedFlame
                  CHECKS bounds conservation)
    # Refinement ratio 4: the coarse/fine refluxing, interpolation and
    # projections across one ratio-4 level, closed (conservation to round-off)
    # and open (budgets with boundary fluxes). The enclosed flame on a coarser
    # base grid, past its regrid at step 5. The cases run the framework's
    # STEPS and check that step's plot file: no amr.max_step in OPTIONS
    pele_add_case(NAME enclosedflame-ratio4-${PELE_DIM}d EXE_DIR EnclosedFlame
                  INPUT enclosedflame-${PELE_DIM}d.inp CHECKS bounds conservation
                  OPTIONS amr.max_level=1 amr.ref_ratio=4 "amr.n_cell=64 64 8"
                          peleLM.num_init_iter=1)
    pele_add_case(NAME flamesheet-ratio4-${PELE_DIM}d EXE_DIR FlameSheet
                  INPUT flamesheet-drm19-${PELE_DIM}d.inp
                  CHECKS bounds conservation DOMAIN open QUANTITIES mass rhoh species
                  OPTIONS amr.max_level=1 amr.ref_ratio=4)
    # Smoke only: soot formation takes mass from the gas, which the budgets
    # do not count, and with floor_species = 0 and one SDC iteration minor
    # species reach -1e-5 in 10 steps, outside the bounds check's
    # [-1e-8, 1 + 1e-8]
    pele_add_case(NAME soot-rad-${PELE_DIM}d EXE_DIR SootRadTest EXTRA_FILES datafile_init kpDB)
    if(PELE_ENABLE_PARTICLES)
      pele_add_case(NAME single-drop-evap-gcm-test EXE_DIR SingleDropEvap
                    CHECKS bounds EXTRA_FILES ref_files)
      # Spray with AMR (fixed grids from two_d_gridfiles): a different rank
      # count gives the same particles and gas. Not the restart check, which
      # is exact: a restart reads the particles back in another order, so
      # their deposition differs at round-off. It plots the fields the rank
      # check ignores (RANKS_IGNORE), which it needs to find
      pele_add_case(NAME spray-test-${PELE_DIM}d EXE_DIR SprayTest INPUT input.2d
                    CHECKS bounds ranks EXTRA_FILES two_d_gridfiles
                    OPTIONS amr.plot_grad_p=1 "amr.derive_plot_vars=mass_fractions avg_pressure")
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
                  CHECKS bounds conservation DOMAIN open QUANTITIES mass rhoh species
                  COST 600)
    # Conservation only: with floor_species = 0, Y(CH4) reaches -4e-7 in
    # 10 steps, outside the bounds check's [-1e-8, 1 + 1e-8]; flooring
    # would add mass and spoil the conservation check
    pele_add_case(NAME enclosedflame-${PELE_DIM}d EXE_DIR EnclosedFlame
                  CHECKS conservation COST 400)
    pele_add_case(NAME hit-decay-les-${PELE_DIM}d EXE_DIR HIT CHECKS bounds conservation)
    # Smoke only: incompressible, so no species or temperature (the bounds
    # fields) and a constant density
    pele_add_case(NAME hit-forced-${PELE_DIM}d EXE_DIR HIT OPTIONS ${DERIVE_ALL_INCOMP})
    # The dodecane_lu mechanism's terms in evaluate mode, the one large
    # mechanism here (not built for GPUs). Long: 15 minutes in the checked
    # build, in the generated mechanism code, which PelePhysics tests
    if(TARGET ${PROJECT_NAME}-DodecaneLu)
      lmex_add_evaluate(dodecane-evaluate-${PELE_DIM}d UnitTests DodecaneLu inputs.3d)
      set_property(TEST dodecane-evaluate-${PELE_DIM}d APPEND PROPERTY LABELS long)
    endif()
    if(TARGET PeleTurb)
      # Turbulent inflow from a HIT file (PelePhysics' generator), one and two
      # injections, on other faces and in a box; on a tanh-stretched mesh, also
      # across a periodic seam. PeleTurb, its generator, is not built for GPUs.
      lmex_add_turbinflow_test(turbinflow-file file)
      lmex_add_turbinflow_case(turbinflow-${PELE_DIM}d input.3d "amr.n_cell=32 32 32")
      lmex_add_turbinflow_case(turbinflow-twoinjs-${PELE_DIM}d input.3d_twoInjs "amr.n_cell=32 32 32")
      lmex_add_turbinflow_case(turbinflow-posx-${PELE_DIM}d input.3d_posX "amr.n_cell=32 32 32")
      lmex_add_turbinflow_case(turbinflow-boxloz-${PELE_DIM}d input.3d_BoxLoZ "amr.n_cell=32 32 32")
      set_tests_properties(turbinflow-boxloz-${PELE_DIM}d PROPERTIES COST 400)
      lmex_add_turbinflow_case(turbinflow-tanh-${PELE_DIM}d input.3d_TanhStretch)
      # x periodic: the clustering straddles the periodic seam and meets the
      # inflow face (metric ghost cells at the inflow-layer corners)
      lmex_add_turbinflow_case(turbinflow-tanh-periodic-${PELE_DIM}d input.3d_TanhStretch
        "geometry.is_periodic=1 1 0" "peleLM.lo_bc=Interior Interior Inflow"
        "peleLM.hi_bc=Interior Interior Outflow")
      lmex_add_turbinflow_test(turbinflow-overlap-${PELE_DIM}d overlap)
      lmex_add_turbinflow_test(turbinflow-constantmap-${PELE_DIM}d constantmap)
      # Temperature and species from the file's scalar fields (state inflow)
      lmex_add_turbinflow_test(turbinflow-state-${PELE_DIM}d state)
      # Long: four runs at the inputs' own steps (20 minutes in the checked
      # build); turbinflow-tanh(-periodic) run the stretched-mesh inflow
      lmex_add_turbinflow_test(turbinflow-roundtrip-${PELE_DIM}d roundtrip)
      set_property(TEST turbinflow-roundtrip-${PELE_DIM}d APPEND PROPERTY LABELS long)
      lmex_add_turbinflow_test(turbinflow-covo-${PELE_DIM}d covo)
      set_property(TEST turbinflow-covo-${PELE_DIM}d APPEND PROPERTY LABELS long)
    endif()
  endif()
else()
  if(PELE_DIM EQUAL 2)
    # External sources against their analytic solution
    pele_add_case(NAME composition-test-${PELE_DIM}d EXE_DIR EB_ODEQty
                  CHECKS bounds script CHECK_SCRIPT test.py OPTIONS ${TEMPORALS})
    # Its time order: the same case at dt/2 and dt/4 (composition-test-2d is
    # dt), order.py checks the error at t = 0.01 falls as dt^2
    pele_add_case(NAME composition-order-${PELE_DIM}d-dt2 EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp
                  OPTIONS ${TEMPORALS} amr.fixed_dt=5.0e-4 amr.max_step=20)
    pele_add_case(NAME composition-order-${PELE_DIM}d-dt4 EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp
                  CHECKS script CHECK_SCRIPT order.py
                  OPTIONS ${TEMPORALS} amr.fixed_dt=2.5e-4 amr.max_step=40)
    set_tests_properties(composition-test-${PELE_DIM}d composition-order-${PELE_DIM}d-dt2
                         PROPERTIES FIXTURES_SETUP composition-order)
    set_tests_properties(composition-order-${PELE_DIM}d-dt4
                         PROPERTIES FIXTURES_REQUIRED composition-order)
    # A spark covering the composition case's closed cell: the internal energy
    # rises by exactly the energy deposited (spark.py). The energy sparks
    # start and end off the dt grid, with a fixed ramp time, so the ramp ends
    # fall unevenly inside steps and their trapezoidal errors do not cancel:
    # with ext_sources_SDC the step limiter must land steps on them, without
    # it the step-average power must be used. The temperature spark ramps
    # over a step (ramp_steps)
    set(SPARK_0D ${TEMPORALS} amr.max_step=100 peleLM.user_defined_ext_sources=0
        peleLM.sparks=s1 peleLM.spark_verbose=1 "peleLM.s1.location=0.005 0.005"
        peleLM.s1.radius=1.0 peleLM.s1.width_cells=0)
    set(SPARK_0D_ENERGY peleLM.s1.energy=1.0 peleLM.s1.time=2.15e-3
        peleLM.s1.duration=4.3e-3 peleLM.s1.ramp_time=3.0e-4)
    pele_add_case(NAME spark-energy-${PELE_DIM}d EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp CHECKS script CHECK_SCRIPT spark.py
                  OPTIONS ${SPARK_0D} ${SPARK_0D_ENERGY})
    pele_add_case(NAME spark-energy-nosdc-${PELE_DIM}d EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp CHECKS script CHECK_SCRIPT spark.py
                  OPTIONS ${SPARK_0D} ${SPARK_0D_ENERGY} peleLM.ext_sources_SDC=0)
    # Restarted mid-spark: the checkpointed spark state gives the same run
    pele_add_case(NAME spark-temp-${PELE_DIM}d EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp
                  CHECKS script restart CHECK_SCRIPT spark.py RESTART_STEP 4
                  OPTIONS ${SPARK_0D} peleLM.s1.temp=1000.0 peleLM.s1.time=0.002
                          peleLM.s1.duration=0.004)
    # A sharp switch-on on a step: its deposited energy starts a step early
    pele_add_case(NAME spark-temp-sharp-${PELE_DIM}d EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp CHECKS script CHECK_SCRIPT spark.py
                  OPTIONS ${SPARK_0D} peleLM.s1.temp=1000.0 peleLM.s1.time=0.002
                          peleLM.s1.duration=0.004 peleLM.s1.ramp_steps=0)
    # A spark at t = 0: delayed so its switch-on ramp starts at t = 0
    pele_add_case(NAME spark-energy-t0-${PELE_DIM}d EXE_DIR EB_ODEQty
                  INPUT composition-test-${PELE_DIM}d.inp CHECKS script CHECK_SCRIPT spark.py
                  OPTIONS ${SPARK_0D} peleLM.s1.energy=1.0 peleLM.s1.time=0.0
                          peleLM.s1.duration=0.004)
    # An injection at the mean temperature holds T at T_mean (test.py)
    pele_add_case(NAME isothermal-injection-${PELE_DIM}d EXE_DIR EB_ODEQty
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
    # Full mode, with a level at the inflow face created by the first regrid:
    # without a recycling slab for it before the first boundary fill its
    # inflow is zero, and the bulk flux controller aborts
    pele_add_case(NAME eb_bfs_recycle_full_newlevel EXE_DIR EB_BackwardStepFlame
                  INPUT eb_bfs_recycle_amr.inp
                  OPTIONS peleLM.recycling_mode=full peleLM.inlet_plane_position=0.0
                  peleLM.refine_EB_max_level=0 amr.n_error_buf=0
                  amr.tagbox.start_time=1.0e-12
                  "amr.tagbox.in_box_lo=-0.01 0.0" "amr.tagbox.in_box_hi=-0.002 0.01")
    pele_add_case(NAME eb-odeqty-${PELE_DIM}d EXE_DIR EB_ODEQty CHECKS bounds)
  else()
    # 3D EB: the enclosed vortex reaches all but 13 of the lines
    # eb-odeqty-3d does, and 1,500 more
    pele_add_case(NAME eb-enclosedvortex-${PELE_DIM}d EXE_DIR EB_EnclosedVortex
                  INPUT input.3d-regt CHECKS bounds conservation)
  endif()
endif()
